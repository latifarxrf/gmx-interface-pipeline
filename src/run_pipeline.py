"""Command-line entrypoint for the interfacial MD analysis pipeline.

Usage::

    python -m src.run_pipeline --generate-sample
    python -m src.run_pipeline --data-dir data/sample --out-dir outputs
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

from src.generate_sample_xvg import generate_sample
from src.metrics import (
    collect_per_run_metrics,
    compute_comparative_summary,
    write_csvs,
)
from src.plotting import make_all_figures

PEPTIDES: tuple[str, ...] = ("Peptide_A", "Peptide_B", "Peptide_C")
CONDITIONS: tuple[str, ...] = ("clean", "cosolvent")
REPLICATES: tuple[str, ...] = ("rep1", "rep2", "rep3")


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m src.run_pipeline",
        description=(
            "Extract, analyse and visualise GROMACS .xvg interfacial MD output. "
            "Works on the bundled synthetic sample data as well as on real "
            "GROMACS export files arranged as "
            "<data-dir>/<condition>/<peptide>/<replicate>/{rmsd,mindist,density}.xvg."
        ),
    )
    parser.add_argument(
        "--data-dir",
        default="data/sample",
        help="Dataset root containing <condition>/<peptide>/<replicate> subfolders "
        "(default: data/sample).",
    )
    parser.add_argument(
        "--out-dir",
        default="outputs",
        help="Directory for figures and summary CSVs (default: outputs).",
    )
    parser.add_argument(
        "--cutoff",
        type=float,
        default=0.35,
        help="Contact cutoff for MinDist in nm (default: 0.35).",
    )
    parser.add_argument(
        "--eq-start",
        type=float,
        default=20.0,
        help="Start of the production window in ns (default: 20.0).",
    )
    parser.add_argument(
        "--slab-min",
        type=float,
        default=3.50,
        help="Lower z boundary of the oxide slab in nm (default: 3.50).",
    )
    parser.add_argument(
        "--slab-max",
        type=float,
        default=4.40,
        help="Upper z boundary of the oxide slab in nm (default: 4.40).",
    )
    parser.add_argument(
        "--generate-sample",
        action="store_true",
        help="Regenerate the deterministic synthetic sample dataset before analysing.",
    )
    return parser


def _print_summary(comparative: pd.DataFrame) -> None:
    """Print a compact comparison table to stdout."""
    print()
    header = (
        f"{'Peptide':<11} {'Condition':<11} "
        f"{'RMSD (nm)':>12} {'MinDist median':>15} {'Occupancy (%)':>15} {'Interface frac (%)':>19}"
    )
    print("Pipeline summary")
    print("-" * len(header))
    print(header)
    print("-" * len(header))
    for _, row in comparative.iterrows():
        print(
            f"{row['peptide']:<11} {row['condition']:<11} "
            f"{row['rmsd_mean_nm']:>12.3f} {row['mindist_median_nm']:>15.3f} "
            f"{row['contact_occupancy_pct']:>15.1f} {row['interfacial_fraction_pct']:>19.1f}"
        )
    print("-" * len(header))
    print(
        "Deltas (cosolvent - clean): "
        + "; ".join(
            f"{row['peptide']}: occ {row['delta_occupancy_pp']:+.1f} pp, "
            f"median dist {row['delta_mindist_median_nm']:+.3f} nm"
            for _, row in comparative[comparative["condition"] == "clean"].iterrows()
        )
    )


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)

    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)

    if args.generate_sample:
        target = generate_sample(data_dir)
        print(f"Generated synthetic sample dataset in {target}")

    if not data_dir.is_dir():
        print(f"error: data directory not found: {data_dir}", file=sys.stderr)
        return 2

    per_run = collect_per_run_metrics(
        data_dir,
        peptides=PEPTIDES,
        conditions=CONDITIONS,
        replicates=REPLICATES,
        eq_start_ns=args.eq_start,
        cutoff_nm=args.cutoff,
        slab_max_nm=args.slab_max,
    )
    comparative = compute_comparative_summary(
        per_run,
        peptides=PEPTIDES,
        clean_label=CONDITIONS[0],
        cosolvent_label=CONDITIONS[1],
    )
    per_run_path, comparative_path = write_csvs(per_run, comparative, out_dir)

    make_all_figures(
        data_dir,
        out_dir,
        comparative=comparative,
        peptides=PEPTIDES,
        conditions=CONDITIONS,
        replicates=REPLICATES,
        cutoff_nm=args.cutoff,
        eq_start_ns=args.eq_start,
        slab_min_nm=args.slab_min,
        slab_max_nm=args.slab_max,
    )

    print(f"Per-run table     -> {per_run_path}")
    print(f"Comparative table -> {comparative_path}")
    for figure_path in sorted(out_dir.glob("fig*.png")):
        print(f"Figure            -> {figure_path}")

    _print_summary(comparative)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
