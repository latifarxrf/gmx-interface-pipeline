"""Per-run and comparative statistics for interfacial MD trajectories.

All metrics operate on :class:`~src.xvg_parser.XvgData` objects produced by
the parser, so the module works identically on synthetic sample data and on
real GROMACS ``gmx rms`` / ``gmx mindist`` / ``gmx density`` output.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from src.xvg_parser import parse_xvg

#: Default production window start [ns] (skip relaxation).
DEFAULT_EQ_START_NS = 20.0
#: Default production window end [ns].
DEFAULT_EQ_END_NS = 100.0
#: Default contact cutoff [nm].
DEFAULT_CUTOFF_NM = 0.35
#: Default oxide slab boundaries [nm].
DEFAULT_SLAB_MIN_NM = 3.50
DEFAULT_SLAB_MAX_NM = 4.40
#: Interfacial band: within 1.0 nm of the upper oxide surface.
INTERFACE_BAND_NM = 1.0

#: Trapezoidal integration helper compatible with NumPy 1.x and 2.x.
_trapezoid = getattr(np, "trapezoid", None) or np.trapz


def _production_mask(time: np.ndarray, start: float, stop: float | None) -> np.ndarray:
    if stop is None:
        return time >= start
    return (time >= start) & (time <= stop)


def _series_column(df: pd.DataFrame, aliases: tuple[str, ...]) -> str:
    """Return the first data column matching ``aliases`` (case-insensitive)."""
    for column in df.columns[1:]:
        if any(alias in str(column).lower() for alias in aliases):
            return column
    raise KeyError(f"No column matching {aliases} in columns {list(df.columns)}")


def _clean_float(value: float, digits: int = 4) -> float:
    """Round for CSV export and normalise ``-0.0`` to ``0.0``."""
    value = round(float(value), digits)
    return 0.0 if value == 0.0 else value


# --------------------------------------------------------------------------- #
# Per-run metrics
# --------------------------------------------------------------------------- #
@dataclass
class RunMetrics:
    """Metrics extracted from one replicate run."""

    condition: str
    peptide: str
    replicate: str
    rmsd_mean_nm: float
    rmsd_sd_nm: float
    mindist_median_nm: float
    mindist_iqr_nm: float
    mindist_mean_nm: float
    contact_occupancy_pct: float
    peptide_peak_z_nm: float
    peptide_interfacial_fraction_pct: float


def compute_run_metrics(
    rmsd_path: Path | str,
    mindist_path: Path | str,
    density_path: Path | str,
    *,
    condition: str,
    peptide: str,
    replicate: str,
    eq_start_ns: float = DEFAULT_EQ_START_NS,
    eq_end_ns: float | None = DEFAULT_EQ_END_NS,
    cutoff_nm: float = DEFAULT_CUTOFF_NM,
    slab_max_nm: float = DEFAULT_SLAB_MAX_NM,
    interface_band_nm: float = INTERFACE_BAND_NM,
) -> RunMetrics:
    """Compute all metrics for one replicate run.

    Parameters
    ----------
    rmsd_path, mindist_path, density_path:
        Paths to the three ``.xvg`` files of the run.
    condition, peptide, replicate:
        Metadata labels for the run.
    eq_start_ns, eq_end_ns:
        Production window (default ``20-100 ns``).
    cutoff_nm:
        Contact cutoff: frames with MinDist below it count as contact.
    slab_max_nm:
        Upper boundary of the oxide slab; the interfacial band extends
        ``interface_band_nm`` above it.
    """
    eq_end_ns = DEFAULT_EQ_END_NS if eq_end_ns is None else eq_end_ns

    rmsd = parse_xvg(rmsd_path)
    mindist = parse_xvg(mindist_path)
    density = parse_xvg(density_path)

    # --- RMSD --------------------------------------------------------------
    rmsd_time = rmsd.df.iloc[:, 0].to_numpy(dtype=float)
    rmsd_values = rmsd.df.iloc[:, 1].to_numpy(dtype=float)
    rmsd_mask = _production_mask(rmsd_time, eq_start_ns, eq_end_ns)
    rmsd_mean = float(np.mean(rmsd_values[rmsd_mask]))
    rmsd_sd = float(np.std(rmsd_values[rmsd_mask], ddof=1))

    # --- MinDist -----------------------------------------------------------
    mindist_time = mindist.df.iloc[:, 0].to_numpy(dtype=float)
    mindist_values = mindist.df.iloc[:, 1].to_numpy(dtype=float)
    mindist_mask = _production_mask(mindist_time, eq_start_ns, eq_end_ns)
    window_values = mindist_values[mindist_mask]
    mindist_median = float(np.median(window_values))
    q25, q75 = np.percentile(window_values, [25, 75])
    mindist_iqr = float(q75 - q25)
    mindist_mean = float(np.mean(window_values))
    occupancy_pct = 100.0 * float(np.mean(window_values < cutoff_nm))

    # --- Density -----------------------------------------------------------
    z_nm = density.df.iloc[:, 0].to_numpy(dtype=float)
    peptide_column = _series_column(density.df, ("peptide",))
    peptide_density = density.df[peptide_column].to_numpy(dtype=float)

    order = np.argsort(z_nm)
    z_nm = z_nm[order]
    peptide_density = peptide_density[order]

    if float(np.max(peptide_density)) <= 0.0:
        peak_z = float("nan")
        interface_fraction = float("nan")
    else:
        peak_z = float(z_nm[int(np.argmax(peptide_density))])
        interface_min = slab_max_nm
        interface_max = slab_max_nm + interface_band_nm
        band_mask = (z_nm >= interface_min) & (z_nm <= interface_max)
        total_integral = float(_trapezoid(peptide_density, z_nm))
        if band_mask.sum() >= 2:
            band_integral = float(_trapezoid(peptide_density[band_mask], z_nm[band_mask]))
        else:
            band_integral = 0.0
        interface_fraction = (
            100.0 * band_integral / total_integral if total_integral > 0.0 else float("nan")
        )

    return RunMetrics(
        condition=condition,
        peptide=peptide,
        replicate=replicate,
        rmsd_mean_nm=_clean_float(rmsd_mean),
        rmsd_sd_nm=_clean_float(rmsd_sd),
        mindist_median_nm=_clean_float(mindist_median),
        mindist_iqr_nm=_clean_float(mindist_iqr),
        mindist_mean_nm=_clean_float(mindist_mean),
        contact_occupancy_pct=_clean_float(occupancy_pct, 2),
        peptide_peak_z_nm=_clean_float(peak_z, 3),
        peptide_interfacial_fraction_pct=_clean_float(interface_fraction, 2),
    )


# --------------------------------------------------------------------------- #
# Campaign traversal
# --------------------------------------------------------------------------- #
def collect_per_run_metrics(
    data_dir: Path | str,
    *,
    peptides: tuple[str, ...] | list[str],
    conditions: tuple[str, ...] | list[str] = ("clean", "cosolvent"),
    replicates: tuple[str, ...] | list[str] = ("rep1", "rep2", "rep3"),
    eq_start_ns: float = DEFAULT_EQ_START_NS,
    eq_end_ns: float | None = DEFAULT_EQ_END_NS,
    cutoff_nm: float = DEFAULT_CUTOFF_NM,
    slab_max_nm: float = DEFAULT_SLAB_MAX_NM,
    interface_band_nm: float = INTERFACE_BAND_NM,
) -> pd.DataFrame:
    """Compute metrics for every run found under ``data_dir``.

    The expected layout is ``<data_dir>/<condition>/<peptide>/<replicate>/``
    containing ``rmsd.xvg``, ``mindist.xvg`` and ``density.xvg``.
    """
    data_dir = Path(data_dir)
    records: list[dict[str, object]] = []
    for condition in conditions:
        for peptide in peptides:
            for replicate in replicates:
                run_dir = data_dir / condition / peptide / replicate
                missing = [
                    name
                    for name in ("rmsd.xvg", "mindist.xvg", "density.xvg")
                    if not (run_dir / name).is_file()
                ]
                if missing:
                    raise FileNotFoundError(
                        f"Missing {', '.join(missing)} in run directory {run_dir}"
                    )
                metrics = compute_run_metrics(
                    run_dir / "rmsd.xvg",
                    run_dir / "mindist.xvg",
                    run_dir / "density.xvg",
                    condition=condition,
                    peptide=peptide,
                    replicate=replicate,
                    eq_start_ns=eq_start_ns,
                    eq_end_ns=eq_end_ns,
                    cutoff_nm=cutoff_nm,
                    slab_max_nm=slab_max_nm,
                    interface_band_nm=interface_band_nm,
                )
                records.append(asdict(metrics))
    return pd.DataFrame.from_records(records)


# --------------------------------------------------------------------------- #
# Comparative summary
# --------------------------------------------------------------------------- #
def compute_comparative_summary(
    per_run: pd.DataFrame,
    *,
    peptides: tuple[str, ...] | list[str],
    clean_label: str = "clean",
    cosolvent_label: str = "cosolvent",
) -> pd.DataFrame:
    """Aggregate replicates into one row per ``(peptide, condition)`` pair.

    For every pair the replicate mean and standard deviation of RMSD,
    MinDist median, contact occupancy and interfacial density fraction are
    reported.  The paired condition deltas
    (``delta_occupancy_pp`` and ``delta_mindist_median_nm``) are computed as
    ``cosolvent - clean`` and repeated on both rows of the peptide pair.
    """
    records: list[dict[str, object]] = []
    for peptide in peptides:
        peptide_rows = per_run[per_run["peptide"] == peptide]
        clean_rows = peptide_rows[peptide_rows["condition"] == clean_label]
        cosolvent_rows = peptide_rows[peptide_rows["condition"] == cosolvent_label]

        def stats(frame: pd.DataFrame, column: str) -> tuple[float, float]:
            if frame.empty:
                return float("nan"), float("nan")
            values = frame[column].astype(float)
            return float(values.mean()), float(values.std(ddof=1))

        def mean_of(frame: pd.DataFrame, column: str) -> float:
            return float("nan") if frame.empty else float(frame[column].astype(float).mean())

        occ_clean = mean_of(clean_rows, "contact_occupancy_pct")
        occ_cosolvent = mean_of(cosolvent_rows, "contact_occupancy_pct")
        median_clean = mean_of(clean_rows, "mindist_median_nm")
        median_cosolvent = mean_of(cosolvent_rows, "mindist_median_nm")
        delta_occupancy = occ_cosolvent - occ_clean
        delta_median = median_cosolvent - median_clean

        for condition, frame in ((clean_label, clean_rows), (cosolvent_label, cosolvent_rows)):
            rmsd_mean, rmsd_sd = stats(frame, "rmsd_mean_nm")
            median_mean, median_sd = stats(frame, "mindist_median_nm")
            occ_mean, occ_sd = stats(frame, "contact_occupancy_pct")
            frac_mean, frac_sd = stats(frame, "peptide_interfacial_fraction_pct")
            records.append(
                {
                    "peptide": peptide,
                    "condition": condition,
                    "n_replicates": int(len(frame)),
                    "rmsd_mean_nm": _clean_float(rmsd_mean),
                    "rmsd_sd_nm": _clean_float(rmsd_sd),
                    "mindist_median_nm": _clean_float(median_mean),
                    "mindist_median_sd_nm": _clean_float(median_sd),
                    "contact_occupancy_pct": _clean_float(occ_mean),
                    "contact_occupancy_sd_pct": _clean_float(occ_sd, 2),
                    "interfacial_fraction_pct": _clean_float(frac_mean),
                    "interfacial_fraction_sd_pct": _clean_float(frac_sd, 2),
                    "delta_occupancy_pp": _clean_float(delta_occupancy, 2),
                    "delta_mindist_median_nm": _clean_float(delta_median, 4),
                }
            )
    return pd.DataFrame.from_records(records)


# --------------------------------------------------------------------------- #
# CSV export
# --------------------------------------------------------------------------- #
def write_csvs(
    per_run: pd.DataFrame,
    comparative: pd.DataFrame,
    out_dir: Path | str,
) -> tuple[Path, Path]:
    """Write ``summary_per_run.csv`` and ``summary_comparative.csv``."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    per_run_path = out_dir / "summary_per_run.csv"
    comparative_path = out_dir / "summary_comparative.csv"

    for frame in (per_run, comparative):
        numeric = frame.select_dtypes(include=[np.number])
        if not np.isfinite(numeric.to_numpy(dtype=float)).all():
            raise ValueError("Summary tables contain NaN or infinite values")

    per_run.to_csv(per_run_path, index=False, float_format="%.4f")
    comparative.to_csv(comparative_path, index=False, float_format="%.4f")
    return per_run_path, comparative_path
