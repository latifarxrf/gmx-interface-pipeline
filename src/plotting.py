"""Publication-quality figures for the interfacial MD pipeline.

Three 300 DPI PNG figures are produced:

``fig1_rmsd_stability.png``
    Replicate mean +/- 1 SD RMSD traces per peptide and condition.
``fig2_interfacial_contact.png``
    MinDist median with IQR band plus a grouped contact-occupancy bar chart.
``fig3_z_density_profile.png``
    Mean +/- SD z-density profiles with the oxide slab highlighted.

The palette follows the Okabe-Ito colourblind-safe scheme.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from src.xvg_parser import parse_xvg

# --------------------------------------------------------------------------- #
# Style
# --------------------------------------------------------------------------- #
#: Okabe-Ito colourblind-safe palette.
COLORS: dict[str, str] = {
    "clean": "#0072B2",
    "cosolvent": "#D55E00",
    "cosolvent_layer": "#009E73",
    "slab": "#CBD5E1",
    "eq_band": "#E2E8F0",
    "neutral_band": "#64748B",
    "cutoff": "#0F172A",
    "grid": "#94A3B8",
    "text": "#1F2937",
}

CONDITION_LABEL: dict[str, str] = {"clean": "Clean", "cosolvent": "Cosolvent"}

DPI = 300
FONT_FAMILY = "DejaVu Sans"


def _apply_style() -> None:
    """Configure a clean, publication-oriented matplotlib style."""
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": [FONT_FAMILY, "Arial", "Helvetica"],
            "font.size": 9.0,
            "axes.titlesize": 10.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.5,
            "axes.labelcolor": COLORS["text"],
            "axes.edgecolor": "#475569",
            "axes.linewidth": 0.8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "xtick.color": COLORS["text"],
            "ytick.color": COLORS["text"],
            "legend.frameon": False,
            "grid.color": COLORS["grid"],
            "grid.linewidth": 0.6,
            "grid.alpha": 0.25,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
        }
    )


def _finish(fig: plt.Figure, path: Path) -> Path:
    """Save a figure at 300 DPI with consistent settings."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=DPI, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path


def _grid(ax: plt.Axes) -> None:
    ax.grid(True, which="major", axis="both")
    ax.set_axisbelow(True)


# --------------------------------------------------------------------------- #
# Figure 1: RMSD stability
# --------------------------------------------------------------------------- #
def plot_rmsd_stability(
    data_dir: Path | str,
    out_path: Path | str,
    *,
    peptides: tuple[str, ...] | list[str],
    conditions: tuple[str, ...] | list[str] = ("clean", "cosolvent"),
    replicates: tuple[str, ...] | list[str] = ("rep1", "rep2", "rep3"),
    eq_start_ns: float = 20.0,
) -> Path:
    """Plot RMSD replicate mean +/- 1 SD for each peptide and condition."""
    _apply_style()
    data_dir = Path(data_dir)
    out_path = Path(out_path)

    fig, axes = plt.subplots(1, len(peptides), figsize=(11.0, 3.65), sharey=True)
    axes = np.atleast_1d(axes)

    for ax, peptide in zip(axes, peptides, strict=True):
        summary_lines: list[str] = []
        grid = np.array([0.0, 100.0])
        for condition in conditions:
            traces = []
            prod_means = []
            for replicate in replicates:
                parsed = parse_xvg(data_dir / condition / peptide / replicate / "rmsd.xvg")
                time = parsed.df.iloc[:, 0].to_numpy(dtype=float)
                values = parsed.df.iloc[:, 1].to_numpy(dtype=float)
                traces.append((time, values))
                prod_mask = time >= eq_start_ns
                prod_means.append(float(np.mean(values[prod_mask])))

            grid = traces[0][0]
            stacked = np.vstack([values for _, values in traces])
            mean = stacked.mean(axis=0)
            sd = stacked.std(axis=0, ddof=1)

            rep_mean = float(np.mean(prod_means))
            rep_sd = float(np.std(prod_means, ddof=1)) if len(prod_means) > 1 else 0.0
            summary_lines.append(
                f"{CONDITION_LABEL.get(condition, condition)}: {rep_mean:.3f} ± {rep_sd:.3f} nm"
            )

            color = COLORS[condition]
            ax.plot(grid, mean, color=color, linewidth=1.65, zorder=3)
            ax.fill_between(
                grid,
                mean - sd,
                mean + sd,
                color=color,
                alpha=0.18,
                linewidth=0.0,
                zorder=2,
            )

        ax.axvspan(
            grid.min(),
            eq_start_ns,
            color=COLORS["eq_band"],
            alpha=0.45,
            linewidth=0.0,
            zorder=0,
        )
        ax.axvline(
            eq_start_ns,
            color="#475569",
            linestyle="--",
            linewidth=1.1,
            alpha=0.85,
            zorder=1,
        )
        ax.text(
            0.96,
            0.06,
            f"Production ({eq_start_ns:g}–{grid.max():g} ns)\n" + "\n".join(summary_lines),
            transform=ax.transAxes,
            ha="right",
            va="bottom",
            fontsize=7.3,
            color=COLORS["text"],
            linespacing=1.35,
            bbox={
                "boxstyle": "round,pad=0.35",
                "facecolor": "white",
                "edgecolor": "#CBD5E1",
                "linewidth": 0.7,
                "alpha": 0.92,
            },
            zorder=5,
        )
        ax.set_title(peptide, pad=8)
        ax.set_xlabel("Time (ns)")
        ax.set_xlim(grid.min(), grid.max())
        ax.set_ylim(0.0, 0.21)
        ax.yaxis.set_major_locator(plt.MultipleLocator(0.05))
        _grid(ax)

    axes[0].set_ylabel("RMSD (nm)")

    handles = [
        Line2D(
            [0],
            [0],
            color=COLORS[condition],
            linewidth=1.8,
            label=CONDITION_LABEL.get(condition, condition),
        )
        for condition in conditions
    ] + [
        Patch(
            facecolor=COLORS["neutral_band"],
            alpha=0.22,
            label=f"Replicate ±1 SD (n = {len(replicates)})",
        ),
        Line2D(
            [0],
            [0],
            color="#475569",
            linestyle="--",
            linewidth=1.1,
            label=f"Equilibration cutoff ({eq_start_ns:g} ns)",
        ),
    ]
    fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.995),
        ncol=len(handles),
        fontsize=8.4,
        handlelength=2.2,
        columnspacing=1.6,
    )
    fig.subplots_adjust(top=0.82, bottom=0.155, left=0.068, right=0.985, wspace=0.14)
    return _finish(fig, out_path)


# --------------------------------------------------------------------------- #
# Figure 2: interfacial contact
# --------------------------------------------------------------------------- #
def _percentile_band(
    traces: list[tuple[np.ndarray, np.ndarray]], low: float, high: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return the grid, lower and upper percentile band of a set of traces."""
    grid = traces[0][0]
    stacked = np.vstack([values for _, values in traces])
    return grid, np.percentile(stacked, low, axis=0), np.percentile(stacked, high, axis=0)


def plot_interfacial_contact(
    data_dir: Path | str,
    out_path: Path | str,
    *,
    comparative: pd.DataFrame,
    peptides: tuple[str, ...] | list[str],
    conditions: tuple[str, ...] | list[str] = ("clean", "cosolvent"),
    replicates: tuple[str, ...] | list[str] = ("rep1", "rep2", "rep3"),
    cutoff_nm: float = 0.35,
    eq_start_ns: float = 20.0,
) -> Path:
    """Plot MinDist median/IQR traces and a grouped occupancy bar chart."""
    _apply_style()
    data_dir = Path(data_dir)
    out_path = Path(out_path)

    fig = plt.figure(figsize=(11.0, 7.2))
    grid_spec = fig.add_gridspec(
        2, len(peptides), height_ratios=[1.22, 1.0], hspace=0.44, wspace=0.14
    )
    top_axes: list[plt.Axes] = [fig.add_subplot(grid_spec[0, 0])]
    for i in range(1, len(peptides)):
        ax_i = fig.add_subplot(grid_spec[0, i], sharey=top_axes[0])
        plt.setp(ax_i.get_yticklabels(), visible=False)
        top_axes.append(ax_i)
    bottom_axis = fig.add_subplot(grid_spec[1, :])

    grid = np.array([0.0, 100.0])
    for ax, peptide in zip(top_axes, peptides, strict=True):
        for condition in conditions:
            traces = []
            for replicate in replicates:
                parsed = parse_xvg(data_dir / condition / peptide / replicate / "mindist.xvg")
                time = parsed.df.iloc[:, 0].to_numpy(dtype=float)
                values = parsed.df.iloc[:, 1].to_numpy(dtype=float)
                traces.append((time, values))

            grid, lower, upper = _percentile_band(traces, 25, 75)
            median = np.median(np.vstack([values for _, values in traces]), axis=0)
            color = COLORS[condition]
            ax.fill_between(
                grid, lower, upper, color=color, alpha=0.16, linewidth=0.0, zorder=2
            )
            ax.plot(grid, median, color=color, linewidth=1.55, zorder=3)

        ax.axvspan(
            grid.min(),
            eq_start_ns,
            color=COLORS["eq_band"],
            alpha=0.45,
            linewidth=0.0,
            zorder=0,
        )
        ax.axvline(
            eq_start_ns,
            color="#64748B",
            linestyle=":",
            linewidth=1.3,
            alpha=0.95,
            zorder=1,
        )
        ax.axhline(
            cutoff_nm,
            color=COLORS["cutoff"],
            linestyle="--",
            linewidth=1.15,
            alpha=0.85,
            zorder=4,
        )
        ax.set_title(peptide, pad=8)
        ax.set_xlabel("Time (ns)")
        ax.set_xlim(grid.min(), grid.max())
        ax.set_ylim(0.18, 0.92)
        _grid(ax)
    top_axes[0].set_ylabel("MinDist (nm)")

    # --- bottom: grouped bars -------------------------------------------- #
    width = 0.34
    positions = np.arange(len(peptides), dtype=float)
    condition_offsets: dict[str, float] = {}

    for index, condition in enumerate(conditions):
        offset = (index - (len(conditions) - 1) / 2.0) * width
        condition_offsets[condition] = offset
        means, errors, medians = [], [], []
        for peptide in peptides:
            subset = comparative[
                (comparative["peptide"] == peptide)
                & (comparative["condition"] == condition)
            ]
            means.append(float(subset["contact_occupancy_pct"].iloc[0]))
            errors.append(float(subset["contact_occupancy_sd_pct"].iloc[0]))
            medians.append(float(subset["mindist_median_nm"].iloc[0]))

        bars = bottom_axis.bar(
            positions + offset,
            means,
            width=width,
            yerr=errors,
            capsize=3.5,
            error_kw={"elinewidth": 1.1, "ecolor": "#1E293B"},
            color=COLORS[condition],
            edgecolor="white",
            linewidth=0.9,
            label=CONDITION_LABEL.get(condition, condition),
            zorder=3,
        )
        for bar, mean, error, med in zip(bars, means, errors, medians, strict=True):
            bar_cx = bar.get_x() + bar.get_width() / 2.0
            bottom_axis.text(
                bar_cx,
                mean + error + 1.8,
                f"{mean:.1f}%",
                ha="center",
                va="bottom",
                fontsize=8.3,
                fontweight="bold",
                color=COLORS["text"],
                zorder=4,
            )
            bottom_axis.text(
                bar_cx,
                5.0,
                f"Median\n{med:.3f} nm",
                ha="center",
                va="bottom",
                fontsize=7.8,
                fontweight="normal",
                color="white",
                linespacing=1.25,
                zorder=5,
            )

    # Paired delta brackets and annotations above each peptide group.
    left_offset = condition_offsets[conditions[0]]
    right_offset = condition_offsets[conditions[-1]]
    for index, peptide in enumerate(peptides):
        subset = comparative[comparative["peptide"] == peptide]
        clean_row = subset[subset["condition"] == "clean"]
        delta = float(clean_row["delta_occupancy_pp"].iloc[0])
        pair_tops = []
        for condition in conditions:
            row = subset[subset["condition"] == condition]
            pair_tops.append(
                float(row["contact_occupancy_pct"].iloc[0])
                + float(row["contact_occupancy_sd_pct"].iloc[0])
            )
        bracket_y = max(pair_tops) + 12.5
        x1 = positions[index] + left_offset
        x2 = positions[index] + right_offset
        tick_h = 2.4
        bottom_axis.plot(
            [x1, x1, x2, x2],
            [bracket_y - tick_h, bracket_y, bracket_y, bracket_y - tick_h],
            color="#64748B",
            linewidth=0.95,
            zorder=4,
        )
        bottom_axis.text(
            positions[index],
            bracket_y + 1.8,
            f"Δ {delta:+.1f} pp",
            ha="center",
            va="bottom",
            fontsize=8.6,
            fontweight="bold",
            color=COLORS["cosolvent"],
            zorder=5,
        )

    bottom_axis.set_title(
        f"Production-window contact occupancy ({eq_start_ns:g}–{grid.max():g} ns, MinDist < {cutoff_nm:g} nm)",
        pad=10,
        fontsize=10.0,
    )
    bottom_axis.set_xticks(positions)
    bottom_axis.set_xticklabels(list(peptides), fontsize=9.2)
    bottom_axis.set_ylabel("Contact occupancy (%)")
    bottom_axis.set_xlabel("Peptide")
    bottom_axis.set_ylim(0, 118)
    bottom_axis.set_yticks([0, 20, 40, 60, 80, 100])
    _grid(bottom_axis)

    # --- unified shared legend -------------------------------------------- #
    legend_handles = [
        Line2D(
            [0],
            [0],
            color=COLORS[condition],
            linewidth=1.8,
            label=CONDITION_LABEL.get(condition, condition),
        )
        for condition in conditions
    ] + [
        Patch(
            facecolor=COLORS["neutral_band"],
            alpha=0.22,
            label=f"Inter-replicate IQR (n = {len(replicates)})",
        ),
        Line2D(
            [0],
            [0],
            color=COLORS["cutoff"],
            linestyle="--",
            linewidth=1.15,
            label=f"Contact cutoff ({cutoff_nm:g} nm)",
        ),
        Line2D(
            [0],
            [0],
            color="#64748B",
            linestyle=":",
            linewidth=1.35,
            label=f"Equilibration ({eq_start_ns:g} ns)",
        ),
    ]

    fig.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.992),
        ncol=len(legend_handles),
        fontsize=8.2,
        handlelength=2.0,
        columnspacing=1.35,
    )
    fig.subplots_adjust(top=0.90, bottom=0.075, left=0.072, right=0.985)
    fig.text(0.014, 0.912, "(a)", fontsize=10.5, fontweight="bold", color=COLORS["text"])
    fig.text(0.014, 0.422, "(b)", fontsize=10.5, fontweight="bold", color=COLORS["text"])
    return _finish(fig, out_path)


# --------------------------------------------------------------------------- #
# Figure 3: z-density profile
# --------------------------------------------------------------------------- #
def plot_z_density_profile(
    data_dir: Path | str,
    out_path: Path | str,
    *,
    peptides: tuple[str, ...] | list[str],
    conditions: tuple[str, ...] | list[str] = ("clean", "cosolvent"),
    replicates: tuple[str, ...] | list[str] = ("rep1", "rep2", "rep3"),
    slab_min_nm: float = 3.50,
    slab_max_nm: float = 4.40,
    interface_band_nm: float = 1.0,
    comparative: pd.DataFrame | None = None,
) -> Path:
    """Plot mean +/- SD peptide and cosolvent density profiles."""
    _apply_style()
    data_dir = Path(data_dir)
    out_path = Path(out_path)

    fig, axes = plt.subplots(1, len(peptides), figsize=(11.0, 3.85), sharey=True)
    axes = np.atleast_1d(axes)

    interface_max_nm = slab_max_nm + interface_band_nm

    for ax, peptide in zip(axes, peptides, strict=True):
        ax.axvspan(
            slab_min_nm,
            slab_max_nm,
            color=COLORS["slab"],
            alpha=0.80,
            linewidth=0.0,
            zorder=1,
        )
        ax.axvline(
            slab_max_nm,
            color="#64748B",
            linestyle="-",
            linewidth=0.9,
            alpha=0.85,
            zorder=2,
        )
        ax.axvline(
            interface_max_nm,
            color="#64748B",
            linestyle=":",
            linewidth=1.1,
            alpha=0.9,
            zorder=2,
        )
        ax.text(
            0.5 * (slab_min_nm + slab_max_nm),
            200.0,
            "Oxide slab",
            rotation=90,
            ha="center",
            va="center",
            fontsize=8.0,
            fontweight="normal",
            color="#475569",
            zorder=5,
        )

        for condition in conditions:
            peptide_profiles = []
            cosolvent_profiles = []
            for replicate in replicates:
                parsed = parse_xvg(data_dir / condition / peptide / replicate / "density.xvg")
                z = parsed.df.iloc[:, 0].to_numpy(dtype=float)
                order = np.argsort(z)
                z = z[order]
                parsed.df = parsed.df.iloc[order].reset_index(drop=True)
                peptide_profiles.append(
                    parsed.df[parsed.df.columns[1]].to_numpy(dtype=float)
                )
                if parsed.df.shape[1] > 2:
                    cosolvent_profiles.append(
                        parsed.df[parsed.df.columns[2]].to_numpy(dtype=float)
                    )

            peptide_stack = np.vstack(peptide_profiles)
            peptide_mean = peptide_stack.mean(axis=0)
            peptide_sd = peptide_stack.std(axis=0, ddof=1)
            color = COLORS[condition]
            ax.plot(z, peptide_mean, color=color, linewidth=1.7, zorder=4)
            ax.fill_between(
                z,
                np.clip(peptide_mean - peptide_sd, 0.0, None),
                peptide_mean + peptide_sd,
                color=color,
                alpha=0.16,
                linewidth=0.0,
                zorder=3,
            )

            if cosolvent_profiles:
                cosolvent_stack = np.vstack(cosolvent_profiles)
                cosolvent_mean = cosolvent_stack.mean(axis=0)
                if float(cosolvent_mean.max()) > 0.0:
                    ax.plot(
                        z,
                        cosolvent_mean,
                        color=COLORS["cosolvent_layer"],
                        linewidth=1.35,
                        linestyle="--",
                        zorder=4,
                    )
                    ax.fill_between(
                        z,
                        0.0,
                        cosolvent_mean,
                        color=COLORS["cosolvent_layer"],
                        alpha=0.12,
                        linewidth=0.0,
                        zorder=2,
                    )

        if comparative is not None:
            sub = comparative[comparative["peptide"] == peptide]
            clean_frac = float(
                sub[sub["condition"] == "clean"]["interfacial_fraction_pct"].iloc[0]
            )
            cosolv_frac = float(
                sub[sub["condition"] == "cosolvent"]["interfacial_fraction_pct"].iloc[0]
            )
            delta_frac = cosolv_frac - clean_frac
            callout = (
                f"Interface ({slab_max_nm:.1f}–{interface_max_nm:.1f} nm)\n"
                f"Clean: {clean_frac:.1f}%\n"
                f"Cosolvent: {cosolv_frac:.1f}%\n"
                f"Δ {delta_frac:+.1f} pp"
            )
            ax.text(
                0.97,
                0.95,
                callout,
                transform=ax.transAxes,
                ha="right",
                va="top",
                fontsize=7.3,
                color=COLORS["text"],
                linespacing=1.35,
                bbox={
                    "boxstyle": "round,pad=0.35",
                    "facecolor": "white",
                    "edgecolor": "#CBD5E1",
                    "linewidth": 0.7,
                    "alpha": 0.92,
                },
                zorder=6,
            )

        ax.set_title(peptide, pad=8)
        ax.set_xlabel("z (nm)")
        ax.set_xlim(3.0, 7.5)
        ax.set_ylim(0.0, 405.0)
        ax.yaxis.set_major_locator(plt.MultipleLocator(100))
        _grid(ax)
    axes[0].set_ylabel("Density (kg m$^{-3}$)")

    handles = [
        Line2D(
            [0],
            [0],
            color=COLORS["clean"],
            linewidth=1.8,
            label="Peptide – Clean (±SD)",
        ),
        Line2D(
            [0],
            [0],
            color=COLORS["cosolvent"],
            linewidth=1.8,
            label="Peptide – Cosolvent (±SD)",
        ),
        Line2D(
            [0],
            [0],
            color=COLORS["cosolvent_layer"],
            linewidth=1.4,
            linestyle="--",
            label="Cosolvent density",
        ),
        Patch(
            facecolor=COLORS["slab"],
            alpha=0.80,
            label=f"Oxide slab ({slab_min_nm:.2f}–{slab_max_nm:.2f} nm)",
        ),
        Line2D(
            [0],
            [0],
            color="#64748B",
            linestyle=":",
            linewidth=1.1,
            label=f"Interface limit ({interface_max_nm:.2f} nm)",
        ),
    ]
    fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.995),
        ncol=len(handles),
        fontsize=8.0,
        handlelength=2.0,
        columnspacing=1.2,
    )
    fig.subplots_adjust(top=0.82, bottom=0.15, left=0.068, right=0.985, wspace=0.14)
    return _finish(fig, out_path)


def make_all_figures(
    data_dir: Path | str,
    out_dir: Path | str,
    *,
    comparative: pd.DataFrame,
    peptides: tuple[str, ...] | list[str],
    conditions: tuple[str, ...] | list[str] = ("clean", "cosolvent"),
    replicates: tuple[str, ...] | list[str] = ("rep1", "rep2", "rep3"),
    cutoff_nm: float = 0.35,
    eq_start_ns: float = 20.0,
    slab_min_nm: float = 3.50,
    slab_max_nm: float = 4.40,
) -> list[Path]:
    """Generate all three publication figures and return their paths."""
    data_dir = Path(data_dir)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    paths = [
        plot_rmsd_stability(
            data_dir,
            out_dir / "fig1_rmsd_stability.png",
            peptides=peptides,
            conditions=conditions,
            replicates=replicates,
            eq_start_ns=eq_start_ns,
        ),
        plot_interfacial_contact(
            data_dir,
            out_dir / "fig2_interfacial_contact.png",
            comparative=comparative,
            peptides=peptides,
            conditions=conditions,
            replicates=replicates,
            cutoff_nm=cutoff_nm,
            eq_start_ns=eq_start_ns,
        ),
        plot_z_density_profile(
            data_dir,
            out_dir / "fig3_z_density_profile.png",
            peptides=peptides,
            conditions=conditions,
            replicates=replicates,
            slab_min_nm=slab_min_nm,
            slab_max_nm=slab_max_nm,
            comparative=comparative,
        ),
    ]
    return paths
