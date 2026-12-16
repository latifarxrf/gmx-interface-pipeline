"""Deterministic synthetic GROMACS ``.xvg`` generator (NDA-safe).

Generates a full synthetic multi-replica campaign of GROMACS-style Grace
``.xvg`` files for three generic peptides at a molecule-oxide interface,
under two solvent conditions and three independent replicates (18 runs,
54 files).  Every number comes from a seeded ``numpy`` generator, so the
whole dataset is bit-for-bit reproducible and contains no proprietary data.
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import numpy as np

SEED = 42

PEPTIDES: tuple[str, ...] = ("Peptide_A", "Peptide_B", "Peptide_C")
CONDITIONS: tuple[str, ...] = ("clean", "cosolvent")
REPLICATES: tuple[str, ...] = ("rep1", "rep2", "rep3")

#: Time axis of the trajectory-level series [ns].
TIME_START_NS = 0.0
TIME_STOP_NS = 100.0
TIME_STRIDE_NS = 0.1

#: Oxide slab position along z [nm].
SLAB_MIN_NM = 3.50
SLAB_MAX_NM = 4.40

#: Density grid [nm].
Z_START_NM = 0.0
Z_STOP_NM = 8.0
Z_STEP_NM = 0.05

#: Contact cutoff used while calibrating the synthetic trajectories [nm].
CONTACT_CUTOFF_NM = 0.35

_PROGRAM_LINE = "# This file was created by the synthetic sample generator of gmx-interface-pipeline"

#: Per-peptide RMSD plateau parameters for the two conditions [nm].
_RMSD_PLATEAU: dict[str, dict[str, tuple[float, float]]] = {
    "Peptide_A": {"clean": (0.110, 0.012), "cosolvent": (0.099, 0.011)},
    "Peptide_B": {"clean": (0.125, 0.014), "cosolvent": (0.117, 0.013)},
    "Peptide_C": {"clean": (0.134, 0.016), "cosolvent": (0.145, 0.018)},
}

#: Per-peptide baseline interfacial distance [nm].
_MIN_DIST_BASELINE: dict[str, dict[str, float]] = {
    "Peptide_A": {"clean": 0.286, "cosolvent": 0.258},
    "Peptide_B": {"clean": 0.309, "cosolvent": 0.281},
    "Peptide_C": {"clean": 0.324, "cosolvent": 0.272},
}

#: Target contact-occupancy window per peptide and condition [%].
_OCCUPANCY_TARGET: dict[str, dict[str, tuple[float, float]]] = {
    "Peptide_A": {"clean": (65.0, 72.0), "cosolvent": (76.0, 82.0)},
    "Peptide_B": {"clean": (48.0, 56.0), "cosolvent": (62.0, 68.0)},
    "Peptide_C": {"clean": (28.0, 36.0), "cosolvent": (58.0, 66.0)},
}

#: Per-peptide density profile parameters.
#: ``clean`` profiles are broader and leak further into the bulk, while
#: ``cosolvent`` profiles are sharper and sit closer to the upper surface.
_DENSITY_PARAMS: dict[str, dict[str, dict[str, float]]] = {
    "Peptide_A": {
        "clean": {
            "peptide_center": 5.18,
            "peptide_sigma": 0.52,
            "peptide_amplitude": 260.0,
            "tail_fraction": 0.38,
            "cosolvent_center": 5.10,
            "cosolvent_sigma": 0.60,
            "cosolvent_amplitude": 0.0,
        },
        "cosolvent": {
            "peptide_center": 4.88,
            "peptide_sigma": 0.34,
            "peptide_amplitude": 285.0,
            "tail_fraction": 0.14,
            "cosolvent_center": 4.78,
            "cosolvent_sigma": 0.26,
            "cosolvent_amplitude": 150.0,
        },
    },
    "Peptide_B": {
        "clean": {
            "peptide_center": 5.24,
            "peptide_sigma": 0.56,
            "peptide_amplitude": 240.0,
            "tail_fraction": 0.42,
            "cosolvent_center": 5.10,
            "cosolvent_sigma": 0.60,
            "cosolvent_amplitude": 0.0,
        },
        "cosolvent": {
            "peptide_center": 4.91,
            "peptide_sigma": 0.36,
            "peptide_amplitude": 262.0,
            "tail_fraction": 0.16,
            "cosolvent_center": 4.75,
            "cosolvent_sigma": 0.27,
            "cosolvent_amplitude": 132.0,
        },
    },
    "Peptide_C": {
        "clean": {
            "peptide_center": 5.32,
            "peptide_sigma": 0.62,
            "peptide_amplitude": 205.0,
            "tail_fraction": 0.52,
            "cosolvent_center": 5.10,
            "cosolvent_sigma": 0.60,
            "cosolvent_amplitude": 0.0,
        },
        "cosolvent": {
            "peptide_center": 4.83,
            "peptide_sigma": 0.32,
            "peptide_amplitude": 230.0,
            "tail_fraction": 0.11,
            "cosolvent_center": 4.82,
            "cosolvent_sigma": 0.24,
            "cosolvent_amplitude": 165.0,
        },
    },
}


def time_axis() -> np.ndarray:
    """Return the shared time axis for trajectory-level series [ns]."""
    n_points = int(round((TIME_STOP_NS - TIME_START_NS) / TIME_STRIDE_NS)) + 1
    return np.round(np.linspace(TIME_START_NS, TIME_STOP_NS, n_points), 2)


def z_axis() -> np.ndarray:
    """Return the shared z grid for density profiles [nm]."""
    n_points = int(round((Z_STOP_NM - Z_START_NM) / Z_STEP_NM)) + 1
    return np.round(np.linspace(Z_START_NM, Z_STOP_NM, n_points), 2)


# --------------------------------------------------------------------------- #
# Writing helpers
# --------------------------------------------------------------------------- #
def _write_xvg(path: Path, header_lines: list[str], data_lines: list[str]) -> None:
    """Write one Grace-format ``.xvg`` file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [_PROGRAM_LINE, *header_lines, *data_lines, ""]
    path.write_text("\n".join(lines), encoding="utf-8")


# --------------------------------------------------------------------------- #
# RMSD
# --------------------------------------------------------------------------- #
def write_rmsd(
    path: Path,
    rng: np.random.Generator,
    plateau_nm: float,
    plateau_sd_nm: float,
) -> None:
    """Write one ``rmsd.xvg`` file (fast relaxation + stable plateau)."""
    time_ns = time_axis()

    plateau = float(plateau_nm + rng.normal(0.0, plateau_sd_nm * 0.35))
    sd = float(max(plateau_sd_nm + rng.normal(0.0, plateau_sd_nm * 0.20), 0.004))

    # Correlated residual noise, rescaled to the requested standard deviation.
    residual = np.zeros(time_ns.size)
    for i in range(1, time_ns.size):
        residual[i] = 0.90 * residual[i - 1] + rng.normal(0.0, 1.0)
    residual = residual / residual.std(ddof=0) * sd

    relaxation = plateau * (1.0 - np.exp(-time_ns / 4.5))
    rmsd_nm = np.maximum(relaxation + residual, 0.015)

    header = [
        '@    title "RMSD"',
        '@    xaxis  label "Time (ns)"',
        '@    yaxis  label "RMSD (nm)"',
        "@TYPE xy",
        '@ s0 legend "RMSD"',
    ]
    data_lines = [f"{t:>9.2f}  {v:>11.6f}" for t, v in zip(time_ns, rmsd_nm, strict=True)]
    _write_xvg(path, header, data_lines)


# --------------------------------------------------------------------------- #
# Minimum interfacial distance
# --------------------------------------------------------------------------- #
def _baseline_track(
    rng: np.random.Generator, baseline_nm: float, sd_nm: float, n_points: int
) -> np.ndarray:
    """Mean-reverting, bounded baseline distance track [nm]."""
    track = np.empty(n_points)
    track[0] = baseline_nm
    for i in range(1, n_points):
        track[i] = 0.88 * track[i - 1] + 0.12 * baseline_nm + rng.normal(0.0, sd_nm)
    return track


def _split_lengths(
    rng: np.random.Generator, total: int, n_parts: int, min_len: int = 0
) -> list[int]:
    """Split ``total`` frames into ``n_parts`` random integer chunks."""
    if total <= 0 or n_parts <= 0:
        return []
    max_parts = max(total // max(min_len, 1), 1)
    n_parts = min(n_parts, max_parts)
    raw = rng.dirichlet(np.ones(n_parts)) * total
    lengths = np.maximum(np.floor(raw).astype(int), min_len)
    difference = int(total - lengths.sum())
    index = 0
    while difference != 0:
        i = index % n_parts
        if difference > 0:
            lengths[i] += 1
            difference -= 1
        elif lengths[i] > min_len:
            lengths[i] -= 1
            difference += 1
        index += 1
        if index > 100_000:  # pragma: no cover - defensive guard
            break
    return [int(value) for value in lengths]


def _occupancy(dist_nm: np.ndarray, time_ns: np.ndarray, eq_start_ns: float) -> float:
    """Fraction of production-window frames below the contact cutoff."""
    mask = (time_ns >= eq_start_ns) & (time_ns <= TIME_STOP_NS)
    return float(np.mean(dist_nm[mask] < CONTACT_CUTOFF_NM))


def _mindist_with_target_occupancy(
    seed: int,
    baseline_nm: float,
    target_occupancy: float,
    eq_start_ns: float = 20.0,
) -> np.ndarray:
    """Build a skewed distance track with a controlled contact occupancy.

    The trajectory alternates between a bound state (distance just below the
    contact cutoff) and transient desorption episodes (distance well above
    the cutoff).  The number of detached frames in the production window is
    chosen so that the realised contact occupancy matches
    ``target_occupancy`` (a fraction in ``[0, 1]``).

    The resulting distribution is strongly right-skewed, which is exactly why
    median / IQR / occupancy are more informative than the arithmetic mean.
    """
    time_ns = time_axis()
    n_points = time_ns.size
    rng = np.random.default_rng(seed)

    prod_start = int(np.searchsorted(time_ns, eq_start_ns, side="left"))
    n_prod = n_points - prod_start

    n_detached = int(round((1.0 - target_occupancy) * n_prod))
    n_detached = int(np.clip(n_detached, 0, n_prod))

    detached = np.zeros(n_points, dtype=bool)
    episode_lengths: list[int] = []
    if n_detached > 0:
        mean_episode = 55  # ~5.5 ns
        n_episodes = max(1, int(round(n_detached / mean_episode)))
        episode_lengths = _split_lengths(rng, n_detached, n_episodes, min_len=8)
        n_episodes = len(episode_lengths)
        n_contact = n_prod - n_detached
        gap_lengths = _split_lengths(rng, n_contact, n_episodes + 1, min_len=0)

        cursor = prod_start
        for episode_index, episode_length in enumerate(episode_lengths):
            cursor += gap_lengths[episode_index]
            stop = min(cursor + episode_length, n_points)
            detached[cursor:stop] = True
            cursor = stop

    # --- distance values ----------------------------------------------------
    baseline = _baseline_track(rng, baseline_nm, 0.018, n_points)
    contact_mask = ~detached
    # Bound frames stay strictly below the contact cutoff.
    bound_values = np.clip(baseline[contact_mask], 0.200, CONTACT_CUTOFF_NM - 0.001)

    values = np.empty(n_points)
    values[contact_mask] = bound_values

    # Detached episodes: transient excursions that rise above the cutoff and
    # relax back towards it.
    index = 0
    while index < n_points:
        if not detached[index]:
            index += 1
            continue
        stop = index
        while stop < n_points and detached[stop]:
            stop += 1
        length = stop - index
        local = np.arange(length, dtype=float)
        peak_frame = length / 2.0
        sigma = max(length / 3.0, 1.5)
        amplitude = rng.uniform(0.22, 0.55)
        bump = amplitude * np.exp(-(((local - peak_frame) / sigma) ** 2))
        values[index:stop] = CONTACT_CUTOFF_NM + 0.004 + bump
        index = stop

    # Early-time relaxation: the peptide starts slightly farther away and
    # approaches its steady-state contact distance during the first ~15 ns.
    relaxation = np.exp(-time_ns / 6.0) * 0.22
    values = values + relaxation * contact_mask

    return np.clip(values, 0.18, 1.60)


def write_mindist(path: Path, dist_nm: np.ndarray) -> float:
    """Write one ``mindist.xvg`` file; return its realised occupancy."""
    time_ns = time_axis()
    header = [
        '@    title "Minimum distance"',
        '@    xaxis  label "Time (ns)"',
        '@    yaxis  label "Distance (nm)"',
        "@TYPE xy",
        '@ s0 legend "Minimum distance"',
    ]
    data_lines = [f"{t:>9.2f}  {v:>11.6f}" for t, v in zip(time_ns, dist_nm, strict=True)]
    _write_xvg(path, header, data_lines)
    return _occupancy(dist_nm, time_ns, 20.0)


# --------------------------------------------------------------------------- #
# Z-density profiles
# --------------------------------------------------------------------------- #
def _surface_gate(z_nm: np.ndarray) -> np.ndarray:
    """Smooth gate that removes all species from the oxide slab."""
    t = np.clip((z_nm - (SLAB_MAX_NM + 0.02)) / 0.35, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _gaussian(z_nm: np.ndarray, center: float, sigma: float, amplitude: float) -> np.ndarray:
    return amplitude * np.exp(-0.5 * ((z_nm - center) / sigma) ** 2)


def write_density(
    path: Path,
    rng: np.random.Generator,
    peptide_center: float,
    peptide_sigma: float,
    peptide_amplitude: float,
    tail_fraction: float,
    cosolvent_center: float,
    cosolvent_sigma: float,
    cosolvent_amplitude: float,
) -> None:
    """Write one ``density.xvg`` file with Peptide and Cosolvent columns."""
    z_nm = z_axis()
    gate = _surface_gate(z_nm)

    peptide = _gaussian(z_nm, peptide_center, peptide_sigma, peptide_amplitude)
    peptide += _gaussian(
        z_nm, peptide_center + 0.95, peptide_sigma * 2.4, peptide_amplitude * tail_fraction
    )
    peptide *= gate
    peptide = np.clip(peptide + rng.normal(0.0, 0.010, z_nm.size), 0.0, None)

    cosolvent = _gaussian(z_nm, cosolvent_center, cosolvent_sigma, cosolvent_amplitude)
    cosolvent *= gate
    # Noise scales with the signal, so the `clean` runs keep the cosolvent
    # series exactly at zero.
    cosolvent_noise_sd = 0.007 * min(1.0, cosolvent_amplitude / 150.0)
    cosolvent = np.clip(
        cosolvent + rng.normal(0.0, cosolvent_noise_sd, z_nm.size), 0.0, None
    )

    # Hard guarantee: no species inside the oxide slab.
    in_slab = (z_nm >= SLAB_MIN_NM - 1e-9) & (z_nm <= SLAB_MAX_NM + 1e-9)
    peptide[in_slab] = 0.0
    cosolvent[in_slab] = 0.0

    header = [
        '@    title "Partial density"',
        '@    xaxis  label "z (nm)"',
        '@    yaxis  label "Density (kg m^-3)"',
        "@TYPE xy",
        '@ s0 legend "Peptide"',
        '@ s1 legend "Cosolvent"',
    ]
    data_lines = [
        f"{z:>9.2f}  {p:>11.6f}  {c:>11.6f}"
        for z, p, c in zip(z_nm, peptide, cosolvent, strict=True)
    ]
    _write_xvg(path, header, data_lines)


# --------------------------------------------------------------------------- #
# Campaign assembly
# --------------------------------------------------------------------------- #
def generate_sample(data_dir: Path | str, seed: int = SEED) -> Path:
    """Generate the complete synthetic campaign under ``data_dir``.

    Returns the resolved dataset directory.
    """
    data_dir = Path(data_dir)
    if data_dir.exists():
        shutil.rmtree(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)

    root_rng = np.random.default_rng(seed)

    for peptide in PEPTIDES:
        for condition in CONDITIONS:
            plateau_nm, plateau_sd_nm = _RMSD_PLATEAU[peptide][condition]
            density_params = _DENSITY_PARAMS[peptide][condition]
            baseline_nm = _MIN_DIST_BASELINE[peptide][condition]
            occ_low, occ_high = _OCCUPANCY_TARGET[peptide][condition]

            for replicate_index, replicate in enumerate(REPLICATES):
                run_dir = data_dir / condition / peptide / replicate
                run_dir.mkdir(parents=True, exist_ok=True)

                run_seed = int(root_rng.integers(0, 2**31 - 1))
                run_rng = np.random.default_rng(run_seed)

                write_rmsd(
                    run_dir / "rmsd.xvg",
                    run_rng,
                    plateau_nm + 0.004 * replicate_index,
                    plateau_sd_nm,
                )

                target_fraction = float(
                    root_rng.uniform(occ_low, occ_high) / 100.0
                )
                dist_nm = _mindist_with_target_occupancy(
                    seed=run_seed + 1, baseline_nm=baseline_nm, target_occupancy=target_fraction
                )
                write_mindist(run_dir / "mindist.xvg", dist_nm)

                write_density(
                    run_dir / "density.xvg",
                    run_rng,
                    peptide_center=density_params["peptide_center"]
                    + float(run_rng.normal(0.0, 0.025)),
                    peptide_sigma=density_params["peptide_sigma"]
                    * float(1.0 + run_rng.normal(0.0, 0.03)),
                    peptide_amplitude=density_params["peptide_amplitude"]
                    * float(1.0 + run_rng.normal(0.0, 0.04)),
                    tail_fraction=density_params["tail_fraction"],
                    cosolvent_center=density_params["cosolvent_center"]
                    + float(run_rng.normal(0.0, 0.02)),
                    cosolvent_sigma=density_params["cosolvent_sigma"]
                    * float(1.0 + run_rng.normal(0.0, 0.03)),
                    cosolvent_amplitude=density_params["cosolvent_amplitude"]
                    * float(1.0 + run_rng.normal(0.0, 0.05)),
                )

    return data_dir


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Generate deterministic synthetic GROMACS-style .xvg sample data."
    )
    parser.add_argument(
        "--data-dir",
        default="data/sample",
        help="Directory that receives the generated sample campaign (default: data/sample).",
    )
    parser.add_argument(
        "--seed", type=int, default=SEED, help="Master random seed (default: 42)."
    )
    args = parser.parse_args(argv)

    target = generate_sample(args.data_dir, seed=args.seed)
    n_files = len(list(target.rglob("*.xvg")))
    print(f"Generated {n_files} synthetic .xvg files in {target}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
