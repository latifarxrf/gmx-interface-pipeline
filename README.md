# gmx-interface-pipeline

Reproducible Python pipeline for automated extraction, distribution-aware statistical aggregation, and publication-grade visualization of multi-replica GROMACS `.xvg` trajectories at molecule–oxide interfaces.

[![CI](https://github.com/latifarxrf/gmx-interface-pipeline/actions/workflows/ci.yml/badge.svg)](https://github.com/latifarxrf/gmx-interface-pipeline/actions/workflows/ci.yml)
![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![Stack](https://img.shields.io/badge/Stack-NumPy%20%7C%20Pandas%20%7C%20Matplotlib-0072B2)
![License: MIT](https://img.shields.io/badge/License-MIT-009E73)
![Data: NDA-Safe Synthetic](https://img.shields.io/badge/Data-NDA--Safe%20Synthetic-D55E00)

## Problem Statement

Multi-replica interfacial molecular dynamics (MD) campaigns routinely generate dozens of Grace-formatted GROMACS `.xvg` outputs (`gmx rms`, `gmx mindist`, `gmx density`) across solvent conditions, adsorbates, and independent replicates. Handling these files manually in spreadsheets or ad-hoc notebooks introduces silent errors—inconsistent equilibration cutoffs, dropped metadata headers, non-reproducible plotting styles, and broken cross-condition pairings.

More critically, interfacial minimum-distance (`MinDist`) traces are strongly right-skewed: adsorbed species remain near the contact floor (`~0.25–0.32 nm`) most of the time, punctuated by transient desorption excursions (`0.55–0.85 nm`). Reporting a naive arithmetic mean inflates the apparent separation distance and masks surface-retention shifts. This pipeline standardizes every replicate over a shared production window (`20–100 ns`) and pairs **median + inter-replicate IQR** with **direct contact occupancy (`MinDist < 0.35 nm`)** and **integrated interfacial density fractions (`4.40–5.40 nm`)**, turning raw `.xvg` directories into validated CSV tables and 300 DPI figures in one command.

## Pipeline Workflow

```mermaid
flowchart LR
    A["GROMACS .xvg Campaign<br/>(condition / peptide / replicate)"] --> B["src/xvg_parser.py<br/>Header & numeric parser"]
    B --> C["src/metrics.py<br/>Production window (20-100 ns)<br/>RMSD, Median/IQR, Occupancy, z-Integral"]
    C --> D["CSV Summaries<br/>summary_per_run.csv<br/>summary_comparative.csv"]
    C --> E["src/plotting.py<br/>300 DPI Okabe-Ito Figures"]
    D --> E
    F["src/generate_sample_xvg.py<br/>Deterministic seed=42 generator"] -. "--generate-sample" .-> A
```

| Module | Responsibility |
| :--- | :--- |
| `src/xvg_parser.py` | Dataset-agnostic Grace/GROMACS `.xvg` parser handling `#` comments, `@` directives (`title`, axis labels, `sN legend`), `&` multi-set breaks, and Fortran `d`/`D` exponents. |
| `src/metrics.py` | Computes per-run production-window (`20–100 ns`) RMSD mean/SD, MinDist median/IQR/mean, contact occupancy (`< 0.35 nm`), trapezoidal interfacial density fraction (`4.40–5.40 nm`), and paired `cosolvent - clean` deltas across replicates. |
| `src/plotting.py` | Renders three colorblind-safe (Okabe–Ito) 300 DPI publication figures with consistent styling, replicate uncertainty bands, and quantitative annotations. |
| `src/generate_sample_xvg.py` | Deterministically synthesizes a 54-file (`2 conditions × 3 peptides × 3 replicates × 3 observables`) NDA-safe GROMACS `.xvg` dataset (`seed=42`). |
| `src/run_pipeline.py` | CLI entrypoint orchestrating optional sample generation, metric extraction, CSV export, figure rendering, and stdout summary reporting. |

## Key Visuals

### 1. Conformational Stability (RMSD)
![RMSD stability across replicates](outputs/fig1_rmsd_stability.png)
All three peptides equilibrate within `20 ns` and maintain tight production plateaus (`0.1032–0.1515 nm`, replicate SD `≤ 0.0086 nm`), confirming structural stability prior to interfacial contact analysis.

### 2. Interfacial Contact Dynamics & Retention Shift
![Interfacial MinDist and contact occupancy](outputs/fig2_interfacial_contact.png)
Cosolvent addition increases direct contact occupancy (`MinDist < 0.35 nm`) across every adsorbate—most sharply for `Peptide_C`, which jumps `+29.38 pp` (from `32.59%` to `61.97%`) while its median interfacial distance tightens by `-0.1515 nm` (`0.4546` to `0.3031 nm`).

### 3. Normal-Axis (`z`) Density Redistribution
![Normal-axis z density profile](outputs/fig3_z_density_profile.png)
A localized cosolvent layer adjacent to the oxide slab (`3.50–4.40 nm`) concentrates peptide density inside the `1.0 nm` interfacial band (`4.40–5.40 nm`), raising interfacial mass fractions from `33.71–42.42%` (clean) to `69.14–78.20%` (cosolvent).

## Comparative Statistical Summary

Replicate-aggregated (`n = 3`) production-window (`20–100 ns`) metrics matching [`outputs/summary_comparative.csv`](outputs/summary_comparative.csv):

| Peptide | Condition | n | RMSD Mean ± SD (nm) | MinDist Median ± SD (nm) | Contact Occupancy ± SD (%) | Interfacial Fraction ± SD (%) | Δ Occupancy (pp) | Δ MinDist Median (nm) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Peptide_A` | `clean` | 3 | 0.1119 ± 0.0041 | 0.3089 ± 0.0065 | 68.0000 ± 2.5900 | 42.4167 ± 1.3400 | +11.7800 | -0.0391 |
| `Peptide_A` | `cosolvent` | 3 | 0.1032 ± 0.0086 | 0.2698 ± 0.0064 | 79.7767 ± 2.6700 | 72.4900 ± 0.5300 | +11.7800 | -0.0391 |
| `Peptide_B` | `clean` | 3 | 0.1347 ± 0.0025 | 0.3496 ± 0.0010 | 52.3500 ± 2.7200 | 38.2333 ± 1.0900 | +11.1100 | -0.0385 |
| `Peptide_B` | `cosolvent` | 3 | 0.1204 ± 0.0067 | 0.3110 ± 0.0034 | 63.4600 ± 1.4600 | 69.1400 ± 0.9900 | +11.1100 | -0.0385 |
| `Peptide_C` | `clean` | 3 | 0.1415 ± 0.0055 | 0.4546 ± 0.0104 | 32.5867 ± 1.6300 | 33.7133 ± 0.6900 | +29.3800 | -0.1515 |
| `Peptide_C` | `cosolvent` | 3 | 0.1515 ± 0.0046 | 0.3031 ± 0.0072 | 61.9667 ± 3.0200 | 78.1967 ± 1.0500 | +29.3800 | -0.1515 |

*Deltas (`Δ`) are computed as `cosolvent - clean` per peptide.*

## How to Run & Verify

```bash
# 1. Install dependencies (Python 3.10+)
pip install -r requirements.txt

# 2. Regenerate the deterministic synthetic dataset and run the full pipeline
python -m src.run_pipeline --generate-sample

# 3. Run the automated test suite (parser, generator, metrics, end-to-end CLI)
pytest -v
```

To run directly on your own GROMACS `.xvg` outputs arranged as `<data-dir>/<condition>/<peptide>/<replicate>/{rmsd,mindist,density}.xvg`:

```bash
python -m src.run_pipeline --data-dir /path/to/gmx_campaign --out-dir outputs --eq-start 20.0 --cutoff 0.35 --slab-min 3.50 --slab-max 4.40
```

## Data Provenance & NDA Compliance

All files under `data/sample/` are **100% synthetic, deterministic trajectories (`seed=42`)** generated by `src/generate_sample_xvg.py` in authentic GROMACS/Grace `.xvg` format using anonymized labels (`Peptide_A`, `Peptide_B`, `Peptide_C`; `clean` vs `cosolvent`; generic oxide slab). No proprietary sequences, substrates, force-field topologies, or confidential research datasets are included. Because `src/xvg_parser.py`, `src/metrics.py`, and `src/plotting.py` are strictly dataset-agnostic, the exact same pipeline runs without modification on real `gmx rms`, `gmx mindist`, and `gmx density` outputs.
