"""NDA-safe GROMACS interface analysis pipeline.

A small, dependency-light toolkit for extracting metrics from GROMACS
``.xvg`` trajectory output and producing publication-quality figures.
"""

__version__ = "1.0.0"

__all__ = [
    "xvg_parser",
    "generate_sample_xvg",
    "metrics",
    "plotting",
    "run_pipeline",
]
