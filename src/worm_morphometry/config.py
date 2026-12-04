"""Repository paths and typed configuration loaders."""
from __future__ import annotations

import csv
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import pandas as pd

ROOT: Path = Path(__file__).resolve().parents[2]
CONFIG_DIR: Path = ROOT / "config"
PLATES_CSV: Path = CONFIG_DIR / "plates.csv"
CONDITIONS_CSV: Path = CONFIG_DIR / "conditions.csv"
CALIBRATION_CSV: Path = CONFIG_DIR / "calibration.csv"
MANIFEST_CSV: Path = CONFIG_DIR / "manifest.csv"

COLAB_OUT_DIR: Path = ROOT / "colab_out"
RESULTS_DIR: Path = ROOT / "results"
TABLES_DIR: Path = RESULTS_DIR / "tables"
FIGURES_DIR: Path = RESULTS_DIR / "figures"


def load_plates() -> "pd.DataFrame":
    """Return config/plates.csv as a DataFrame."""
    import pandas as pd

    return pd.read_csv(PLATES_CSV)


def load_conditions() -> "pd.DataFrame":
    """Return config/conditions.csv as a DataFrame."""
    import pandas as pd

    return pd.read_csv(CONDITIONS_CSV)


def load_calibration() -> "pd.DataFrame":
    """Return config/calibration.csv as a DataFrame."""
    import pandas as pd

    return pd.read_csv(CALIBRATION_CSV)


def load_manifest() -> "pd.DataFrame":
    """Return config/manifest.csv as a DataFrame."""
    import pandas as pd

    return pd.read_csv(MANIFEST_CSV)


def _read_plates() -> list[dict[str, str]]:
    with PLATES_CSV.open(newline="") as fh:
        return [
            {k: (v or "").strip() for k, v in row.items()}
            for row in csv.DictReader(fh)
            if (row.get("condition") or "").strip()
        ]


def px_per_um(magnification: float | str) -> float:
    """Look up px_per_um for a magnification from config/calibration.csv."""
    target = float(magnification)
    with CALIBRATION_CSV.open(newline="") as fh:
        for row in csv.DictReader(fh):
            mag = (row.get("magnification") or "").strip()
            px = (row.get("px_per_um") or "").strip()
            if mag and px and float(mag) == target:
                return float(px)
    raise KeyError(
        f"No calibration entry for magnification {magnification!r} in {CALIBRATION_CSV}"
    )


def plate_conditions() -> list[str]:
    """Return every condition in plates.csv, in file order.

    The authoritative condition set: anything measured but absent from this list has no
    resolved provenance and must not be reported as a condition.
    """
    return [r["condition"] for r in _read_plates()]


def dpy_conditions() -> list[str]:
    """Return conditions where in_dpy_arm == 'yes', in plates.csv order."""
    return [r["condition"] for r in _read_plates() if r["in_dpy_arm"] == "yes"]


def control_conditions() -> list[str]:
    """Return conditions where role == 'control_EV', in plates.csv order."""
    return [r["condition"] for r in _read_plates() if r["role"] == "control_EV"]


def strain_label(strain: str) -> str:
    """Format a strain identifier for display ('A' -> 'Strain A')."""
    return f"Strain {strain}" if len(strain) == 1 and strain.isalpha() else strain


def dpy_strain_pairs() -> list[tuple[str, str, str]]:
    """Return (strain_label, ev_condition, dpy_condition) pairs for the dpy arm."""
    rows = [r for r in _read_plates() if r["in_dpy_arm"] == "yes"]
    dpy_by_strain = {
        r["strain"]: r["condition"] for r in rows if r["role"] == "probe_dpy"
    }
    pairs: list[tuple[str, str, str]] = []
    for r in rows:
        if r["role"] == "control_EV" and r["strain"] in dpy_by_strain:
            pairs.append(
                (strain_label(r["strain"]), r["condition"], dpy_by_strain[r["strain"]])
            )
    return pairs
