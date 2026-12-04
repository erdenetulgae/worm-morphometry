"""Authoritative repository paths and plate/config helpers."""
from __future__ import annotations

import csv
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = ROOT / "config"
PLATES_CSV = CONFIG_DIR / "plates.csv"
CONDITIONS_CSV = CONFIG_DIR / "conditions.csv"
CALIBRATION_CSV = CONFIG_DIR / "calibration.csv"

COLAB_OUT_DIR = ROOT / "colab_out"
RESULTS_DIR = ROOT / "results"
TABLES_DIR = RESULTS_DIR / "tables"
FIGURES_DIR = RESULTS_DIR / "figures"


def load_plates() -> "pd.DataFrame":
    """Return config/plates.csv as a pandas DataFrame."""
    import pandas as pd

    return pd.read_csv(PLATES_CSV)


def load_conditions() -> "pd.DataFrame":
    """Return config/conditions.csv as a pandas DataFrame."""
    import pandas as pd

    return pd.read_csv(CONDITIONS_CSV)


def load_calibration() -> "pd.DataFrame":
    """Return config/calibration.csv as a pandas DataFrame."""
    import pandas as pd

    return pd.read_csv(CALIBRATION_CSV)


def _read_plates() -> list[dict[str, str]]:
    with PLATES_CSV.open(newline="") as fh:
        return [
            {k: (v or "").strip() for k, v in row.items()}
            for row in csv.DictReader(fh)
            if (row.get("condition") or "").strip()
        ]


def dpy_conditions() -> list[str]:
    """Return the condition list where in_dpy_arm == 'yes'."""
    return [r["condition"] for r in _read_plates() if r["in_dpy_arm"] == "yes"]


def control_conditions() -> list[str]:
    """Return the condition list where role == 'control_EV'."""
    return [r["condition"] for r in _read_plates() if r["role"] == "control_EV"]


def strain_label(strain: str) -> str:
    """Format a strain identifier from plates.csv for display ('A' -> 'Strain A')."""
    return f"Strain {strain}" if len(strain) == 1 and strain.isalpha() else strain


def dpy_strain_pairs() -> list[tuple[str, str, str]]:
    """Derive (strain_label, ev_condition, dpy_condition) pairs from plates.csv.

    Matches each control_EV plate to the probe_dpy plate sharing its strain.
    """
    # Restricted to the body-length (dpy) arm on purpose. Plates outside it are
    # different magnifications and different readouts, and arm 1 contributes two
    # EV plates per strain (C1A/C1B, C2A/C2B), which would otherwise produce
    # duplicate pairs and pull 0.67x plates into the 2.5x comparison.
    rows = [r for r in _read_plates() if r["in_dpy_arm"] == "yes"]
    dpy_by_strain = {
        r["strain"]: r["condition"]
        for r in rows
        if r["role"] == "probe_dpy"
    }
    pairs: list[tuple[str, str, str]] = []
    for r in rows:
        if r["role"] == "control_EV" and r["strain"] in dpy_by_strain:
            pairs.append((strain_label(r["strain"]), r["condition"], dpy_by_strain[r["strain"]]))
    return pairs


def dpy_25x_meta(
    ev_label: str = "EV (L4440)",
) -> tuple[list[str], dict[str, tuple[str, str, str]]]:
    """Derive ordered 2.5x conditions and (strain_label, feed_label, style_group) map."""
    rows = [r for r in _read_plates() if r["magnification"] == "2.5"]
    by_strain: dict[str, list[dict[str, str]]] = {}
    for r in rows:
        by_strain.setdefault(r["strain"], []).append(r)

    role_order = {"control_EV": 0, "control_gfp": 1, "probe_dpy": 2}
    role_group = {"control_EV": "control", "control_gfp": "spec_ctrl", "probe_dpy": "dpy"}

    ev_strains = [r["strain"] for r in rows if r["role"] == "control_EV"]
    ordered_strains = ev_strains + [s for s in by_strain if s not in ev_strains]

    order: list[str] = []
    meta: dict[str, tuple[str, str, str]] = {}
    for st in ordered_strains:
        group_rows = sorted(by_strain[st], key=lambda r: role_order.get(r["role"], 99))
        for r in group_rows:
            cond = r["condition"]
            role = r["role"]
            if role == "control_EV":
                feed = ev_label
            elif role == "control_gfp":
                feed = "GFP"
            else:
                feed = r["feed"]
            order.append(cond)
            meta[cond] = (strain_label(st), feed, role_group.get(role, role))
    return order, meta


def dpy_25x_pairs() -> list[tuple[str, str, str]]:
    """Derive 2.5x pairwise comparison tuples (test_cond, ref_cond, label)."""
    order, meta = dpy_25x_meta(ev_label="EV")
    rows_by_cond = {r["condition"]: r for r in _read_plates()}
    ev_by_strain = {
        r["strain"]: r["condition"]
        for r in rows_by_cond.values()
        if r["magnification"] == "2.5" and r["role"] == "control_EV"
    }
    ref_ev = ev_by_strain.get("N2") or next(iter(ev_by_strain.values()))
    ref_strain_lbl = meta[ref_ev][0]
    pairs: list[tuple[str, str, str]] = []
    for cond in order:
        r = rows_by_cond[cond]
        if r["role"] == "control_EV":
            continue
        st = r["strain"]
        st_lbl, feed_lbl, _ = meta[cond]
        if st in ev_by_strain:
            pairs.append((cond, ev_by_strain[st], f"{st_lbl}: {feed_lbl} vs EV"))
        else:
            pairs.append((cond, ref_ev, f"{st_lbl} {feed_lbl} vs {ref_strain_lbl} EV"))
    return pairs


def px_per_um(magnification: float | str) -> float:
    """Look up px_per_um for a magnification from config/calibration.csv."""
    target = float(magnification)
    with CALIBRATION_CSV.open(newline="") as fh:
        for row in csv.DictReader(fh):
            mag = (row.get("magnification") or "").strip()
            px = (row.get("px_per_um") or "").strip()
            if mag and px and float(mag) == target:
                return float(px)
    raise KeyError(f"No calibration entry for magnification {magnification!r} in {CALIBRATION_CSV}")
