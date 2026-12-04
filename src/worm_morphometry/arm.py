"""Loading the body-length arm, and the wider reviewed 2.5x set.

The single entry point for every analysis script. They all need the same thing: the
measurement table filtered to the plates that matter, restricted to the objects a
blinded human review accepted, with the plate metadata attached. Previously each
script re-implemented that, and the blinded-QC join key was rebuilt in six places in
two different spellings.

Two loaders, with deliberately different meanings:

``load_dpy_arm``        the six-plate body-length comparison (dpy_conditions()).
``load_25x_reviewed``   every reviewed 2.5x object, including the auxiliary C6/C7
                        plates and the rejected objects. For validation work that has
                        to reason about what was *thrown away*, not just what was kept.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from .config import TABLES_DIR, dpy_conditions, load_plates, strain_label


def obj_id(filename: str, object_label: int) -> str:
    """The blinded-QC join key: '{filename stem}__obj{label:02d}'."""
    return f"{Path(filename).stem}__obj{int(object_label):02d}"


def _attach_plate_metadata(df: pd.DataFrame) -> pd.DataFrame:
    """Attach ``strain`` and ``feed`` columns from config/plates.csv."""
    plates = load_plates()[["condition", "strain", "feed"]].copy()
    for col in ("condition", "strain", "feed"):
        plates[col] = plates[col].astype(str).str.strip()
    out = df.drop(columns=[c for c in ("strain", "feed") if c in df.columns])
    return out.merge(plates, on="condition", how="left")


def _load_reviewed(
    tables_dir: Path | str | None,
    conditions: list[str],
) -> pd.DataFrame:
    """per_object.csv restricted to ``conditions`` and to objects that were reviewed.

    Adds ``obj_id``, ``decision``, ``keep`` and the plate metadata. Keeps rejected
    objects: callers decide whether to drop them.
    """
    tables = Path(tables_dir) if tables_dir is not None else TABLES_DIR
    per_obj = pd.read_csv(tables / "per_object.csv")
    decisions = pd.read_csv(tables / "manual_qc_decisions.csv")

    per_obj = per_obj.copy()
    per_obj["obj_id"] = [
        obj_id(fn, lbl)
        for fn, lbl in zip(per_obj["filename"], per_obj["object_label"])
    ]
    per_obj = per_obj[per_obj["condition"].isin(set(conditions))].copy()
    merged = per_obj.merge(decisions[["obj_id", "decision"]], on="obj_id", how="inner")
    merged["keep"] = merged["decision"] == "keep"
    return _attach_plate_metadata(merged).reset_index(drop=True)


def load_dpy_arm(
    tables_dir: Path | str | None = None,
    *,
    reviewed: bool = True,
    gated: bool = False,
    write: bool | Path | str = False,
) -> pd.DataFrame:
    """The 2.5x body-length arm: the six ``dpy_conditions()`` plates.

    ``reviewed``  keep only objects the blinded review accepted (default True). This
                  IS the arm's quality control: a human rejected the clumps, rings and
                  debris by eye, and the headline figures are computed on this set.
    ``gated``     additionally keep only objects with an empty ``qc_flag`` (default
                  False). The deterministic geometric gate is the alternative,
                  model-free cross-check; the validation scripts quantify how far it
                  agrees with the human call, which is the point of having both.
    ``write``     also write the table to ``<tables_dir>/body_length_arm.csv``.
    """
    arm = _load_reviewed(tables_dir, dpy_conditions())
    if reviewed:
        arm = arm[arm["keep"]].copy()
    if gated:
        arm = arm[arm["qc_flag"].fillna("") == ""].copy()
    arm = arm.reset_index(drop=True)

    # per_object.csv also holds plates with no condition, and therefore no frame, which makes
    # pandas read the entire frame column as float. Every plate in the arm has frames, so
    # restore the integer dtype: otherwise the table is rewritten as 1.0 and churns on every run.
    arm["frame"] = pd.to_numeric(arm["frame"], errors="coerce").astype("Int64")

    if write:
        tables = Path(tables_dir) if tables_dir is not None else TABLES_DIR
        out_path = tables / "body_length_arm.csv" if write is True else Path(write)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        arm.to_csv(out_path, index=False)

    return arm


def load_25x_candidates(tables_dir: Path | str | None = None) -> pd.DataFrame:
    """The 2.5x objects offered for review: measured, with no review or gate filter.

    This is the input to the review UI. It deliberately does NOT consult
    ``manual_qc_decisions.csv``, because producing those decisions is the review's job.
    Includes the auxiliary C6/C7 plates, so the review covers everything at 2.5x.
    """
    order, _, _ = plate_25x_layout()
    tables = Path(tables_dir) if tables_dir is not None else TABLES_DIR
    per_obj = pd.read_csv(tables / "per_object.csv")
    per_obj = per_obj.copy()
    per_obj["obj_id"] = [
        obj_id(fn, lbl)
        for fn, lbl in zip(per_obj["filename"], per_obj["object_label"])
    ]
    sub = per_obj[per_obj["condition"].isin(set(order))].copy()
    return _attach_plate_metadata(sub).reset_index(drop=True)


def load_25x_reviewed(
    tables_dir: Path | str | None = None,
    *,
    keep_only: bool = True,
) -> pd.DataFrame:
    """Every reviewed 2.5x object, including the auxiliary C6/C7 plates.

    Unlike ``load_dpy_arm`` this is not restricted to the body-length arm, and it can
    retain rejected objects (``keep_only=False``) so validation work can ask what was
    excluded and whether that choice could have changed the conclusion.
    """
    order, _, _ = plate_25x_layout()
    merged = _load_reviewed(tables_dir, order)
    if keep_only:
        merged = merged[merged["keep"]].copy()
    return merged.reset_index(drop=True)


def plate_25x_layout(
    ev_label: str = "EV (L4440)",
) -> tuple[list[str], dict[str, tuple[str, str, str]], list[tuple[str, str, str]]]:
    """Derive the 2.5x plate order, display metadata and pairwise comparisons.

    Returns ``(order, meta, pairs)`` where ``order`` lists the 2.5x conditions with
    each strain's control first, ``meta`` maps a condition to
    ``(strain_label, feed_label, role_group)``, and ``pairs`` is the list of
    ``(test_condition, reference_condition, label)`` comparisons.
    """
    plates = load_plates()
    rows = [
        {k: ("" if pd.isna(v) else str(v).strip()) for k, v in rec.items()}
        for rec in plates.to_dict("records")
        if not pd.isna(rec.get("magnification")) and float(rec["magnification"]) == 2.5
    ]

    by_strain: dict[str, list[dict[str, str]]] = {}
    for r in rows:
        by_strain.setdefault(r["strain"], []).append(r)

    role_order = {"control_EV": 0, "control_gfp": 1, "probe_dpy": 2}
    role_group = {
        "control_EV": "control",
        "control_gfp": "spec_ctrl",
        "probe_dpy": "dpy",
    }

    ev_strains = [r["strain"] for r in rows if r["role"] == "control_EV"]
    ordered_strains = ev_strains + [s for s in by_strain if s not in ev_strains]

    order: list[str] = []
    meta: dict[str, tuple[str, str, str]] = {}
    rows_by_cond: dict[str, dict[str, str]] = {}
    for st in ordered_strains:
        for r in sorted(by_strain[st], key=lambda r: role_order.get(r["role"], 99)):
            cond, role = r["condition"], r["role"]
            rows_by_cond[cond] = r
            if role == "control_EV":
                feed = ev_label
            elif role == "control_gfp":
                feed = "GFP"
            else:
                feed = r["feed"]
            order.append(cond)
            meta[cond] = (strain_label(st), feed, role_group.get(role, role))

    ev_by_strain = {
        r["strain"]: r["condition"] for r in rows if r["role"] == "control_EV"
    }
    ref_ev = ev_by_strain.get("N2") or next(iter(ev_by_strain.values()))
    ref_strain_lbl = meta[ref_ev][0]

    pairs: list[tuple[str, str, str]] = []
    for cond in order:
        r = rows_by_cond[cond]
        if r["role"] == "control_EV":
            continue
        st_lbl, feed_lbl, _ = meta[cond]
        if r["strain"] in ev_by_strain:
            pairs.append((cond, ev_by_strain[r["strain"]], f"{st_lbl}: {feed_lbl} vs EV"))
        else:
            pairs.append((cond, ref_ev, f"{st_lbl} {feed_lbl} vs {ref_strain_lbl} EV"))

    return order, meta, pairs


__all__ = [
    "load_25x_candidates",
    "load_25x_reviewed",
    "load_dpy_arm",
    "obj_id",
    "plate_25x_layout",
]
