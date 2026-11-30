#!/usr/bin/env python3
"""Patient-within-fold paired AP bootstrap for validation-selected blend weights."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from run_paper_fair_comparison import paired_patient_bootstrap

ROOT = Path(__file__).resolve().parents[2]
KEYS = ["encounter_id", "patient_nbr", "y_true", "Fold"]
PAIRS = [
    ("clinical_validation_selected", "clinical_fixed_50_50"),
    ("clinical_validation_selected", "clinical_exploratory_30_70"),
    ("meps_validation_selected", "meps_fixed_50_50"),
    ("meps_validation_selected", "meps_exploratory_30_70"),
    ("meps_validation_selected", "clinical_validation_selected"),
]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--outdir", type=Path,
                        default=ROOT / "results/validation_selected_ensemble_seed777")
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=777)
    args = parser.parse_args()
    if args.bootstrap < 1:
        parser.error("--bootstrap must be positive")
    oof = pd.read_csv(args.outdir / "oof_all.csv.gz")
    expected = set(KEYS + [name for pair in PAIRS for name in pair])
    if missing := expected - set(oof):
        raise ValueError(f"Missing OOF columns: {sorted(missing)}")
    if len(oof) != 99343 or oof.encounter_id.duplicated().any() or oof.patient_nbr.nunique() != 69990:
        raise ValueError("OOF cohort differs from the audited 99,343 encounters / 69,990 patients")
    if set(oof.Fold) != {1, 2, 3, 4, 5} or oof.groupby("patient_nbr").Fold.nunique().max() != 1:
        raise ValueError("Fold assignments are incomplete or patients cross folds")
    if oof[list(expected - set(KEYS))].isna().any().any() or not np.isfinite(
        oof[list(expected - set(KEYS))].to_numpy(dtype=float)
    ).all():
        raise ValueError("Missing or nonfinite probabilities")
    paired_patient_bootstrap(oof, PAIRS, args.outdir, args.bootstrap, args.seed)


if __name__ == "__main__":
    main()
