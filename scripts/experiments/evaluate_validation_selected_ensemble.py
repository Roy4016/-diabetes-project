#!/usr/bin/env python3
"""Select HGB/CatBoost blend weights on inner patients; score saved outer OOF."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from diabetes_project.meps_30d_transfer import common_matrix_meps, common_matrix_uci, group_support, load_events
from run_ccs_catboost_5fold import prepare_features
from run_ccs_ensemble_imbalance_5fold import selected_catboost_trials
from run_dual_external_meps_nhanes import hospital_frame, load_reference
from run_meps_30d_joint_transfer import fit_meps_teacher
from run_paper_fair_comparison import fit_catboost

KEYS = ["encounter_id", "patient_nbr", "y_true", "Fold"]


def aligned(reference: pd.DataFrame, path: Path, columns: list[str]) -> pd.DataFrame:
    data = pd.read_csv(path, usecols=KEYS + columns)
    if len(data) != len(reference) or data.encounter_id.duplicated().any():
        raise ValueError(f"Different cohort in {path}")
    data = data.set_index("encounter_id").loc[reference.encounter_id].reset_index()
    if not data[KEYS].equals(reference[KEYS]):
        raise ValueError(f"Encounter/patient/label/fold mismatch in {path}")
    return data


def metrics(y: np.ndarray, p: np.ndarray) -> dict:
    n_top = max(1, int(np.floor(0.10 * len(y))))
    top = np.zeros(len(y), dtype=bool)
    top[np.argsort(-p, kind="stable")[:n_top]] = True
    tp = int(np.sum(top & (y == 1)))
    precision = tp / n_top
    recall = tp / int(np.sum(y))
    return {
        "PR_AUC": average_precision_score(y, p),
        "AUROC": roc_auc_score(y, p),
        "Precision": precision,
        "Recall": recall,
        "F1": 2 * precision * recall / (precision + recall),
        "Brier": brier_score_loss(y, p),
    }


def choose_weight(y: np.ndarray, hgb: np.ndarray, cat: np.ndarray,
                  weights: np.ndarray) -> tuple[float, list[dict]]:
    trials = [{"HGB_Weight": float(w),
               "CatBoost_Weight": float(1 - w),
               "Validation_AP": float(average_precision_score(y, w * hgb + (1 - w) * cat))}
              for w in weights]
    # Prefer 50:50 on an exact tie, then the lower HGB weight.
    best = min(trials, key=lambda r: (-r["Validation_AP"], abs(r["HGB_Weight"] - .5),
                                      r["HGB_Weight"]))
    return best["HGB_Weight"], trials


def run(args: argparse.Namespace) -> None:
    if args.seed != 777 or args.threads < 1:
        raise ValueError("Saved final OOF requires seed 777 and positive thread count")
    reference = load_reference(args.reference_oof)[KEYS]
    assignments = pd.read_csv(args.assignments).set_index("encounter_id").loc[reference.encounter_id].reset_index()
    if not assignments[KEYS].equals(reference):
        raise ValueError("Saved inner assignments do not match final outer folds")
    clinical = aligned(reference, args.clinical_oof, ["ccs_only_hgb", "catboost_raw_plus_ccs"])
    meps = aligned(reference, args.meps_oof, ["ccs_only_hgb", "all_disease_meps_teacher_catboost"])
    if not np.array_equal(clinical.ccs_only_hgb, meps.ccs_only_hgb):
        raise ValueError("Clinical and MEPS HGB OOF differ")

    frames = prepare_features(args, reference)
    cat_frame, categorical = frames["append"]
    selected = selected_catboost_trials(args.catboost_trials)
    weights = np.linspace(0, 1, 11)
    if args.meps:
        hospital, _ = hospital_frame(args, reference)
        events, linked, groups = load_events(args.event_data, args.event_ccs, args.top_groups)
        common_uci = common_matrix_uci(hospital, groups)
        common_meps, _ = common_matrix_meps(events, linked, groups)
        support = group_support(common_uci, common_meps, groups)
        risk, _ = fit_meps_teacher(common_meps, events.readmission_30d.to_numpy(dtype=int),
                                   events.person_key.to_numpy(), common_uci, args)
        meps_frame = cat_frame.copy()
        meps_frame["meps_30d_teacher_risk"] = risk
        meps_frame["meps_ccs_log_support"] = support
    else:
        meps_frame = None

    args.outdir.mkdir(parents=True, exist_ok=True)
    oof = reference.copy()
    fold_rows, trial_rows, validation_rows = [], [], []
    for fold in range(1, 6):
        val = assignments[f"inner_val_{fold}"].eq(1).to_numpy()
        outer_train = reference.Fold.ne(fold).to_numpy()
        test = ~outer_train
        train = outer_train & ~val
        if np.any(val & test) or set(reference.loc[train, "patient_nbr"]) & set(reference.loc[val, "patient_nbr"]):
            raise ValueError(f"Patient overlap or outer-test contamination in fold {fold}")
        saved_val = pd.read_csv(args.validation_dir / f"validation_fold_{fold}.csv.gz")
        saved_hgb = saved_val.loc[saved_val.Model.eq("ccs_only_hgb")]
        if saved_hgb.encounter_id.duplicated().any() or len(saved_hgb) != int(val.sum()):
            raise ValueError(f"Incomplete HGB validation prediction in fold {fold}")
        saved_hgb = saved_hgb.set_index("encounter_id").loc[reference.loc[val, "encounter_id"]].reset_index()
        if not (saved_hgb.patient_nbr.to_numpy() == reference.loc[val, "patient_nbr"].to_numpy()).all() or not (
            saved_hgb.y_true.to_numpy() == reference.loc[val, "y_true"].to_numpy()).all():
            raise ValueError(f"HGB validation alignment mismatch in fold {fold}")
        y_val = reference.loc[val, "y_true"].to_numpy(dtype=int)
        h_val = saved_hgb.probability.to_numpy(dtype=float)
        h_test = clinical.loc[test, "ccs_only_hgb"].to_numpy(dtype=float)
        for variant, frame, outer_cat in (
            ("clinical", cat_frame, clinical.catboost_raw_plus_ccs),
            ("meps", meps_frame, meps.all_disease_meps_teacher_catboost),
        ):
            if frame is None:
                continue
            _, c_val = fit_catboost(frame.loc[train].reset_index(drop=True),
                                    reference.loc[train, "y_true"].to_numpy(dtype=int),
                                    frame.loc[val].reset_index(drop=True), categorical,
                                    selected.loc[fold], args)
            weight, trials = choose_weight(y_val, h_val, c_val, weights)
            trial_rows.extend({"Variant": variant, "Fold": fold, **row} for row in trials)
            validation_rows.extend({"Variant": variant, "Fold": fold,
                                    "encounter_id": eid, "patient_nbr": pid, "y_true": int(y),
                                    "HGB_Probability": float(h), "CatBoost_Probability": float(c)}
                                   for eid, pid, y, h, c in zip(reference.loc[val, "encounter_id"],
                                                                 reference.loc[val, "patient_nbr"],
                                                                 y_val, h_val, c_val))
            c_test = outer_cat.loc[test].to_numpy(dtype=float)
            y_test = reference.loc[test, "y_true"].to_numpy(dtype=int)
            for label, w in (("validation_selected", weight), ("fixed_50_50", .5),
                             ("exploratory_30_70", .3)):
                p = w * h_test + (1 - w) * c_test
                name = f"{variant}_{label}"
                oof.loc[test, name] = p
                fold_rows.append({"Variant": variant, "Fold": fold, "Policy": label,
                                  "HGB_Weight": w, "CatBoost_Weight": 1 - w,
                                  **metrics(y_test, p)})
            print(f"[Fold {fold}] {variant}: validation selected HGB/CatBoost="
                  f"{weight:.1f}/{1-weight:.1f}; test AP="
                  f"{fold_rows[-3]['PR_AUC']:.6f}", flush=True)

    folds = pd.DataFrame(fold_rows)
    trials = pd.DataFrame(trial_rows)
    folds.to_csv(args.outdir / "fold_metrics.csv", index=False)
    trials.to_csv(args.outdir / "validation_weight_grid.csv", index=False)
    pd.DataFrame(validation_rows).to_csv(args.outdir / "validation_predictions.csv.gz", index=False)
    oof.to_csv(args.outdir / "oof_all.csv.gz", index=False)
    summary = folds.groupby(["Variant", "Policy"], as_index=False).agg(
        {metric: ["mean", "std"] for metric in ("PR_AUC", "AUROC", "Precision", "Recall", "F1", "Brier")})
    summary.columns = ["Variant", "Policy"] + [f"{metric}_{stat}" for metric, stat in summary.columns.tolist()[2:]]
    summary.to_csv(args.outdir / "summary.csv", index=False)
    (args.outdir / "run.json").write_text(json.dumps({
        "seed": args.seed, "reference_oof": str(args.reference_oof),
        "clinical_oof": str(args.clinical_oof), "meps_oof": str(args.meps_oof),
        "assignments": str(args.assignments), "validation_dir": str(args.validation_dir),
        "catboost_trials": str(args.catboost_trials), "weights": weights.tolist(),
        "selection": "maximize inner validation AP independently within each outer training fold",
        "tie_break": "closest to 50:50, then lower HGB weight",
        "test": "apply selected weight to previously saved full-outer-train OOF components",
        "note": "CatBoost hyperparameters were selected previously on an inner subset of each outer training fold; weight selection uses the saved independent assignment and remains exploratory.",
    }, indent=2) + "\n")
    print(summary.to_string(index=False, float_format=lambda x: f"{x:.6f}"), flush=True)
    print(f"Saved to {args.outdir}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hospital", type=Path, default=ROOT / "data/raw/uci/diabetic_data.csv")
    parser.add_argument("--ccs-file", type=Path, default=ROOT / "data/raw/ahrq/Single_Level_CCS_2015.zip")
    parser.add_argument("--reference-oof", type=Path, default=ROOT / "results/meps_event_ccs_group_hgb_seed777/oof_all.csv")
    parser.add_argument("--clinical-oof", type=Path, default=ROOT / "results/ccs_catboost_5fold_seed777/oof_all.csv.gz")
    parser.add_argument("--meps-oof", type=Path, default=ROOT / "results/meps_all_disease_30d_transfer_seed777/oof_all.csv.gz")
    parser.add_argument("--catboost-trials", type=Path, default=ROOT / "results/ccs_catboost_5fold_seed777/catboost_inner_trials.csv")
    parser.add_argument("--assignments", type=Path, default=ROOT.parent / "Bhuvan_Rajpoot_SSRN/5-fold-reproduce/results/five_fold/fold_assignments.csv.gz")
    parser.add_argument("--validation-dir", type=Path, default=ROOT / "results/validation_f1_threshold_seed777")
    parser.add_argument("--event-data", type=Path, default=ROOT / "data/processed/meps_events_all_disease_2008_2012/meps_all_disease_event_30d_model.csv")
    parser.add_argument("--event-ccs", type=Path, default=ROOT / "data/processed/meps_events_all_disease_2008_2012/meps_inpatient_event_ccs.csv")
    parser.add_argument("--outdir", type=Path, default=ROOT / "results/validation_selected_ensemble_seed777")
    parser.add_argument("--meps", action="store_true", help="Also train inner-validation MEPS CatBoost")
    parser.add_argument("--top-groups", type=int, default=64)
    parser.add_argument("--teacher-iterations", type=int, default=400)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--seed", type=int, default=777)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
