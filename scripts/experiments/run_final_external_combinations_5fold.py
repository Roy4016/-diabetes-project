#!/usr/bin/env python3
"""Pairwise and three-source external augmentation of the saved CCS CatBoost.

CDC: CatBoost teacher poor-health score (one feature).
MEPS: all-disease 30-day CatBoost teacher risk and CCS support (two features).
CMS: national condition rate and mapping indicator (two features).
Only the UCI CatBoost receives external features; saved CCS HGB is the fixed
50:50 fusion partner. All UCI fits use the saved patient-disjoint outer folds.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from diabetes_project.meps_30d_transfer import (  # noqa: E402
    common_matrix_meps, common_matrix_uci, group_support, load_events,
)
from run_ccs_external_catboost_5fold import chosen_ccs_parameters, make_features  # noqa: E402
from run_cms_meps_cdc_catboost import aligned_saved  # noqa: E402
from run_dual_external_meps_nhanes import hospital_frame, load_reference  # noqa: E402
from run_meps_30d_joint_transfer import fit_meps_teacher  # noqa: E402
from run_paper_fair_comparison import fit_catboost, summarize  # noqa: E402
from analyze_diagnosis_raw_ccs_5fold import bootstrap_metrics  # noqa: E402

KEYS = ["encounter_id", "patient_nbr", "y_true", "Fold"]
BASE = "ccs_hgb_catboost_raw_plus_ccs_50"
HGB = "ccs_only_hgb"
SINGLE_OOF = {
    "cdc": ("cdc_oof", "ccs_hgb_ccs_catboost_cdc_cbteacher_50", "ccs_hgb_ccs_catboost_50"),
    "cms": ("cms_oof", "ccs_hgb_ccs_catboost_cms_50", "ccs_hgb_ccs_catboost_50"),
    "meps": ("meps_oof", "all_disease_meps_teacher_hgb50", BASE),
}
SINGLE_NAMES = {
    "cdc": "ccs_hgb_ccs_catboost_cdc_cbteacher_50",
    "cms": "ccs_hgb_ccs_catboost_cms_50",
    "meps": "ccs_hgb_ccs_catboost_meps_all_disease_50",
}
EXTERNAL = {
    "cdc": ["cdc_poor_health"],
    "meps": ["meps_30d_teacher_risk", "meps_ccs_log_support"],
    "cms": ["cms_readmission_rate", "cms_mapped"],
}
COMBINATIONS = {
    "cms_meps": ("cms", "meps"),
    "cms_cdc": ("cms", "cdc"),
    "meps_cdc": ("meps", "cdc"),
    "cms_meps_cdc": ("cms", "meps", "cdc"),
}


def saved_predictions(args, reference):
    base = aligned_saved(reference, args.ccs_oof, [HGB, "catboost_raw_plus_ccs", BASE])
    if not np.allclose(base[BASE], (base[HGB] + base.catboost_raw_plus_ccs) / 2,
                       rtol=0, atol=1e-12):
        raise ValueError("Saved baseline is not a 50:50 probability blend")
    if not np.allclose(base[HGB], reference.p_ccs_only_hgb, rtol=0, atol=1e-12):
        raise ValueError("Saved HGB disagrees with the reference fold OOF")
    singles = {}
    for source, (argument, column, source_baseline) in SINGLE_OOF.items():
        saved = aligned_saved(reference, getattr(args, argument), [column, source_baseline])
        if not np.allclose(saved[source_baseline], base[BASE], rtol=0, atol=1e-12):
            raise ValueError(f"{source} single-source baseline differs from the reference")
        singles[source] = saved[column].to_numpy(dtype=float)
        if not np.isfinite(singles[source]).all() or np.any((singles[source] < 0) | (singles[source] > 1)):
            raise ValueError(f"Invalid {source} single-source OOF probabilities")
    return base, singles


def add_meps_teacher(args, reference, frame):
    hospital, _ = hospital_frame(args, reference)
    events, linked, groups = load_events(args.meps_events, args.meps_event_ccs, args.top_groups)
    if events.empty or linked.empty or events.readmission_30d.nunique() != 2:
        raise ValueError("All-disease MEPS events or labels are incomplete")
    common_uci = common_matrix_uci(hospital, groups)
    common_meps, _ = common_matrix_meps(events, linked, groups)
    support = group_support(common_uci, common_meps, groups)
    risk, diagnostic = fit_meps_teacher(
        common_meps, events.readmission_30d.to_numpy(dtype=int),
        events.person_key.to_numpy(), common_uci, args,
    )
    frame["meps_30d_teacher_risk"] = risk
    frame["meps_ccs_log_support"] = support
    return {
        "events": int(len(events)), "persons": int(events.person_key.nunique()),
        "positive_events": int(events.readmission_30d.sum()),
        "linked_ccs_records": int(len(linked)), "selected_groups": int(len(groups)),
        "validation": diagnostic,
    }


def paired_table(summary, pairs):
    by_model = summary.set_index("Model")
    rows = []
    for treatment, control in pairs:
        rows.append({
            "Model": "Ensemble", "Treatment": treatment, "Control": control,
            "Delta_PR_AUC": float(by_model.loc[treatment, "PR_AUC_mean"] - by_model.loc[control, "PR_AUC_mean"]),
            "Delta_AUROC": float(by_model.loc[treatment, "AUROC_mean"] - by_model.loc[control, "AUROC_mean"]),
            "Delta_F1": float(by_model.loc[treatment, "F1_mean"] - by_model.loc[control, "F1_mean"]),
            "Delta_Brier": float(by_model.loc[treatment, "Brier_mean"] - by_model.loc[control, "Brier_mean"]),
        })
    return pd.DataFrame(rows)


def run(args):
    if args.seed != 777 or args.threads < 1 or args.teacher_iterations < 1 or args.top_groups < 1:
        raise ValueError("Saved reference requires seed 777 and positive model settings")
    if args.bootstrap < 0 or not 0 < args.alert_fraction < 1:
        raise ValueError("Invalid bootstrap or alert fraction")
    reference = load_reference(args.reference_oof)
    baseline, singles = saved_predictions(args, reference)
    choices = chosen_ccs_parameters(args.ccs_trials)
    if args.audit_only:
        for path in (args.hospital, args.ccs_file, args.cdc, args.cms_prior,
                     args.meps_events, args.meps_event_ccs):
            if not path.is_file():
                raise FileNotFoundError(path)
        print(f"[Audit] {len(reference):,} UCI encounters, "
              f"{reference.patient_nbr.nunique():,} patients, 5 patient-disjoint folds; "
              "all source paths and saved OOF align", flush=True)
        return

    # This reuses the final one-source implementation: CatBoost CDC teacher,
    # two CMS variables, and the original 49 raw+CCS UCI predictors.
    args.cdc_teacher = "catboost"
    frame, categorical, audit = make_features(args, reference)
    base_columns = frame.columns[:49].tolist()
    if len(base_columns) != 49 or set(EXTERNAL["cdc"] + EXTERNAL["cms"]) & set(base_columns):
        raise ValueError("Expected exactly 49 raw+CCS UCI baseline predictors")
    meps_audit = add_meps_teacher(args, reference, frame)
    all_external = [feature for names in EXTERNAL.values() for feature in names]
    if frame[all_external].isna().any().any() or not np.isfinite(frame[all_external].to_numpy(dtype=float)).all():
        raise ValueError("External feature construction produced missing/nonfinite values")

    args.outdir.mkdir(parents=True, exist_ok=True)
    oof = reference[KEYS].copy()
    oof[BASE] = baseline[BASE].to_numpy(dtype=float)
    for source, scores in singles.items():
        oof[SINGLE_NAMES[source]] = scores
    names = list(oof.columns[4:])
    for fold in range(1, 6):
        train = reference.Fold.ne(fold).to_numpy()
        test = reference.Fold.eq(fold).to_numpy()
        y_train = reference.loc[train, "y_true"].to_numpy(dtype=int)
        hgb_test = baseline.loc[test, HGB].to_numpy(dtype=float)
        for combination, sources in COMBINATIONS.items():
            columns = base_columns + [feature for source in sources for feature in EXTERNAL[source]]
            model, probability = fit_catboost(
                frame.loc[train, columns].reset_index(drop=True), y_train,
                frame.loc[test, columns].reset_index(drop=True), categorical,
                choices.loc[fold], args,
            )
            cat_name = f"ccs_catboost_{combination}"
            blend_name = f"ccs_hgb_ccs_catboost_{combination}_50"
            oof.loc[test, cat_name] = probability
            oof.loc[test, blend_name] = 0.5 * (hgb_test + probability)
            print(f"[Fold {fold}] {combination}: {len(columns)} input features", flush=True)
        oof.loc[test].to_csv(args.outdir / f"oof_fold_{fold}.csv.gz", index=False)

    names += [f"ccs_hgb_ccs_catboost_{name}_50" for name in COMBINATIONS]
    cat_names = [f"ccs_catboost_{name}" for name in COMBINATIONS]
    if oof[names + cat_names].isna().any().any():
        raise ValueError("Missing outer-test probabilities")
    oof.to_csv(args.outdir / "oof_all.csv.gz", index=False)
    summary = summarize(oof, names + cat_names, args.outdir, args.alert_fraction)
    pairs = [(name, BASE) for name in names if name != BASE]
    triple = "ccs_hgb_ccs_catboost_cms_meps_cdc_50"
    pairs += [(triple, f"ccs_hgb_ccs_catboost_{pair}_50") for pair in
              ("cms_meps", "cms_cdc", "meps_cdc")]
    comparison = paired_table(summary, pairs)
    comparison.to_csv(args.outdir / "paired_deltas.csv", index=False)
    if args.bootstrap:
        predictions = {f"Ensemble | {name}": oof[name].to_numpy(dtype=float) for name in names}
        bootstrap = bootstrap_metrics(reference, predictions, comparison, args.bootstrap, args.seed)
        bootstrap.to_csv(args.outdir / "paired_bootstrap.csv", index=False)

    config = {
        "seed": args.seed, "folds": 5, "cohort_rows": int(len(reference)),
        "patients": int(reference.patient_nbr.nunique()),
        "source_paths": {name: str(getattr(args, name).resolve()) for name in
                         ("reference_oof", "ccs_oof", "cdc_oof", "cms_oof", "meps_oof",
                          "hospital", "ccs_file", "cdc", "cms_prior", "meps_events", "meps_event_ccs")},
        "baseline": BASE, "base_features": base_columns, "external_features": EXTERNAL,
        "combinations": COMBINATIONS, "teacher_audit": {"cdc": audit["cdc"], "meps": meps_audit},
        "cms_mapped_rows": audit["cms_mapped_rows"],
        "catboost_parameters": "saved raw+CCS outer-train selections from ccs_trials; same for every combination",
        "fusion": "0.5 * saved CCS HGB OOF + 0.5 * external CatBoost OOF",
        "threshold": f"top {args.alert_fraction:.0%} of each held-out fold",
        "bootstrap": f"{args.bootstrap} paired patient draws within each outer fold",
        "feature_policy": "CDC/MEPS teachers use only external labels; UCI CatBoost uses outer-train labels only",
    }
    (args.outdir / "run.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    print(f"Saved final external combinations to {args.outdir}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hospital", type=Path, default=ROOT / "data/raw/uci/diabetic_data.csv")
    parser.add_argument("--ccs-file", type=Path, default=ROOT / "data/raw/ahrq/Single_Level_CCS_2015.zip")
    parser.add_argument("--cdc", type=Path, default=ROOT / "data/raw/cdc/diabetes_012_health_indicators_BRFSS2015.csv")
    parser.add_argument("--cms-prior", type=Path, default=ROOT / "data/processed/cms/cms_readmission_ccs_prior.csv")
    parser.add_argument("--meps-events", type=Path, default=ROOT / "data/processed/meps_events_all_disease_2008_2012/meps_all_disease_event_30d_model.csv")
    parser.add_argument("--meps-event-ccs", type=Path, default=ROOT / "data/processed/meps_events_all_disease_2008_2012/meps_inpatient_event_ccs.csv")
    parser.add_argument("--reference-oof", type=Path, default=ROOT / "results/meps_event_ccs_group_hgb_seed777/oof_all.csv")
    parser.add_argument("--ccs-oof", type=Path, default=ROOT / "results/ccs_catboost_5fold_seed777/oof_all.csv.gz")
    parser.add_argument("--cdc-oof", type=Path, default=ROOT / "results/ccs_cdc_catboost_teacher_5fold_seed777/oof_all.csv.gz")
    parser.add_argument("--cms-oof", type=Path, default=ROOT / "results/ccs_external_catboost_5fold_seed777/oof_all.csv.gz")
    parser.add_argument("--meps-oof", type=Path, default=ROOT / "results/meps_all_disease_30d_transfer_seed777/oof_all.csv.gz")
    parser.add_argument("--ccs-trials", type=Path, default=ROOT / "results/ccs_catboost_5fold_seed777/catboost_inner_trials.csv")
    parser.add_argument("--outdir", type=Path, default=ROOT / "results/final_external_combinations_catboost_seed777")
    parser.add_argument("--teacher-iterations", type=int, default=400)
    parser.add_argument("--top-groups", type=int, default=64)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--alert-fraction", type=float, default=.10)
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=777)
    parser.add_argument("--audit-only", action="store_true")
    args = parser.parse_args()
    run(args)


if __name__ == "__main__":
    main()
