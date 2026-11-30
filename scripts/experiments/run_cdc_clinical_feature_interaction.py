#!/usr/bin/env python3
"""CDC CatBoost attribution, interaction, targeted ablation, and ranking audit.

Uses the fixed seed-777 patient-disjoint folds and verifies saved full-model
predictions before any fitting. Missing UCI ablations retrain both branches.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, Pool
from sklearn.metrics import average_precision_score

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from diabetes_project.paper_comparison import top_fraction_metrics
from run_ccs_catboost_5fold import prepare_features
from run_ccs_ensemble_imbalance_5fold import aligned_baseline, selected_catboost_trials
from run_ccs_external_catboost_5fold import cdc_catboost_proxy
from run_cdc_xgb import BRIDGE_COLS
from run_cms_meps_cdc_catboost import aligned_saved
from run_dual_external_meps_nhanes import hospital_frame, load_reference
from run_final_feature_importance_ablation import KEYS, catboost_fit, hgb_ablation
from run_three_version_feature_analysis import CLINICAL, CDC

ABLATIONS = {"Full": [], "No_number_inpatient": ["number_inpatient"],
             "No_discharge_disposition_id": ["discharge_disposition_id"],
             "No_both": ["number_inpatient", "discharge_disposition_id"]}
KEY_FEATURES = ["number_inpatient", "discharge_disposition_id", "diag_1", "diag_3",
                "payer_code", "ccs_diag_1"]


def audit_saved(args):
    if args.seed != 777 or args.shap_sample != 1000 or args.bootstrap < 1:
        raise ValueError("Requires seed 777, 1000 SHAP samples per fold, positive bootstrap count")
    ref = load_reference(args.reference_oof)
    clinical = aligned_baseline(ref, args.clinical_oof)
    cdc = aligned_saved(ref, args.cdc_oof, ["ccs_hgb_ccs_catboost_50", CDC])
    config = json.loads((args.cdc_oof.parent / "run.json").read_text())
    if config.get("cdc_teacher") != "catboost" or config.get("seed") != 777:
        raise ValueError("CDC OOF is not the seed-777 CatBoost teacher")
    cols = config.get("features", {}).get("cdc", [])
    if len(cols) != 50 or cols[-1] != "cdc_poor_health":
        raise ValueError("CDC CatBoost feature set is not 49 raw+CCS plus CDC score")
    if not np.allclose(clinical[CLINICAL], cdc.ccs_hgb_ccs_catboost_50, rtol=0, atol=1e-12):
        raise ValueError("Clinical baseline differs in CDC OOF")
    if not np.allclose((clinical.ccs_only_hgb + clinical.catboost_raw_plus_ccs)/2,
                       clinical[CLINICAL], rtol=0, atol=1e-12):
        raise ValueError("Clinical ensemble does not equal 50:50 branch mean")
    old = args.previous
    coof = pd.read_csv(old / "clinical_ablation_oof_all.csv.gz")
    doof = pd.read_csv(old / "cdc_ablation_oof_all.csv.gz")
    if not coof[KEYS].equals(ref[KEYS]) or not doof[KEYS].equals(ref[KEYS]):
        raise ValueError("Previous ablation keys differ from reference")
    if not np.allclose(coof.A0_full, clinical[CLINICAL], rtol=0, atol=1e-12) or not np.allclose(
            doof.A0_full, cdc[CDC], rtol=0, atol=1e-12):
        raise ValueError("Previous full ablation OOF differs")
    aps = {}
    for name, scores in (("Clinical-only", clinical[CLINICAL]), ("CDC", cdc[CDC])):
        aps[name] = np.mean([average_precision_score(ref.loc[ref.Fold.eq(f), "y_true"],
                  scores.loc[ref.Fold.eq(f)]) for f in range(1, 6)])
    if abs(aps["Clinical-only"] - 0.24738777518962074) > 1e-10 or abs(
            aps["CDC"] - 0.247640) > 2e-6:
        raise ValueError(f"Unexpected saved AP values: {aps}")
    return ref, clinical, cdc, coof, doof, {
        "encounters": len(ref), "patients": int(ref.patient_nbr.nunique()),
        "same_fold_encounter_patient_label": True, "teacher": "CatBoost",
        "bridge_inputs": list(BRIDGE_COLS), "mean_fold_ap": aps}


def shap_and_interaction(args, ref, clinical, cdc, hospital, base, external, categorical, choices):
    chunks, interactions = [], []
    sample_ids = pd.read_csv(args.previous / "shap_sample_encounters.csv.gz")
    for fold in range(1, 6):
        test = ref.Fold.eq(fold).to_numpy()
        ids = ref.loc[test, "encounter_id"].to_numpy()
        selected = sample_ids.loc[sample_ids.Fold.eq(fold)]
        pos = pd.Index(ids).get_indexer(selected.encounter_id)
        if len(pos) != 1000 or (pos < 0).any():
            raise ValueError(f"Fold {fold} SHAP sample IDs are not aligned")
        pair = ref.loc[test, KEYS].iloc[pos].reset_index(drop=True).copy()
        pair["cdc_poor_health"] = external.loc[test, "cdc_poor_health"].iloc[pos].to_numpy()
        pair["number_inpatient"] = hospital.loc[test, "number_inpatient"].iloc[pos].to_numpy()
        pair["discharge_disposition_id"] = hospital.loc[test, "discharge_disposition_id"].iloc[pos].astype(str).to_numpy()
        for version, frame, saved in (
            ("clinical", base, clinical.catboost_raw_plus_ccs.to_numpy()[test]),
            ("cdc", external, (2*cdc[CDC].to_numpy() - clinical.ccs_only_hgb.to_numpy())[test])):
            model_path = args.outdir / f"{version}_fold_{fold}.cbm"
            if model_path.exists():
                model = CatBoostClassifier()
                model.load_model(str(model_path))
                risk = model.predict_proba(Pool(frame.loc[test].reset_index(drop=True),
                                                 cat_features=categorical))[:, 1]
            else:
                model, risk = catboost_fit(frame, categorical, frame.columns.tolist(), ref,
                                           fold, choices, args)
            err = float(np.max(np.abs(risk-saved)))
            if err > 1e-8:
                raise ValueError(f"{version} fold {fold} refit OOF mismatch: {err}")
            if not model_path.exists():
                model.save_model(str(model_path))
            x = frame.loc[test].iloc[pos].reset_index(drop=True)
            pool = Pool(x, cat_features=categorical)
            values = np.asarray(model.get_feature_importance(pool, type="ShapValues"))
            raw = np.asarray(model.predict(pool, prediction_type="RawFormulaVal"))
            if values.shape != (len(x), len(x.columns)+1) or not np.allclose(
                    values.sum(axis=1), raw, rtol=1e-6, atol=1e-6):
                raise ValueError("SHAP does not sum to RawFormulaVal")
            for j, feature in enumerate(x.columns):
                pair[f"{version}|{feature}"] = values[:, j]
            if version == "cdc":
                pair["shap_cdc_poor_health"] = values[:, x.columns.get_loc("cdc_poor_health")]
                for item in model.get_feature_importance(data=pool, type="Interaction"):
                    i, j, strength = item
                    interactions.append({"Fold": fold, "Feature_1": x.columns[int(i)],
                                         "Feature_2": x.columns[int(j)],
                                         "Interaction_Strength": float(strength),
                                         "Method": "CatBoost native Interaction strength"})
            print(f"[SHAP] fold={fold} {version} refit max difference={err:.2g}", flush=True)
        chunks.append(pair)
    paired = pd.concat(chunks, ignore_index=True)
    paired.to_csv(args.outdir / "paired_shap_values.csv.gz", index=False)
    raw_inter = pd.DataFrame(interactions)
    raw_inter.to_csv(args.outdir / "cdc_interaction_by_fold.csv", index=False)
    return paired, raw_inter


def summarize_shap(args, paired):
    features = [c.removeprefix("clinical|") for c in paired if c.startswith("clinical|")]
    fold_rows = []
    for fold, part in paired.groupby("Fold"):
        total_a = np.abs(part.filter(regex=r"^clinical\|").to_numpy()).sum(axis=1).mean()
        total_b = np.abs(part.filter(regex=r"^cdc\|").to_numpy()).sum(axis=1).mean()
        for feature in features+["__TOTAL__"]:
            if feature == "__TOTAL__":
                a, b = total_a, total_b
            else:
                a = np.abs(part[f"clinical|{feature}"]).mean()
                b = np.abs(part[f"cdc|{feature}"]).mean()
            fold_rows.append({"Fold": fold, "Feature": feature, "Clinical_MeanAbsSHAP": a,
                "CDC_MeanAbsSHAP": b, "Delta_MeanAbsSHAP": b-a,
                "Clinical_Share": a/total_a, "CDC_Share": b/total_b,
                "Delta_Share": b/total_b-a/total_a, "Clinical_Total": total_a,
                "CDC_Total": total_b, "Rows": len(part)})
    by_fold = pd.DataFrame(fold_rows)
    by_fold.to_csv(args.outdir / "shap_change_by_fold.csv", index=False)
    summary = by_fold.groupby("Feature", sort=False).agg(
        Clinical_MeanAbsSHAP=("Clinical_MeanAbsSHAP", "mean"),
        CDC_MeanAbsSHAP=("CDC_MeanAbsSHAP", "mean"),
        Delta_MeanAbsSHAP=("Delta_MeanAbsSHAP", "mean"),
        Clinical_Share=("Clinical_Share", "mean"), CDC_Share=("CDC_Share", "mean"),
        Delta_Share=("Delta_Share", "mean"),
        Folds_Positive=("Delta_MeanAbsSHAP", lambda x: int((x>0).sum()))).reset_index()
    summary["Relative_Change_pct"] = 100*summary.Delta_MeanAbsSHAP/summary.Clinical_MeanAbsSHAP
    summary.to_csv(args.outdir / "paired_shap_comparison.csv", index=False)
    # Resample patients within each fold; retain all their sampled encounters.
    rng = np.random.default_rng(args.seed+101)
    fold_data = []
    for fold, part in paired.groupby("Fold"):
        patient_code, patients = pd.factorize(part.patient_nbr)
        delta = np.column_stack([np.abs(part[f"cdc|{c}"].to_numpy()) -
            np.abs(part[f"clinical|{c}"].to_numpy()) for c in features])
        total_delta = np.abs(part.filter(regex=r"^cdc\|").to_numpy()).sum(axis=1) - np.abs(
            part.filter(regex=r"^clinical\|").to_numpy()).sum(axis=1)
        fold_data.append((patient_code, len(patients), np.column_stack([delta, total_delta])))
    draws = np.empty((args.bootstrap, len(features)+1))
    for rep in range(args.bootstrap):
        values = []
        for codes, n, delta in fold_data:
            counts = rng.multinomial(n, np.full(n, 1/n))
            values.append(np.average(delta, axis=0, weights=counts[codes]))
        draws[rep] = np.mean(values, axis=0)
    names = features+["__TOTAL__"]
    ci = pd.DataFrame({"Feature": names, "Delta_MeanAbsSHAP": [
        summary.set_index("Feature").loc[n, "Delta_MeanAbsSHAP"] for n in names],
        "CI95_Lower": np.quantile(draws,.025,axis=0),
        "CI95_Upper": np.quantile(draws,.975,axis=0),
        "FractionPositive": (draws>0).mean(axis=0),
        "BootstrapReplicates": args.bootstrap, "ResamplingUnit": "patient within fold"})
    ci.to_csv(args.outdir / "shap_change_bootstrap.csv", index=False)
    return summary, by_fold, ci


def summarize_interaction(args, raw):
    if raw.empty:
        raise ValueError("CatBoost returned no feature interactions")
    raw = raw.copy()
    raw["Pair"] = raw.apply(lambda r: " × ".join(sorted((r.Feature_1,r.Feature_2))),axis=1)
    raw.to_csv(args.outdir / "cdc_interaction_by_fold.csv", index=False)
    summary = raw.groupby("Pair").agg(Mean_Strength=("Interaction_Strength","mean"),
        SD_Strength=("Interaction_Strength","std"),
        Folds_Reported=("Fold","nunique")).reset_index().sort_values("Mean_Strength",ascending=False)
    summary["Rank"] = np.arange(1,len(summary)+1)
    for name in KEY_FEATURES+["ccs_diag_1"]:
        pair = " × ".join(sorted(("cdc_poor_health",name)))
        if pair not in set(summary.Pair):
            summary = pd.concat([summary,pd.DataFrame([{"Pair":pair,"Mean_Strength":np.nan,
                "SD_Strength":np.nan,"Folds_Reported":0,"Rank":np.nan}])],ignore_index=True)
    summary["Method"] = "CatBoost Interaction strength, not SHAP interaction values"
    summary.to_csv(args.outdir / "cdc_feature_interactions.csv", index=False)
    return summary


def targeted(args, ref, clinical, cdc, coof, doof, hospital, hgb_columns,
             base, external, categorical, choices):
    output = {"Clinical-only": ref[KEYS].copy(), "CDC": ref[KEYS].copy()}
    output["Clinical-only"]["Full"] = clinical[CLINICAL].to_numpy()
    output["CDC"]["Full"] = cdc[CDC].to_numpy()
    output["Clinical-only"]["No_number_inpatient"] = coof.A1_no_number_inpatient.to_numpy()
    output["CDC"]["No_number_inpatient"] = doof.A1_no_number_inpatient.to_numpy()
    selection_rows = []
    for fold in range(1,6):
        test = ref.Fold.eq(fold).to_numpy()
        for ablation in ("No_discharge_disposition_id","No_both"):
            cache = args.outdir / f"targeted_{ablation}_fold_{fold}.csv.gz"
            if cache.exists():
                saved = pd.read_csv(cache)
                if not saved[KEYS].equals(ref.loc[test,KEYS].reset_index(drop=True)):
                    raise ValueError(f"Cached {cache} is not aligned")
            else:
                remove = ABLATIONS[ablation]
                hgb_risk, selection = hgb_ablation(hospital,
                    [c for c in hgb_columns if c not in remove],ref,fold,args)
                selection_rows.append({"Fold":fold,"Ablation":ablation,**selection})
                saved = ref.loc[test,KEYS].reset_index(drop=True).copy()
                for version,frame in (("Clinical-only",base),("CDC",external)):
                    cols = [c for c in frame if c not in remove]
                    _, cat_risk = catboost_fit(frame,categorical,cols,ref,fold,choices,args)
                    saved[version] = (hgb_risk+cat_risk)/2
                saved.to_csv(cache,index=False)
                print(f"[Ablation] fold={fold} {ablation}",flush=True)
            for version in output:
                output[version].loc[test,ablation] = saved[version].to_numpy()
    if selection_rows:
        pd.DataFrame(selection_rows).to_csv(args.outdir/"new_hgb_selections.csv",index=False)
    fold_rows = []
    for version,table in output.items():
        if table[list(ABLATIONS)].isna().any().any():
            raise ValueError(f"Missing predictions for {version}")
        table.to_csv(args.outdir/f"targeted_{version.lower().replace('-','_')}_oof.csv.gz",index=False)
        for ablation in ABLATIONS:
            for fold in range(1,6):
                mask = ref.Fold.eq(fold).to_numpy()
                fold_rows.append({"Version":version,"Ablation":ablation,"Fold":fold,
                    **top_fraction_metrics(ref.y_true.to_numpy()[mask],
                                           table[ablation].to_numpy()[mask])})
    folds = pd.DataFrame(fold_rows)
    folds.to_csv(args.outdir/"targeted_ablation_by_fold.csv",index=False)
    summary = folds.groupby(["Version","Ablation"],sort=False).agg(
        PR_AUC_mean=("PR_AUC","mean"),PR_AUC_std=("PR_AUC","std"),
        AUROC_mean=("AUROC","mean"),AUROC_std=("AUROC","std"),
        Precision_mean=("Precision","mean"),Precision_std=("Precision","std"),
        Recall_mean=("Recall","mean"),Recall_std=("Recall","std"),
        F1_mean=("F1_score","mean"),F1_std=("F1_score","std"),
        Brier_mean=("Brier_Score","mean"),Brier_std=("Brier_Score","std")).reset_index()
    full = summary.loc[summary.Ablation.eq("Full")].set_index("Version").PR_AUC_mean
    summary["AP_Drop"] = [full[v]-ap for v,ap in zip(summary.Version,summary.PR_AUC_mean)]
    summary.to_csv(args.outdir/"targeted_ablation_summary.csv",index=False)
    return output,summary


def ranking(args,ref,clinical,cdc,hospital,cdc_score):
    table = ref[KEYS].copy()
    table["clinical_probability"] = clinical[CLINICAL].to_numpy()
    table["cdc_probability"] = cdc[CDC].to_numpy()
    table["probability_change"] = table.cdc_probability-table.clinical_probability
    table["number_inpatient"] = hospital.number_inpatient.to_numpy()
    table["discharge_disposition_id"] = hospital.discharge_disposition_id.astype(str).to_numpy()
    table["cdc_poor_health"] = cdc_score
    overlap = []
    for fold in range(1,6):
        mask = table.Fold.eq(fold).to_numpy()
        part = table.loc[mask]
        k = max(1,int(np.floor(len(part)*.1)))
        for version in ("clinical","cdc"):
            order = np.argsort(-part[f"{version}_probability"].to_numpy(),kind="mergesort")
            ranks = np.empty(len(part),dtype=int)
            ranks[order] = np.arange(1,len(part)+1)
            table.loc[mask,f"{version}_rank"] = ranks
            table.loc[mask,f"{version}_top10"] = ranks<=k
        a = table.loc[mask,"clinical_top10"].to_numpy(dtype=bool)
        b = table.loc[mask,"cdc_top10"].to_numpy(dtype=bool)
        y = part.y_true.to_numpy(dtype=int)
        entered,exited = ~a&b,a&~b
        overlap.append({"Fold":fold,"Encounters":len(part),"Top10_Size":k,
            "Overlap":int((a&b).sum()),"Overlap_Fraction":float((a&b).sum()/k),
            "Entered":int(entered.sum()),"Exited":int(exited.sum()),
            "Entered_TP":int(y[entered].sum()),"Entered_FP":int(entered.sum()-y[entered].sum()),
            "Exited_TP":int(y[exited].sum()),"Exited_FP":int(exited.sum()-y[exited].sum()),
            "Entered_Positive_Rate":float(y[entered].mean()) if entered.any() else np.nan,
            "Exited_Positive_Rate":float(y[exited].mean()) if exited.any() else np.nan,
            "Net_TP_Change":int(y[entered].sum()-y[exited].sum())})
    table["clinical_top10"] = table["clinical_top10"].astype(bool)
    table["cdc_top10"] = table["cdc_top10"].astype(bool)
    table["rank_change"] = table.clinical_rank-table.cdc_rank
    table["ranking_group"] = np.select(
        [table.clinical_top10&table.cdc_top10,
         ~table.clinical_top10&table.cdc_top10,
         table.clinical_top10&~table.cdc_top10],
        ["both_top10","entered_top10","exited_top10"],default="neither")
    table.to_csv(args.outdir/"risk_ranking_changes.csv",index=False)
    overlap = pd.DataFrame(overlap)
    overlap.loc[len(overlap)] = {"Fold":"Mean",**{c:overlap[c].mean() for c in overlap if c!="Fold"}}
    overlap.to_csv(args.outdir/"top10_overlap_summary.csv",index=False)
    table["inpatient_group"] = pd.cut(pd.to_numeric(table.number_inpatient),
        [-np.inf,0,1,np.inf],labels=["0","1","2+"])
    table["cdc_score_quartile"] = pd.qcut(table.cdc_poor_health.rank(method="first"),4,
        labels=["Q1","Q2","Q3","Q4"])
    groups = []
    for column in ("ranking_group","inpatient_group","discharge_disposition_id","cdc_score_quartile"):
        for name,part in table.groupby(column,observed=True):
            groups.append({"Grouping":column,"Group":str(name),"Encounters":len(part),
                "Positive_Rate":part.y_true.mean(),"Mean_CDC_Score":part.cdc_poor_health.mean(),
                "Mean_Number_Inpatient":pd.to_numeric(part.number_inpatient).mean(),
                "Mean_Absolute_Rank_Change":part.rank_change.abs().mean(),
                "Entered_Top10":int(part.ranking_group.eq("entered_top10").sum()),
                "Exited_Top10":int(part.ranking_group.eq("exited_top10").sum())})
    pd.DataFrame(groups).to_csv(args.outdir/"patient_risk_change_groups.csv",index=False)
    return table,overlap


def bootstrap_outcomes(args,ref,predictions):
    """Resample patient clusters inside each fold, sharing draws across all models."""
    y = ref.y_true.to_numpy(dtype=int)
    folds = ref.Fold.to_numpy(dtype=int)
    people = ref.patient_nbr.to_numpy()
    scores = {version:{name:table[name].to_numpy(dtype=float) for name in ABLATIONS}
              for version,table in predictions.items()}
    grouped = []
    for fold in range(1,6):
        indices = np.flatnonzero(folds==fold)
        code,ids = pd.factorize(people[indices])
        order = np.argsort(code,kind="stable")
        starts = np.flatnonzero(np.r_[True,code[order][1:]!=code[order][:-1]])
        grouped.append(np.split(indices[order],starts[1:]))
    observed = {}
    for version in scores:
        for name in ABLATIONS:
            if name=="Full": continue
            observed[f"{version}|{name}|AP_Drop"] = float(np.mean([
                average_precision_score(y[folds==f],scores[version]["Full"][folds==f])-
                average_precision_score(y[folds==f],scores[version][name][folds==f])
                for f in range(1,6)]))
    for name in ABLATIONS:
        if name!="Full":
            observed[f"{name}|Difference_in_AP_Drop"] = (observed[f"CDC|{name}|AP_Drop"]-
                observed[f"Clinical-only|{name}|AP_Drop"])
    observed["CDC_minus_Clinical_Top10_Precision"] = float(np.mean([
        top_fraction_metrics(y[folds==f],scores["CDC"]["Full"][folds==f])["Precision"]-
        top_fraction_metrics(y[folds==f],scores["Clinical-only"]["Full"][folds==f])["Precision"]
        for f in range(1,6)]))
    rng = np.random.default_rng(args.seed+202)
    draws = []
    for rep in range(args.bootstrap):
        drops = {key:[] for key in observed if key.endswith("|AP_Drop")}
        top = []
        for groups in grouped:
            sampled = np.concatenate([groups[i] for i in rng.integers(0,len(groups),len(groups))])
            labels = y[sampled]
            aps = {version:{name:average_precision_score(labels,score[sampled])
                for name,score in models.items()} for version,models in scores.items()}
            for version in scores:
                for name in ABLATIONS:
                    if name!="Full":
                        drops[f"{version}|{name}|AP_Drop"].append(aps[version]["Full"]-aps[version][name])
            k = max(1,int(np.floor(len(sampled)*.1)))
            c = scores["Clinical-only"]["Full"][sampled]
            d = scores["CDC"]["Full"][sampled]
            top.append((labels[np.argsort(-d,kind="mergesort")[:k]].sum()-
                        labels[np.argsort(-c,kind="mergesort")[:k]].sum())/k)
        row = {key:float(np.mean(values)) for key,values in drops.items()}
        for name in ABLATIONS:
            if name!="Full":
                row[f"{name}|Difference_in_AP_Drop"] = (row[f"CDC|{name}|AP_Drop"]-
                    row[f"Clinical-only|{name}|AP_Drop"])
        row["CDC_minus_Clinical_Top10_Precision"] = float(np.mean(top))
        draws.append(row)
        if (rep+1)%250==0:
            print(f"[Bootstrap] {rep+1}/{args.bootstrap}",flush=True)
    draws = pd.DataFrame(draws)
    draws.to_csv(args.outdir/"bootstrap_draws.csv.gz",index=False)
    rows = []
    for key in observed:
        values = draws[key].to_numpy()
        rows.append({"Comparison":key,"Observed":observed[key],
            "CI95_Lower":float(np.quantile(values,.025)),
            "CI95_Upper":float(np.quantile(values,.975)),
            "FractionPositive":float((values>0).mean()),
            "BootstrapReplicates":args.bootstrap,"ResamplingUnit":"patient within fold"})
    ci = pd.DataFrame(rows)
    ci.loc[ci.Comparison.str.endswith("|AP_Drop")].to_csv(
        args.outdir/"targeted_ablation_bootstrap.csv",index=False)
    ci.loc[ci.Comparison.str.contains("Difference_in_AP_Drop")].to_csv(
        args.outdir/"difference_in_ap_drop.csv",index=False)
    ci.loc[ci.Comparison.eq("CDC_minus_Clinical_Top10_Precision")].to_csv(
        args.outdir/"top10_paired_bootstrap.csv",index=False)
    return ci


def figures(args,paired,shap_summary,targeted_summary,risk):
    part = shap_summary.loc[shap_summary.Feature.isin(KEY_FEATURES)]
    fig,ax = plt.subplots(figsize=(12,6.75))
    ax.barh(part.Feature,part.Delta_MeanAbsSHAP,
            color=np.where(part.Delta_MeanAbsSHAP>=0,"#176B80","#B95650"))
    ax.axvline(0,color="black",linewidth=.8)
    ax.set(xlabel="CDC - Clinical mean absolute SHAP (raw log-odds)",
           title="Paired clinical attribution change")
    fig.tight_layout();fig.savefig(args.outdir/"shap_attribution_change.png",dpi=160);plt.close(fig)
    for feature,filename in (("number_inpatient","cdc_inpatient_interaction.png"),
                             ("discharge_disposition_id","cdc_discharge_interaction.png")):
        fig,ax = plt.subplots(figsize=(12,6.75))
        x = pd.to_numeric(paired[feature],errors="coerce")
        if x.isna().any():
            x = pd.Series(pd.Categorical(paired[feature]).codes)
            xlabel = feature+" (category code)"
        else: xlabel = feature
        scatter = ax.scatter(x,paired.shap_cdc_poor_health,c=paired.cdc_poor_health,
                             cmap="viridis",s=9,alpha=.35)
        fig.colorbar(scatter,ax=ax,label="CDC poor-health score")
        ax.set(xlabel=xlabel,ylabel="CDC feature SHAP (raw log-odds)",
               title="CDC SHAP dependence by "+feature)
        fig.tight_layout();fig.savefig(args.outdir/filename,dpi=160);plt.close(fig)
    fig,ax = plt.subplots(figsize=(12,6.75))
    names = list(ABLATIONS)[1:]
    loc = np.arange(len(names));width=.35
    for offset,version in ((-.5,"Clinical-only"),(.5,"CDC")):
        values = targeted_summary.loc[targeted_summary.Version.eq(version)].set_index(
            "Ablation").loc[names,"AP_Drop"]
        ax.bar(loc+offset*width,values,width,label=version)
    ax.set_xticks(loc,names,rotation=15,ha="right")
    ax.set(ylabel="AP drop vs full model",title="Retraining-based clinical feature ablation")
    ax.legend();fig.tight_layout()
    fig.savefig(args.outdir/"targeted_ablation_comparison.png",dpi=160);plt.close(fig)
    fig,ax = plt.subplots(figsize=(12,6.75))
    for group,color in (("entered_top10","#176B80"),("exited_top10","#B95650")):
        values = risk.loc[risk.ranking_group.eq(group),"probability_change"]
        ax.hist(values,bins=35,alpha=.65,color=color,label=group)
    ax.set(xlabel="CDC - Clinical predicted probability",ylabel="Encounters",
           title="Changes around the top-10% risk boundary")
    ax.legend();fig.tight_layout()
    fig.savefig(args.outdir/"top10_ranking_comparison.png",dpi=160);plt.close(fig)


def markdown_table(frame):
    columns = frame.columns.tolist()
    lines = ["| "+" | ".join(columns)+" |","| "+" | ".join("---" for _ in columns)+" |"]
    for row in frame.itertuples(index=False,name=None):
        cells = [f"{value:.6f}" if isinstance(value,(float,np.floating)) and np.isfinite(value)
                 else "—" if pd.isna(value) else str(value) for value in row]
        lines.append("| "+" | ".join(cells)+" |")
    return "\n".join(lines)


def write_report(args,audit,shap,shap_ci,interaction,targeted,boot,overlap):
    selected = shap.loc[shap.Feature.isin(KEY_FEATURES)]
    selected_ci = shap_ci.loc[shap_ci.Feature.isin(KEY_FEATURES+["__TOTAL__"])]
    cdc_pairs = interaction.loc[interaction.Pair.str.contains("cdc_poor_health",regex=False)]
    saved_ci = pd.read_csv(args.previous/"three_version_paired_bootstrap.csv")
    saved_ci = saved_ci.loc[saved_ci.Treatment.eq("CDC") &
                            saved_ci.Control.eq("Clinical-only")].iloc[0]
    text = [
        "# CDC 與臨床特徵使用方式：探索性分析","",
        "同一 UCI 99,343 次就醫／69,990 位病人，seed 777 病人互斥五折。"
        "HGB 保持 Raw + CCS，CatBoost 分別使用 49 個臨床欄位或再加 CDC CatBoost Teacher score。"
        "兩分支固定 50:50 融合；Precision、Recall、F1 使用每折最高風險 10%。","",
        "## 既有 OOF 稽核","",
        "Clinical-only 五折平均 AP: "+f"{audit['mean_fold_ap']['Clinical-only']:.6f}；"
        "CDC 五折平均 AP: "+f"{audit['mean_fold_ap']['CDC']:.6f}。"
        "Encounter、patient、fold、label 完全對齊。CDC Teacher 為 CatBoost，"
        "其輸入欄位不包含 number_inpatient 或 discharge_disposition_id。","",
        "## A. 配對 TreeSHAP","",
        "每折從相同 1,000 筆外層測試就醫計算 CatBoost 原生 SHAP。"
        "單位為 raw log-odds，不能當作機率或因果效應。差值為 CDC 減 Clinical-only。"
        "normalized share 為該特徵平均絕對 SHAP 除以所有特徵平均絕對 SHAP 總和。","",
        markdown_table(selected),"",
        "病人分折配對 bootstrap 95% CI；全特徵與逐折資料見 CSV。","",
        markdown_table(selected_ci),"",
        "## B. 模型內交互作用","",
        "使用 CatBoost native Interaction strength，並非 SHAP interaction values。"
        "SHAP dependence 圖亦屬模型內描述，不能單獨證明風險排序改善。","",
        markdown_table(cdc_pairs),"",
        "## C. 重新訓練特徵消融","",
        "Full 與 No_number_inpatient 重用已驗證 OOF；另外兩組真正重訓 HGB 與 CatBoost。"
        "HGB 在外層訓練資料內做病人互斥內層選參；CatBoost 固定原外層訓練選得參數。","",
        markdown_table(targeted),"",
        "同一次 patient-within-fold bootstrap 保留四組模型的配對結構，直接計算 "
        "Difference-in-AP-Drop = CDC AP drop 減 Clinical-only AP drop。","",
        markdown_table(boot.loc[boot.Comparison.str.contains("AP_Drop")]),"",
        "## D. 風險排序","",
        "排名與 Top 10% 篩選以 encounter 為單位；bootstrap 以 patient 為單位。","",
        markdown_table(overlap),"",
        markdown_table(boot.loc[boot.Comparison.eq("CDC_minus_Clinical_Top10_Precision")]),"",
        "## 解讀限制","",
        "子群比較、特徵 SHAP 與交互作用均屬探索性。95% CI 未做多重比較校正。"
        "即使 Difference-in-AP-Drop CI 大於零，也只能說 CDC 版本移除該特徵的效能損失較大，"
        "不能證明 CDC 造成預測改善。CDC 對整體 AP 的已保存配對增益為 "+
        f"{saved_ci.Delta_PR_AUC:.6f}，95% CI [{saved_ci.PR_AUC_CI95_Lower:.6f}, "+
        f"{saved_ci.PR_AUC_CI95_Upper:.6f}]，包含零。","",
        "## 重現","",
        "cd /media/synology/G/314554044/diabetes_project",
        "python scripts/experiments/run_cdc_clinical_feature_interaction.py --threads 8 --bootstrap 2000",""]
    (args.outdir/"CDC_FEATURE_INTERACTION_REPORT.md").write_text("\n".join(text),encoding="utf-8")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--hospital",type=Path,default=ROOT/"data/raw/uci/diabetic_data.csv")
    p.add_argument("--ccs-file",type=Path,default=ROOT/"data/raw/ahrq/Single_Level_CCS_2015.zip")
    p.add_argument("--cdc-data",type=Path,default=ROOT/"data/raw/cdc/diabetes_012_health_indicators_BRFSS2015.csv")
    p.add_argument("--reference-oof",type=Path,default=ROOT/"results/meps_event_ccs_group_hgb_seed777/oof_all.csv")
    p.add_argument("--clinical-oof",type=Path,default=ROOT/"results/ccs_catboost_5fold_seed777/oof_all.csv.gz")
    p.add_argument("--cdc-oof",type=Path,default=ROOT/"results/ccs_cdc_catboost_teacher_5fold_seed777/oof_all.csv.gz")
    p.add_argument("--catboost-trials",type=Path,default=ROOT/"results/ccs_catboost_5fold_seed777/catboost_inner_trials.csv")
    p.add_argument("--previous",type=Path,default=ROOT/"results/final_feature_importance_ablation_seed777/three_version_comparison")
    p.add_argument("--outdir",type=Path,default=ROOT/"results/cdc_clinical_feature_interaction_seed777")
    p.add_argument("--seed",type=int,default=777)
    p.add_argument("--threads",type=int,default=8)
    p.add_argument("--min-frequency",type=int,default=100)
    p.add_argument("--shap-sample",type=int,default=1000)
    p.add_argument("--bootstrap",type=int,default=2000)
    p.add_argument("--audit-only",action="store_true",help="Verify existing OOF without fitting")
    args = p.parse_args()
    args.cdc = args.cdc_data
    ref,clinical,cdc,coof,doof,audit = audit_saved(args)
    if args.audit_only:
        print(json.dumps(audit,indent=2),flush=True)
        return
    args.outdir.mkdir(parents=True,exist_ok=True)
    (args.outdir/"existing_oof_verification.json").write_text(json.dumps(audit,indent=2)+"\n")
    hospital,hgb_columns = hospital_frame(args,ref)
    base,categorical = prepare_features(args,ref)["append"]
    if len(base.columns)!=49 or len(hgb_columns)!=49:
        raise ValueError("Expected 49 baseline columns in both UCI branches")
    if set(BRIDGE_COLS)&set(ABLATIONS["No_both"]):
        raise ValueError("CDC score depends on a targeted-ablation field")
    cdc_score,teacher_audit = cdc_catboost_proxy(args,hospital)
    external = base.copy()
    external["cdc_poor_health"] = cdc_score
    choices = selected_catboost_trials(args.catboost_trials)
    (args.outdir/"run.json").write_text(json.dumps({"seed":args.seed,"folds":5,
        "bootstrap":args.bootstrap,"shap_rows_per_fold":args.shap_sample,
        "cdc_teacher":teacher_audit,"hgb_selection":"patient-disjoint inner AP",
        "catboost_selection":"saved outer-train choices",
        "threshold":"top 10% per outer test fold","fusion":"50:50 probabilities",
        "inputs":{key:str(getattr(args,key).resolve()) for key in
                  ("hospital","ccs_file","cdc_data","reference_oof","clinical_oof",
                   "cdc_oof","catboost_trials","previous")}},indent=2)+"\n")
    paired_path = args.outdir/"paired_shap_values.csv.gz"
    if paired_path.exists() and (args.outdir/"cdc_interaction_by_fold.csv").exists():
        paired = pd.read_csv(paired_path)
        raw_interactions = pd.read_csv(args.outdir/"cdc_interaction_by_fold.csv")
    else:
        paired,raw_interactions = shap_and_interaction(args,ref,clinical,cdc,hospital,
            base,external,categorical,choices)
    shap,_,shap_ci = summarize_shap(args,paired)
    interaction = summarize_interaction(args,raw_interactions)
    predictions,targeted_summary = targeted(args,ref,clinical,cdc,coof,doof,hospital,
        hgb_columns,base,external,categorical,choices)
    risk,overlap = ranking(args,ref,clinical,cdc,hospital,cdc_score)
    bootstrap = bootstrap_outcomes(args,ref,predictions)
    figures(args,paired,shap,targeted_summary,risk)
    write_report(args,audit,shap,shap_ci,interaction,targeted_summary,bootstrap,overlap)
    print("\nKey paired SHAP\n",shap.loc[shap.Feature.isin(KEY_FEATURES)].to_string(index=False))
    print("\nSHAP CI\n",shap_ci.loc[shap_ci.Feature.isin(KEY_FEATURES+["__TOTAL__"])].to_string(index=False))
    print("\nCDC interaction pairs\n",interaction.loc[
        interaction.Pair.str.contains("cdc_poor_health",regex=False)].to_string(index=False))
    print("\nTargeted ablation\n",targeted_summary.to_string(index=False))
    print("\nBootstrap\n",bootstrap.to_string(index=False))
    print("\nTop10 overlap\n",overlap.to_string(index=False))
    key = shap.set_index("Feature")
    ci = shap_ci.set_index("Feature")
    for feature in ("number_inpatient","discharge_disposition_id"):
        row = key.loc[feature]; interval = ci.loc[feature]
        print(f"{feature}: mean abs SHAP change={row.Delta_MeanAbsSHAP:+.6f} "
              f"95% CI [{interval.CI95_Lower:+.6f}, {interval.CI95_Upper:+.6f}], "
              f"share change={row.Delta_Share:+.6f}, positive folds={int(row.Folds_Positive)}/5",
              flush=True)
    direct = pd.read_csv(args.previous/"three_version_paired_bootstrap.csv")
    direct = direct.loc[direct.Treatment.eq("CDC") &
                        direct.Control.eq("Clinical-only")].iloc[0]
    print(f"CDC - Clinical AP={direct.Delta_PR_AUC:+.6f}, "
          f"95% CI [{direct.PR_AUC_CI95_Lower:+.6f}, {direct.PR_AUC_CI95_Upper:+.6f}]. "
          "Model interactions and attribution changes alone do not establish prediction improvement.",
          flush=True)
    print(f"Saved to {args.outdir}",flush=True)


if __name__=="__main__":
    main()
