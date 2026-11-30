#!/usr/bin/env python3
"""Compare final MEPS ensemble with matched reproduced literature baselines.

All predictions are existing seed-777, patient-disjoint held-out OOF values.
No baseline training, tuning, or probability recalibration occurs here.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score, brier_score_loss

ROOT=Path(__file__).resolve().parents[2]
KEYS=["encounter_id","patient_nbr","y_true","Fold"]
MODELS=["Salim XGBoost","Rajpoot HGB","Raw+CCS CatBoost",
        "Clinical-only Ensemble","Final MEPS Ensemble","CDC Ensemble"]
PRIMARY=[("Final MEPS Ensemble",model) for model in MODELS[:4]]
SUPPORTING=[("Clinical-only Ensemble","Rajpoot HGB"),
            ("Raw+CCS CatBoost","Rajpoot HGB"),("CDC Ensemble","Rajpoot HGB")]
ALL_PAIRS=PRIMARY+SUPPORTING
EXPECTED={"Salim XGBoost":.2113226136192444,
          "Rajpoot HGB":.22870317444605384,
          "Raw+CCS CatBoost":.246917,
          "Clinical-only Ensemble":.24738777518962074,
          "Final MEPS Ensemble":.247526,
          "CDC Ensemble":.24763972238105963}
SOURCE_SCRIPTS={
    "Salim XGBoost":"scripts/experiments/run_salim_style_unweighted_5fold.py",
    "Rajpoot HGB":"../Bhuvan_Rajpoot_SSRN/5-fold-reproduce/run_five_fold.py",
    "Raw+CCS CatBoost":"scripts/experiments/run_ccs_catboost_5fold.py",
    "Clinical-only Ensemble":"scripts/experiments/run_ccs_catboost_5fold.py",
    "Final MEPS Ensemble":"scripts/experiments/run_meps_all_disease_30d_transfer.py",
    "CDC Ensemble":"scripts/experiments/run_ccs_external_catboost_5fold.py"}
SOURCE_COLUMNS={
    "Salim XGBoost":("salim_oof","probability"),
    "Rajpoot HGB":("rajpoot_oof","bhuvan_hgb"),
    "Raw+CCS CatBoost":("clinical_oof","catboost_raw_plus_ccs"),
    "Clinical-only Ensemble":("clinical_oof","ccs_hgb_catboost_raw_plus_ccs_50"),
    "Final MEPS Ensemble":("meps_oof","all_disease_meps_teacher_hgb50"),
    "CDC Ensemble":("cdc_oof","ccs_hgb_ccs_catboost_cdc_cbteacher_50")}
COLORS=["#8796A3","#687B8F","#315D79","#26799A","#1D936F","#D48630"]


def sha256(path):
    digest=hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda:file.read(1024*1024),b""):
            digest.update(block)
    return digest.hexdigest()


def read_sources(args):
    if args.seed!=777 or args.bootstrap<1:
        raise ValueError("Expected seed 777 and positive bootstrap count")
    sources={}
    for tag in ("salim_oof","rajpoot_oof","clinical_oof","meps_oof","cdc_oof"):
        path=getattr(args,tag)
        if not path.is_file(): raise FileNotFoundError(path)
        sources[tag]=pd.read_csv(path)
    salim=sources["salim_oof"]
    salim=salim.loc[salim.Model.eq("salim_style_xgb_unweighted")].copy()
    if len(salim)!=99343:
        raise ValueError("Salim unweighted XGBoost model has missing/duplicate OOF rows")
    sources["salim_oof"]=salim
    config=json.loads((args.salim_oof.parent/"run.json").read_text())
    if config.get("seed")!=777 or config.get("xgb_selection")!="three-fold patient-disjoint inner AUROC" or (
            config.get("class_weight")!="none for LR and RF; XGBoost scale_pos_weight=1"):
        raise ValueError("Salim OOF is not the specified 5 outer / 3 inner unweighted XGBoost")
    cdc_config=json.loads((args.cdc_oof.parent/"run.json").read_text())
    if cdc_config.get("cdc_teacher")!="catboost" or cdc_config.get("seed")!=777:
        raise ValueError("CDC OOF is not the final CatBoost Teacher version")
    base=sources["meps_oof"][KEYS].copy()
    if len(base)!=99343 or base.encounter_id.isna().any() or base.encounter_id.duplicated().any():
        raise ValueError("Final MEPS OOF lacks 99,343 unique encounters")
    if base.patient_nbr.nunique()!=69990 or set(base.Fold)!={1,2,3,4,5} or not (
            base.y_true.isin([0,1]).all()) or base.groupby("patient_nbr").Fold.nunique().max()!=1:
        raise ValueError("Final MEPS cohort, labels, or patient-disjoint folds differ")
    base=base.sort_values("encounter_id").reset_index(drop=True)
    output=base.copy()
    audit=[]
    for model in MODELS:
        tag,column=SOURCE_COLUMNS[model]
        frame=sources[tag]
        path=getattr(args,tag)
        if column not in frame or set(KEYS)-set(frame):
            raise ValueError(f"{model} source lacks required OOF columns")
        duplicate=int(frame.encounter_id.duplicated().sum())
        missing_ids=int(len(set(base.encounter_id)-set(frame.encounter_id)))
        extra_ids=int(len(set(frame.encounter_id)-set(base.encounter_id)))
        sorted_frame=frame[KEYS+[column]].sort_values("encounter_id").reset_index(drop=True)
        aligned=(len(sorted_frame)==len(base) and sorted_frame[KEYS].equals(base[KEYS]))
        audit.append({"Model":model,"Source_Script":SOURCE_SCRIPTS[model],
            "OOF_Path":str(path.resolve()),"Prediction_Column":column,
            "Rows":len(frame),"Unique_Encounters":int(frame.encounter_id.nunique()),
            "Unique_Patients":int(frame.patient_nbr.nunique()),
            "Duplicate_Encounters":duplicate,"Missing_Encounters":missing_ids,
            "Extra_Encounters":extra_ids,"Encounter_Patient_Label_Fold_Exact_Match":aligned,
            "Source_SHA256":sha256(path),
            "Protocol":("paper-derived approximation; 5 outer/3 inner patient-disjoint AUROC tuning; "
                        "scale_pos_weight=1" if model=="Salim XGBoost" else
                        "fixed literature-based HGB settings" if model=="Rajpoot HGB" else
                        "project model; see source script and run metadata")})
        if not aligned:
            pd.DataFrame(audit).to_csv(args.outdir/"final_sota_oof_alignment_audit.csv",index=False)
            raise ValueError(f"{model} OOF does not exactly match final cohort and folds")
        p=sorted_frame[column].to_numpy(dtype=float)
        if not np.isfinite(p).all() or np.any((p<0)|(p>1)):
            raise ValueError(f"{model} contains invalid OOF probabilities")
        output[model]=p
    # The two ensemble components and source repetitions must be the same OOF values.
    clinical=sources["clinical_oof"].sort_values("encounter_id").reset_index(drop=True)
    meps=sources["meps_oof"].sort_values("encounter_id").reset_index(drop=True)
    if not np.allclose(output["Clinical-only Ensemble"],
                       (clinical.ccs_only_hgb+clinical.catboost_raw_plus_ccs)/2,atol=1e-12,rtol=0):
        raise ValueError("Clinical-only 50:50 ensemble formula does not reproduce")
    if not np.allclose(output["Clinical-only Ensemble"],
                       meps.ccs_hgb_catboost_raw_plus_ccs_50,atol=1e-12,rtol=0):
        raise ValueError("Clinical baseline differs in MEPS OOF")
    if not np.allclose(output["Final MEPS Ensemble"],
                       (meps.ccs_only_hgb+meps.all_disease_meps_teacher_catboost)/2,
                       atol=1e-12,rtol=0):
        raise ValueError("Final MEPS 50:50 ensemble formula does not reproduce")
    audit_frame=pd.DataFrame(audit)
    audit_frame.to_csv(args.outdir/"final_sota_oof_alignment_audit.csv",index=False)
    return output,audit_frame,config


def six_metrics(y,p):
    y=np.asarray(y,dtype=int);p=np.asarray(p,dtype=float)
    k=max(1,int(np.floor(len(y)*.1)))
    selected=np.argsort(-p,kind="mergesort")[:k]
    tp=int(y[selected].sum())
    precision=tp/k
    recall=tp/y.sum()
    f1=2*precision*recall/(precision+recall) if precision+recall else 0.
    return {"PR_AUC":float(average_precision_score(y,p)),
        "AUROC":float(roc_auc_score(y,p)),"Precision":precision,"Recall":recall,
        "F1":f1,"Brier":float(brier_score_loss(y,p))}


def metrics_tables(data,args):
    fold_rows=[]
    for fold,part in data.groupby("Fold",sort=True):
        for model in MODELS:
            fold_rows.append({"Model":model,"Fold":fold,
                              **six_metrics(part.y_true,part[model])})
    folds=pd.DataFrame(fold_rows)
    means=folds.groupby("Model",sort=False).agg(Folds=("Fold","size"),
        **{name+"_mean":(name,"mean") for name in
           ("PR_AUC","AUROC","Precision","Recall","F1","Brier")},
        **{name+"_std":(name,"std") for name in
           ("PR_AUC","AUROC","Precision","Recall","F1","Brier")}).reset_index()
    means["Pooled_OOF_PR_AUC"]=[average_precision_score(data.y_true,data[m])
                                 for m in means.Model]
    for model,expected in EXPECTED.items():
        observed=float(means.set_index("Model").loc[model,"PR_AUC_mean"])
        if abs(observed-expected)>2e-6:
            raise ValueError(f"{model} expected AP {expected:.6f}, found {observed:.6f}")
    folds.to_csv(args.outdir/"final_sota_metrics_by_fold.csv",index=False)
    means.to_csv(args.outdir/"final_sota_metrics.csv",index=False)
    return folds,means


def sorted_score_group(y,p,patients):
    order=np.argsort(-p,kind="mergesort")
    ps=p[order];ys=y[order].astype(float)
    starts=np.r_[0,np.flatnonzero(ps[1:]!=ps[:-1])+1]
    return {"y":ys,"patient":patients[order],"starts":starts,
            "p":ps,"brier":(ys-ps)**2}


def weighted_rank_metrics(prepared,counts):
    w=counts[prepared["patient"]]
    n=float(w.sum())
    group_w=np.add.reduceat(w,prepared["starts"])
    group_pos=np.add.reduceat(w*prepared["y"],prepared["starts"])
    total_pos=float(group_pos.sum())
    if not 0<total_pos<n:
        raise ValueError("Bootstrap sample lacks an outcome class")
    cum=np.cumsum(group_w)
    cum_pos=np.cumsum(group_pos)
    precision_at_score=np.divide(cum_pos,cum,out=np.zeros_like(cum_pos),where=cum>0)
    ap=float(np.dot(group_pos,precision_at_score)/total_pos)
    neg=group_w-group_pos
    cum_neg=np.cumsum(neg)
    auroc=float(np.dot(group_pos,(n-total_pos-cum_neg)+.5*neg)/
                (total_pos*(n-total_pos)))
    k=max(1,int(np.floor(n*.1)))
    row_cum=np.cumsum(w)
    selected=np.minimum(np.maximum(k-(row_cum-w),0),w)
    tp=float(np.dot(selected,prepared["y"]))
    precision=tp/k;recall=tp/total_pos
    f1=2*precision*recall/(precision+recall) if precision+recall else 0.
    brier=float(np.dot(w,prepared["brier"])/n)
    return ap,auroc,f1,brier


def bootstrap(data,means,args):
    fold_data=[]
    y=data.y_true.to_numpy(dtype=int)
    for fold,part in data.groupby("Fold",sort=True):
        code,people=pd.factorize(part.patient_nbr)
        labels=part.y_true.to_numpy(dtype=int)
        prepared={name:sorted_score_group(labels,part[name].to_numpy(dtype=float),code)
                  for name in MODELS}
        fold_data.append({"Fold":fold,"N_Patients":len(people),"Prepared":prepared})
    metric_names=["PR_AUC","AUROC","F1","Brier"]
    observed=means.set_index("Model")
    rng=np.random.default_rng(args.seed+33001)
    draws=[]
    failures=[]
    attempts=0
    maximum=args.bootstrap+max(100,int(args.bootstrap*.05))
    while len(draws)<args.bootstrap and attempts<maximum:
        attempts+=1
        per_model={name:[] for name in MODELS}
        try:
            for part in fold_data:
                n=part["N_Patients"]
                counts=np.bincount(rng.integers(0,n,n),minlength=n)
                for name in MODELS:
                    per_model[name].append(weighted_rank_metrics(part["Prepared"][name],counts))
            averages={name:np.mean(per_model[name],axis=0) for name in MODELS}
            draw={(left,right,metric):float(averages[left][i]-averages[right][i])
                  for left,right in ALL_PAIRS for i,metric in enumerate(metric_names)}
            draws.append(draw)
        except (ValueError,FloatingPointError,ZeroDivisionError) as error:
            failures.append({"Attempt":attempts,"Reason":str(error)})
        if len(draws)%250==0 and draws:
            print(f"[Patient bootstrap] successful={len(draws)}/{args.bootstrap}; failed={len(failures)}",
                  flush=True)
    if len(draws)<args.bootstrap:
        raise RuntimeError(f"Only {len(draws)} successful bootstrap draws after {attempts} attempts")
    pd.DataFrame(failures,columns=["Attempt","Reason"]).to_csv(
        args.outdir/"bootstrap_failures.csv",index=False)
    boot=pd.DataFrame(draws)
    rows=[]
    for left,right in ALL_PAIRS:
        for metric in metric_names:
            values=boot[(left,right,metric)].to_numpy(dtype=float)
            point=float(observed.loc[left,metric+"_mean"]-observed.loc[right,metric+"_mean"])
            delta_ap=point if metric=="PR_AUC" else np.nan
            baseline_ap=float(observed.loc[right,"PR_AUC_mean"])
            rows.append({"Comparison":f"{left} - {right}","Treatment":left,"Control":right,
                "Comparison_Type":"primary" if (left,right) in PRIMARY else "supporting",
                "Metric":metric,"Observed_Difference":point,
                "Relative_AP_Improvement_pct":100*delta_ap/baseline_ap if metric=="PR_AUC" else np.nan,
                "CI95_Lower":float(np.quantile(values,.025)),
                "CI95_Upper":float(np.quantile(values,.975)),
                "CI98_75_Lower_Bonferroni":float(np.quantile(values,.00625))
                    if metric=="PR_AUC" and (left,right) in PRIMARY else np.nan,
                "CI98_75_Upper_Bonferroni":float(np.quantile(values,.99375))
                    if metric=="PR_AUC" and (left,right) in PRIMARY else np.nan,
                "Bootstrap_Positive_Fraction":float((values>0).mean()),
                "Successful_Replicates":len(draws),"Failed_Attempts":len(failures),
                "Bootstrap_Unit":"patient within fold",
                "Multiplicity_Sensitivity":"Bonferroni 98.75% CI across 4 prespecified AP contrasts"
                    if metric=="PR_AUC" and (left,right) in PRIMARY else ""})
    result=pd.DataFrame(rows)
    result.to_csv(args.outdir/"final_sota_paired_bootstrap.csv",index=False)
    return result,failures


def make_figures(means,folds,boot,args):
    fig,ax=plt.subplots(figsize=(12.8,7.2))
    x=np.arange(len(MODELS))
    values=means.set_index("Model").loc[MODELS]
    bars=ax.bar(x,values.PR_AUC_mean,color=COLORS,width=.72,
                yerr=values.PR_AUC_std,capsize=4,error_kw={"elinewidth":1.2})
    for bar,value in zip(bars,values.PR_AUC_mean):
        ax.text(bar.get_x()+bar.get_width()/2,value+.002,f"{value:.4f}",ha="center",fontsize=10)
    ax.set_xticks(x,["Salim XGB","Rajpoot HGB","Raw+CCS CatBoost","Clinical Ensemble",
                     "Final MEPS Ensemble","CDC Ensemble"],rotation=12,ha="right")
    ax.set(ylabel="Five-fold mean Average Precision",ylim=(0,.275),
           title="Matched five-fold readmission prediction: reproduced baselines and proposed models")
    ax.grid(axis="y",alpha=.2)
    fig.tight_layout();fig.savefig(args.outdir/"final_sota_comparison.png",dpi=180);plt.close(fig)
    subset=boot.loc[boot.Metric.eq("PR_AUC")].copy()
    fig,ax=plt.subplots(figsize=(12.8,7.2))
    labels=subset.Comparison.str.replace("Final MEPS Ensemble","Final MEPS",regex=False).str.replace(
        "Clinical-only Ensemble","Clinical",regex=False).str.replace(
        "Raw+CCS CatBoost","Raw+CCS CB",regex=False).str.replace(
        "Rajpoot HGB","Rajpoot",regex=False).str.replace(
        "Salim XGBoost","Salim",regex=False)
    for i,row in enumerate(subset.itertuples()):
        ax.plot([row.CI95_Lower,row.CI95_Upper],[i,i],color="#237F91",lw=3)
        ax.scatter([row.Observed_Difference],[i],color="#174A67",s=50,zorder=3)
        if row.Comparison_Type=="primary":
            ax.plot([row.CI98_75_Lower_Bonferroni,row.CI98_75_Upper_Bonferroni],
                    [i+.13,i+.13],color="#D48630",lw=2)
    ax.axvline(0,color="#555555",ls="--",lw=1.2)
    ax.set_yticks(range(len(subset)),labels)
    ax.invert_yaxis()
    ax.set(xlabel="Paired five-fold mean AP difference",
           title="Patient-cluster bootstrap: AP differences and 95% confidence intervals")
    ax.grid(axis="x",alpha=.2)
    fig.tight_layout();fig.savefig(args.outdir/"final_sota_ap_delta_ci.png",dpi=180);plt.close(fig)


def markdown_table(frame,columns):
    lines=["| "+" | ".join(columns)+" |","| "+" | ".join("---" for _ in columns)+" |"]
    for row in frame[columns].itertuples(index=False,name=None):
        formatted=[]
        for value in row:
            if isinstance(value,(float,np.floating)):
                formatted.append(f"{value:.6f}" if np.isfinite(value) else "—")
            else: formatted.append(str(value))
        lines.append("| "+" | ".join(formatted)+" |")
    return "\n".join(lines)


def findings(means,boot):
    primary=boot.loc[boot.Metric.eq("PR_AUC") & boot.Comparison_Type.eq("primary")]
    literature=primary.loc[primary.Control.isin(["Salim XGBoost","Rajpoot HGB"])]
    lit_supported=bool((literature.CI95_Lower>0).all())
    internal=primary.loc[primary.Control.eq("Clinical-only Ensemble")].iloc[0]
    internal_supported=bool(internal.CI95_Lower>0)
    bonf=bool((literature.CI98_75_Lower_Bonferroni>0).all())
    sentences=[
        "The final MEPS ensemble achieved a five-fold mean AP of "+
            f"{means.set_index('Model').loc['Final MEPS Ensemble','PR_AUC_mean']:.4f} on matched patient-disjoint folds.",
        ("Paired patient bootstrap supports higher AP than both reproduced literature baselines"
         if lit_supported else
         "Paired patient bootstrap does not support higher AP than both reproduced literature baselines")+
         ("; this persists under four-comparison Bonferroni sensitivity intervals." if bonf else
          "; multiplicity-adjusted sensitivity should be interpreted separately."),
        ("Its AP difference versus the clinical-only ensemble is supported by the paired interval."
         if internal_supported else
         "Its small AP difference versus the clinical-only ensemble is not supported by the paired interval.")
    ]
    return sentences,lit_supported,bonf


def write_report(data,audit,folds,means,boot,failures,args):
    ap=boot.loc[boot.Metric.eq("PR_AUC")].copy()
    main=ap.loc[ap.Comparison_Type.eq("primary")]
    sentences,lit_supported,bonf=findings(means,boot)
    columns=["Model","PR_AUC_mean","PR_AUC_std","AUROC_mean","Precision_mean",
             "Recall_mean","F1_mean","Brier_mean","Pooled_OOF_PR_AUC"]
    text=[
        "# 最終方法與文獻復現基線之配對比較","",
        "## 實驗設定與 OOF 對齊","",
        "UCI 糖尿病 99,343 次就醫／69,990 位病人，seed 777、五折病人互斥。"
        "所有模型在同一 encounter、patient、label 與 outer fold 上比較，"
        "OOF 機率均為外層測試折預測。AP = sklearn average_precision_score；"
        "Precision、Recall、F1 使用每折最高風險 10%；各指標為五折算術平均。"
        "Pooled OOF AP 另列，不混作五折平均。","",
        markdown_table(audit,["Model","Rows","Unique_Patients","Duplicate_Encounters",
            "Missing_Encounters","Extra_Encounters","Encounter_Patient_Label_Fold_Exact_Match"]),"",
        "## 六項五折平均指標","",
        markdown_table(means,columns),"",
        "## 事先指定的四項 AP 比較","",
        "差值方向為 Proposed Final MEPS 減各 baseline；相對改善百分比以 baseline AP 為分母。"
        "每折內以 patient 有放回抽樣，保留其所有 encounters；同一次抽樣套用所有模型。"
        "每次重算各折 AP，再取五折平均差。重複 patient 的 encounters 以抽樣權重計入 AP；"
        "加權實作與 sklearn average_precision_score 的 sample_weight 公式一致。"
        "95% CI 為 percentile 區間。四個事先指定主要 AP 比較另提供 Bonferroni "
        "98.75% 同時區間，作多重比較敏感度分析。","",
        markdown_table(main,["Comparison","Observed_Difference","Relative_AP_Improvement_pct",
            "CI95_Lower","CI95_Upper","CI98_75_Lower_Bonferroni",
            "CI98_75_Upper_Bonferroni","Successful_Replicates","Failed_Attempts"]),"",
        "其餘輔助 AP 比較及 AUROC、F1、Brier 配對區間存於 final_sota_paired_bootstrap.csv。"
        "Brier 越低越好，其負差表示 Proposed 的 Brier 較低。","",
        "## 各折差值與方向","",
    ]
    pivot=folds.pivot(index="Fold",columns="Model",values="PR_AUC")
    fold_delta=pd.DataFrame({"Fold":pivot.index})
    for left,right in PRIMARY:
        fold_delta[left+" - "+right]=(pivot[left]-pivot[right]).to_numpy()
    text.extend([markdown_table(fold_delta,fold_delta.columns.tolist()),"",
        "## 公平性與解讀","",
        "Salim XGBoost 對應 unweighted、5 outer / 3 inner patient-disjoint "
        "AUROC 選參版本（AP 約 0.211323）。其 run.json 明載論文未公開精確的 "
        "55 特徵映射及完整 grid，因此是 paper-derived approximation，"
        "不應稱為逐項完全相同的原論文重現。先前 weighted XGBoost（AP 約 0.210817）"
        "屬另一版本，未混入本比較。Rajpoot HGB 使用真正的 bhuvan_hgb "
        "固定文獻式設定（AP 約 0.228703），不是本專題 CCS HGB。"
        "不同模型的前處理、特徵與調參預算並不相同；文獻復現比較與"
        "我們自己的組件對照應分開理解。","",
        ("固定五折與本隊列下，Final MEPS 對兩個 reproduced literature baselines "
         "的 AP 改善具有 95% 配對 bootstrap 支持。" if lit_supported else
         "Final MEPS 對兩個文獻復現基線的 AP 改善未全部取得 95% 配對支持。"),
        ("四項主要比較的 Bonferroni 98.75% 區間仍支持上述兩個文獻比較。" if bonf else
         "多重比較敏感度分析未完全支持上述兩個文獻比較。"),
        "這不代表在其他醫院、年代或未見資料上保證優於所有 SOTA。"
        f"Bootstrap 成功 {args.bootstrap} 次、失敗抽樣 {len(failures)} 次。","",
        "## English PPT-ready key findings","",
        *["- "+s for s in sentences],"",
        "## 重現","",
        "cd /media/synology/G/314554044/diabetes_project",
        "OPENBLAS_NUM_THREADS=1 python scripts/experiments/analyze_final_sota_comparison.py "
        "--bootstrap 2000 --seed 777",""])
    (args.outdir/"FINAL_SOTA_COMPARISON_REPORT.md").write_text("\n".join(text),encoding="utf-8")
    return sentences,lit_supported,bonf


def run(args):
    args.outdir.mkdir(parents=True,exist_ok=True)
    data,audit,salim_config=read_sources(args)
    folds,means=metrics_tables(data,args)
    print("[OOF audit] All six models match 99,343 encounters, 69,990 patients and the same folds",
          flush=True)
    print("\n[Six-metric five-fold means]\n"+means[["Model","PR_AUC_mean","AUROC_mean",
          "Precision_mean","Recall_mean","F1_mean","Brier_mean"]].to_string(index=False),flush=True)
    if args.audit_only:
        print("[Audit only] No patient bootstrap or figures generated",flush=True)
        return
    boot,failures=bootstrap(data,means,args)
    make_figures(means,folds,boot,args)
    sentences,lit_supported,bonf=write_report(data,audit,folds,means,boot,failures,args)
    (args.outdir/"run.json").write_text(json.dumps({"seed":args.seed,"folds":5,
        "bootstrap_successes":args.bootstrap,"bootstrap_failed_attempts":len(failures),
        "salim_status":salim_config.get("status"),
        "source_paths":{name:str(getattr(args,name).resolve()) for name in
            ("salim_oof","rajpoot_oof","clinical_oof","meps_oof","cdc_oof")},
        "multiplicity":"Bonferroni 98.75% AP intervals for four primary comparisons",
        "top_fraction":.1},indent=2)+"\n")
    print("\n[Paired AP differences]\n"+boot.loc[boot.Metric.eq("PR_AUC"),
         ["Comparison","Observed_Difference","Relative_AP_Improvement_pct","CI95_Lower",
          "CI95_Upper","CI98_75_Lower_Bonferroni","CI98_75_Upper_Bonferroni"]].to_string(index=False),
          flush=True)
    positive=boot.loc[boot.Metric.eq("PR_AUC") & boot.CI95_Lower.gt(0),"Comparison"].tolist()
    print("\n95% AP intervals entirely above zero:",positive,flush=True)
    print("Bonferroni sensitivity retains both literature comparisons:",bonf,flush=True)
    print("Outperforms reproduced literature baselines on these fixed folds:",lit_supported,flush=True)
    print("\nEnglish PPT findings:\n"+"\n".join(sentences),flush=True)
    print(f"Saved to {args.outdir}",flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--salim-oof",type=Path,
        default=ROOT/"results/salim_style_unweighted_5fold_seed777/oof_all.csv.gz")
    parser.add_argument("--rajpoot-oof",type=Path,
        default=ROOT/"results/paper_fair_comparison_seed777/oof_all.csv.gz")
    parser.add_argument("--clinical-oof",type=Path,
        default=ROOT/"results/ccs_catboost_5fold_seed777/oof_all.csv.gz")
    parser.add_argument("--meps-oof",type=Path,
        default=ROOT/"results/meps_all_disease_30d_transfer_seed777/oof_all.csv.gz")
    parser.add_argument("--cdc-oof",type=Path,
        default=ROOT/"results/ccs_cdc_catboost_teacher_5fold_seed777/oof_all.csv.gz")
    parser.add_argument("--outdir",type=Path,
        default=ROOT/"results/final_sota_comparison_seed777")
    parser.add_argument("--bootstrap",type=int,default=2000)
    parser.add_argument("--seed",type=int,default=777)
    parser.add_argument("--audit-only",action="store_true")
    run(parser.parse_args())


if __name__=="__main__":
    main()
