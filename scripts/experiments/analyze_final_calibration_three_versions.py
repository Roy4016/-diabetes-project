#!/usr/bin/env python3
"""Calibrate three verified seed-777 held-out ensemble OOF predictions.

No model fitting or probability recalibration is performed. Logistic regression
below estimates calibration diagnostics only. Patient-cluster bootstrap keeps
the same draws across all three models and all paired contrasts.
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
from scipy.special import expit, logit
from sklearn.calibration import calibration_curve
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/"src"))
from diabetes_project.paper_comparison import top_fraction_metrics
from run_ccs_ensemble_imbalance_5fold import aligned_baseline
from run_cms_meps_cdc_catboost import aligned_saved
from run_dual_external_meps_nhanes import load_reference
from run_three_version_feature_analysis import CLINICAL, CDC, MEPS_MODEL

KEYS = ["encounter_id","patient_nbr","y_true","Fold"]
MODELS = ["Clinical-only","CDC","MEPS"]
COLORS = {"Clinical-only":"#174A67","CDC":"#D98527","MEPS":"#338D73"}
EXPECTED = {"Clinical-only":(.24738777518962074,.683406339368276,.09505459139256257),
            "CDC":(.24763972238105963,.683454,.095047),
            "MEPS":(.247526,.683539,.095043)}
EPS = 1e-12
PAIRS = [("CDC","Clinical-only"),("MEPS","Clinical-only"),("MEPS","CDC")]
METRICS = ["Brier","ECE_quantile","Log_Loss","Calibration_Intercept",
           "Calibration_Slope","Calibration_in_the_Large"]


def load_verified(args):
    if args.seed!=777 or args.bins!=10 or args.bootstrap<1:
        raise ValueError("This formal analysis requires seed 777, 10 bins and bootstrap > 0")
    ref = load_reference(args.reference_oof)
    if len(ref)!=99343 or ref.patient_nbr.nunique()!=69990 or set(ref.Fold)!={1,2,3,4,5}:
        raise ValueError("Unexpected UCI cohort or folds")
    if ref.encounter_id.duplicated().any() or ref[KEYS].isna().any().any() or (
            ref.groupby("patient_nbr").Fold.nunique().max()!=1):
        raise ValueError("Encounter/patient key or patient-disjoint fold audit failed")
    clinical = aligned_baseline(ref,args.clinical_oof)
    cdc = aligned_saved(ref,args.cdc_oof,["ccs_hgb_ccs_catboost_50",CDC])
    meps = aligned_saved(ref,args.meps_oof,[CLINICAL,MEPS_MODEL,"ccs_only_hgb"])
    cfg = json.loads((args.cdc_oof.parent/"run.json").read_text())
    if cfg.get("cdc_teacher")!="catboost" or cfg.get("seed")!=777:
        raise ValueError("The CDC OOF is not from the final CatBoost Teacher")
    if len(cfg.get("features",{}).get("cdc",[]))!=50 or cfg["features"]["cdc"][-1]!="cdc_poor_health":
        raise ValueError("The CDC model does not contain the expected 49+1 inputs")
    if not np.allclose(clinical[CLINICAL],cdc.ccs_hgb_ccs_catboost_50,atol=1e-12,rtol=0) or not np.allclose(
            clinical[CLINICAL],meps[CLINICAL],atol=1e-12,rtol=0):
        raise ValueError("Clinical-only probabilities disagree across OOF sources")
    if not np.allclose(clinical.ccs_only_hgb,meps.ccs_only_hgb,atol=1e-12,rtol=0):
        raise ValueError("HGB branch differs between final models")
    meps_cfg = json.loads((args.meps_result_dir/"run.json").read_text())
    feature_sets = json.loads((args.meps_result_dir/"feature_sets.json").read_text())
    meps_cols = feature_sets["A0_full"]["catboost"]
    if meps_cfg.get("seed")!=777 or len(meps_cols)!=51 or not {
        "meps_30d_teacher_risk","meps_ccs_log_support"}.issubset(meps_cols):
        raise ValueError("MEPS OOF is not the final 49+2 model")
    out = ref[KEYS].copy()
    out["Clinical-only"] = clinical[CLINICAL].to_numpy(dtype=float)
    out["CDC"] = cdc[CDC].to_numpy(dtype=float)
    out["MEPS"] = meps[MEPS_MODEL].to_numpy(dtype=float)
    if not np.allclose(out["Clinical-only"],(clinical.ccs_only_hgb+clinical.catboost_raw_plus_ccs)/2,
                       atol=1e-12,rtol=0):
        raise ValueError("Clinical model does not equal the 50:50 branch mean")
    for name in MODELS:
        p = out[name].to_numpy()
        if not np.isfinite(p).all() or np.any((p<0)|(p>1)):
            raise ValueError(f"{name} OOF contains invalid probabilities")
    audit = {"encounters":len(out),"patients":int(out.patient_nbr.nunique()),
             "positives":int(out.y_true.sum()),"positive_rate":float(out.y_true.mean()),
             "fold_rows":{str(k):int(v) for k,v in out.Fold.value_counts().sort_index().items()},
             "patient_disjoint":True,"identical_encounter_patient_label_fold":True,
             "cdc_teacher":"CatBoost","model_features":{"Clinical-only":"Raw+CCS HGB / Raw+CCS CatBoost",
                "CDC":"Raw+CCS HGB / Raw+CCS+cdc_poor_health CatBoost",
                "MEPS":"Raw+CCS HGB / Raw+CCS+2 MEPS All-Disease CatBoost"},
             "source_paths":{k:str(getattr(args,k).resolve()) for k in
                ("reference_oof","clinical_oof","cdc_oof","meps_oof","meps_result_dir")}}
    return out,audit


def bin_table(y,p,model,fold,policy,bins=10):
    if policy=="quantile":
        edges=np.percentile(p,np.linspace(0,100,bins+1))
        if len(np.unique(edges))!=bins+1:
            raise ValueError(f"{model} {fold} has duplicate quantile edges")
        index=np.searchsorted(edges[1:-1],p,side="left")
        sk_y,sk_p=calibration_curve(y,p,n_bins=bins,strategy="quantile")
    elif policy=="equal_width":
        edges=np.linspace(0,1,bins+1)
        index=np.minimum(np.searchsorted(edges[1:-1],p,side="right"),bins-1)
        sk_y=sk_p=None
    else: raise ValueError(policy)
    rows=[]
    for i in range(bins):
        hit=index==i
        if not hit.any(): continue
        rows.append({"Model":model,"Fold":fold,"Binning":policy,"Bin":i+1,
            "N":int(hit.sum()),"Positives":int(y[hit].sum()),
            "Mean_Predicted":float(p[hit].mean()),"Observed_Rate":float(y[hit].mean()),
            "Lower_Edge":float(edges[i]),"Upper_Edge":float(edges[i+1]),
            "Absolute_Error":float(abs(y[hit].mean()-p[hit].mean()))})
    table=pd.DataFrame(rows)
    if policy=="quantile" and (len(table)!=len(sk_y) or not np.allclose(
            table.Observed_Rate,sk_y,atol=1e-12) or not np.allclose(
            table.Mean_Predicted,sk_p,atol=1e-12)):
        raise ValueError(f"Quantile bin statistics disagree with sklearn: {model}, {fold}")
    return table


def ece(table):
    return float(np.average(table.Absolute_Error,weights=table.N))


def logistic_calibration(y,p,weights=None):
    """Two-parameter weighted Bernoulli Newton fit plus offset-only intercept."""
    x=logit(np.clip(p,EPS,1-EPS))
    y=np.asarray(y,dtype=float)
    w=np.ones(len(y)) if weights is None else np.asarray(weights,dtype=float)
    if w.sum()<=0 or np.dot(w,y)<=0 or np.dot(w,1-y)<=0:
        raise ValueError("Calibration fit lacks both outcome classes")
    beta=np.array([0.,1.])
    for iteration in range(40):
        z=beta[0]+beta[1]*x
        q=expit(z)
        v=np.maximum(q*(1-q),1e-15)*w
        gradient=np.array([np.dot(w,y-q),np.dot(w,(y-q)*x)])
        h00=v.sum();h01=np.dot(v,x);h11=np.dot(v,x*x)
        det=h00*h11-h01*h01
        if not np.isfinite(det) or det<=1e-12:
            raise ArithmeticError("Singular calibration Hessian")
        step=np.array([(h11*gradient[0]-h01*gradient[1])/det,
                       (h00*gradient[1]-h01*gradient[0])/det])
        step=np.clip(step,-5.,5.)
        beta+=step
        if np.max(np.abs(step))<1e-9: break
    else: raise ArithmeticError("Calibration slope/intercept failed to converge")
    offset=0.
    for iteration in range(40):
        q=expit(x+offset)
        grad=np.dot(w,y-q)
        h=np.dot(w,np.maximum(q*(1-q),1e-15))
        step=np.clip(grad/h,-5.,5.)
        offset+=step
        if abs(step)<1e-9: break
    else: raise ArithmeticError("Offset calibration-in-the-large failed to converge")
    return float(beta[0]),float(beta[1]),float(offset)


def numeric_metrics(y,p,qtable,wtable):
    intercept,slope,offset=logistic_calibration(y,p)
    standard=top_fraction_metrics(y,p)
    return {"PR_AUC":standard["PR_AUC"],"AUROC":standard["AUROC"],
        "Precision":standard["Precision"],"Recall":standard["Recall"],
        "F1":standard["F1_score"],"Brier":float(brier_score_loss(y,p)),
        "ECE_quantile":ece(qtable),"ECE_equal_width":ece(wtable),
        "Log_Loss":float(log_loss(y,p,labels=[0,1])),
        "Calibration_Intercept":intercept,"Calibration_Slope":slope,
        "Calibration_in_the_Large":offset,"Mean_Predicted":float(p.mean()),
        "Observed_Rate":float(y.mean()),"N":len(y)}


def evaluate(data,args):
    fold_rows,pooled_rows,fold_bins,pooled_bins,top_rows,overlap_rows=[],[],[],[],[],[]
    for fold,part in data.groupby("Fold",sort=True):
        y=part.y_true.to_numpy(dtype=int)
        top_ids={}
        for model in MODELS:
            p=part[model].to_numpy(dtype=float)
            q=bin_table(y,p,model,fold,"quantile",args.bins)
            w=bin_table(y,p,model,fold,"equal_width",args.bins)
            fold_bins.append(q)
            fold_rows.append({"Model":model,"Fold":fold,**numeric_metrics(y,p,q,w)})
            k=max(1,int(np.floor(len(p)*.1)))
            index=np.argsort(-p,kind="mergesort")[:k]
            top_ids[model]=set(part.encounter_id.iloc[index])
            top_rows.append({"Model":model,"Fold":fold,"N":k,
                "Positives":int(y[index].sum()),"Mean_Predicted":float(p[index].mean()),
                "Observed_Rate":float(y[index].mean()),
                "Gap_ObservedMinusPredicted":float(y[index].mean()-p[index].mean())})
        for left,right in PAIRS:
            intersection=len(top_ids[left]&top_ids[right])
            overlap_rows.append({"Fold":fold,"Model_1":left,"Model_2":right,
                "Top10_Each":len(top_ids[left]),"Intersection":intersection,
                "Fraction_Of_Top10":intersection/len(top_ids[left])})
    y=data.y_true.to_numpy(dtype=int)
    for model in MODELS:
        p=data[model].to_numpy(dtype=float)
        q=bin_table(y,p,model,"pooled","quantile",args.bins)
        w=bin_table(y,p,model,"pooled","equal_width",args.bins)
        pooled_bins.append(q)
        pooled_rows.append({"Model":model,"Fold":"pooled",**numeric_metrics(y,p,q,w)})
    fold_metrics=pd.DataFrame(fold_rows)
    summary=fold_metrics.groupby("Model",sort=False).agg(
        **{c:(c,"mean") for c in fold_metrics if c not in ("Model","Fold")}).reset_index()
    for c in ("Brier","ECE_quantile","ECE_equal_width","Log_Loss",
              "Calibration_Intercept","Calibration_Slope","Calibration_in_the_Large"):
        summary[c+"_SD"]=fold_metrics.groupby("Model")[c].std().reindex(summary.Model).to_numpy()
    summary["Folds"]=5
    pooled=pd.DataFrame(pooled_rows)
    for model,(ap,auroc,brier) in EXPECTED.items():
        row=summary.set_index("Model").loc[model]
        if abs(row.PR_AUC-ap)>2e-6 or abs(row.AUROC-auroc)>2e-6 or abs(row.Brier-brier)>2e-6:
            raise ValueError(f"{model} five-fold AP/AUROC/Brier differs from expected: "
                             f"{row.PR_AUC}, {row.AUROC}, {row.Brier}")
    return (fold_metrics,summary,pooled,pd.concat(fold_bins,ignore_index=True),
            pd.concat(pooled_bins,ignore_index=True),pd.DataFrame(top_rows),pd.DataFrame(overlap_rows))


def weighted_quantile_ece(y,p,weights,bins):
    """Exact percentile edges of the encounter-expanded patient bootstrap sample."""
    order=np.argsort(p,kind="mergesort")
    ps=p[order];ys=y[order];ws=weights[order]
    cumulative=np.cumsum(ws)
    n=int(cumulative[-1])
    if n<bins: raise ValueError("Bootstrap sample too small for quantile ECE")
    positions=(n-1)*np.linspace(0,1,bins+1)
    lo=np.floor(positions).astype(int)
    hi=np.ceil(positions).astype(int)
    low_values=ps[np.searchsorted(cumulative,lo+1,side="left")]
    high_values=ps[np.searchsorted(cumulative,hi+1,side="left")]
    edges=low_values+(positions-lo)*(high_values-low_values)
    if len(np.unique(edges))!=bins+1:
        raise ValueError("Bootstrap quantile edges have ties")
    assigned=np.searchsorted(edges[1:-1],ps,side="left")
    residual=np.bincount(assigned,weights=ws*(ys-ps),minlength=bins)
    return float(np.abs(residual).sum()/n)


def weighted_top10(y,p,weights):
    """Duplicated sampled encounters count separately, with score and ID stable ordering."""
    order=np.argsort(-p,kind="mergesort")
    ps=p[order];ys=y[order];ws=weights[order]
    k=max(1,int(np.floor(ws.sum()*.1)))
    cumulative=np.cumsum(ws)
    taken=np.minimum(np.maximum(k-(cumulative-ws),0),ws)
    predicted=np.dot(taken,ps)/k
    observed=np.dot(taken,ys)/k
    return float(predicted),float(observed),int(k)


def bootstrap_fold_setup(part):
    ids,code=np.unique(part.patient_nbr.to_numpy(),return_inverse=True)
    return {"n_patients":len(ids),"code":code,"y":part.y_true.to_numpy(dtype=float),
            "p":{name:part[name].to_numpy(dtype=float) for name in MODELS}}


def bootstrap_all(data,summary,top,args):
    setup=[bootstrap_fold_setup(part) for _,part in data.groupby("Fold",sort=True)]
    rng=np.random.default_rng(args.seed+17000)
    fold_draws={pair:{metric:np.empty(args.bootstrap) for metric in METRICS}
                for pair in PAIRS}
    top_draws={model:{"Mean_Predicted":np.empty(args.bootstrap),
                      "Observed_Rate":np.empty(args.bootstrap),
                      "Gap_ObservedMinusPredicted":np.empty(args.bootstrap)} for model in MODELS}
    diagnostics=[]
    for rep in range(args.bootstrap):
        fold_estimates={name:[] for name in MODELS}
        fold_top={name:[] for name in MODELS}
        for fold,s in enumerate(setup,1):
            counts=np.bincount(rng.integers(0,s["n_patients"],s["n_patients"]),
                               minlength=s["n_patients"])
            w=counts[s["code"]]
            y=s["y"];total=float(w.sum())
            for name in MODELS:
                p=s["p"][name]
                clipped=np.clip(p,EPS,1-EPS)
                row={"Brier":float(np.dot(w,(y-p)**2)/total),
                     "Log_Loss":float(-np.dot(w,y*np.log(clipped)+(1-y)*np.log1p(-clipped))/total)}
                try:
                    row["ECE_quantile"]=weighted_quantile_ece(y,p,w,args.bins)
                except ValueError as error:
                    row["ECE_quantile"]=np.nan
                    diagnostics.append({"Replicate":rep+1,"Fold":fold,"Model":name,
                                        "Statistic":"ECE_quantile","Reason":str(error)})
                try:
                    row["Calibration_Intercept"],row["Calibration_Slope"],row[
                        "Calibration_in_the_Large"]=logistic_calibration(y,p,w)
                except (ArithmeticError,ValueError) as error:
                    for metric in ("Calibration_Intercept","Calibration_Slope",
                                   "Calibration_in_the_Large"): row[metric]=np.nan
                    diagnostics.append({"Replicate":rep+1,"Fold":fold,"Model":name,
                                        "Statistic":"logistic_calibration","Reason":str(error)})
                fold_estimates[name].append(row)
                top_p,top_y,_=weighted_top10(y,p,w)
                fold_top[name].append((top_p,top_y,top_y-top_p))
        for left,right in PAIRS:
            for metric in METRICS:
                left_values=np.array([r[metric] for r in fold_estimates[left]])
                right_values=np.array([r[metric] for r in fold_estimates[right]])
                fold_draws[(left,right)][metric][rep]=float(np.mean(left_values-right_values))
        for name in MODELS:
            values=np.mean(fold_top[name],axis=0)
            for metric,value in zip(top_draws[name],values):
                top_draws[name][metric][rep]=value
        if (rep+1)%250==0:
            print(f"[Calibration bootstrap] {rep+1}/{args.bootstrap}",flush=True)
    pd.DataFrame(diagnostics,columns=["Replicate","Fold","Model","Statistic","Reason"]).to_csv(
        args.outdir/"calibration_bootstrap_diagnostics.csv",index=False)
    observed=summary.set_index("Model")
    rows=[]
    for left,right in PAIRS:
        for metric in METRICS:
            values=fold_draws[(left,right)][metric]
            finite=values[np.isfinite(values)]
            row={"Comparison":f"{left} - {right}","Metric":metric,
                 "Observed_Difference":float(observed.loc[left,metric]-observed.loc[right,metric]),
                 "CI95_Lower":float(np.quantile(finite,.025)) if len(finite) else np.nan,
                 "CI95_Upper":float(np.quantile(finite,.975)) if len(finite) else np.nan,
                 "Fraction_Negative":float((finite<0).mean()) if len(finite) else np.nan,
                 "Successful_Replicates":len(finite),"Failed_Replicates":args.bootstrap-len(finite),
                 "BootstrapReplicates":args.bootstrap,"ResamplingUnit":"patient within fold",
                 "Quantile_Bins":"re-estimated for each model and fold in every draw"}
            rows.append(row)
    comparison=pd.DataFrame(rows)
    comparison.to_csv(args.outdir/"calibration_paired_bootstrap.csv",index=False)
    observed_top=top.groupby("Model")[["Mean_Predicted","Observed_Rate",
                                      "Gap_ObservedMinusPredicted"]].mean()
    high_rows=[]
    for name in MODELS:
        for metric,values in top_draws[name].items():
            high_rows.append({"Model":name,"Metric":metric,"Observed":float(observed_top.loc[name,metric]),
                "CI95_Lower":float(np.quantile(values,.025)),
                "CI95_Upper":float(np.quantile(values,.975)),
                "BootstrapReplicates":args.bootstrap,"ResamplingUnit":"patient within fold",
                "Selection":"top 10% of duplicated encounters reselected each draw"})
    for left,right in PAIRS:
        for metric in ("Mean_Predicted","Observed_Rate","Gap_ObservedMinusPredicted"):
            values=top_draws[left][metric]-top_draws[right][metric]
            high_rows.append({"Model":f"{left} - {right}","Metric":metric,
                "Observed":float(observed_top.loc[left,metric]-observed_top.loc[right,metric]),
                "CI95_Lower":float(np.quantile(values,.025)),
                "CI95_Upper":float(np.quantile(values,.975)),
                "BootstrapReplicates":args.bootstrap,"ResamplingUnit":"patient within fold",
                "Selection":"same patient draws, model-specific top 10% reselected"})
    high=pd.DataFrame(high_rows)
    high.to_csv(args.outdir/"top10_risk_calibration_bootstrap.csv",index=False)
    return comparison,high,pd.DataFrame(diagnostics)


def plot_curves(pooled_bins,fold_bins,top,args):
    for mode,source,filename in (
        ("pooled",pooled_bins,"calibration_curve_pooled.png"),
        ("fivefold",fold_bins,"calibration_curve_fivefold.png"),
        ("zoomed",pooled_bins,"calibration_curve_zoomed.png")):
        fig,ax=plt.subplots(figsize=(12.8,7.2))
        ax.plot([0,1],[0,1],ls="--",color="#555555",lw=1.4,label="Ideal calibration")
        for model in MODELS:
            if mode=="fivefold":
                # Quantile-rank aggregation: the bin boundaries differ by fold.
                part=source.loc[source.Model.eq(model)].groupby("Bin",as_index=False).agg(
                    Mean_Predicted=("Mean_Predicted","mean"),
                    Observed_Rate=("Observed_Rate","mean"),
                    Observed_SD=("Observed_Rate","std"))
                ax.errorbar(part.Mean_Predicted,part.Observed_Rate,yerr=part.Observed_SD,
                    marker="o",markersize=5,lw=2,capsize=2,color=COLORS[model],label=model)
            else:
                part=source.loc[source.Model.eq(model)].sort_values("Bin")
                ax.plot(part.Mean_Predicted,part.Observed_Rate,"o-",lw=2,
                        markersize=6,color=COLORS[model],label=model)
        if mode=="zoomed":
            xmax=float(max(source.Mean_Predicted.max(),source.Observed_Rate.max())*1.12)
            xmax=min(1.,max(.05,xmax))
            ax.set_xlim(0,xmax);ax.set_ylim(0,xmax)
            ax.set_title("Calibration curve: data-driven zoom",fontsize=18)
        else:
            ax.set_xlim(0,1);ax.set_ylim(0,1)
            ax.set_title("Pooled OOF calibration" if mode=="pooled" else
                "Five-fold mean by quantile rank (error bars: fold SD)",fontsize=18)
        ax.set_xlabel("Mean predicted 30-day readmission probability",fontsize=13)
        ax.set_ylabel("Observed 30-day readmission rate",fontsize=13)
        ax.grid(alpha=.2);ax.legend(loc="upper left",fontsize=11)
        fig.tight_layout();fig.savefig(args.outdir/filename,dpi=180);plt.close(fig)
    means=top.groupby("Model",sort=False)[["Mean_Predicted","Observed_Rate"]].mean().reindex(MODELS)
    fig,ax=plt.subplots(figsize=(12.8,7.2))
    x=np.arange(len(MODELS));width=.35
    ax.bar(x-width/2,means.Mean_Predicted,width,label="Mean predicted risk",color="#174A67")
    ax.bar(x+width/2,means.Observed_Rate,width,label="Observed readmission rate",color="#D98527")
    ax.set_xticks(x,MODELS);ax.set_ylabel("Top-10% risk group",fontsize=13)
    ax.set_title("High-risk probability reliability",fontsize=18)
    ax.legend();ax.grid(axis="y",alpha=.2)
    fig.tight_layout();fig.savefig(args.outdir/"top10_risk_calibration.png",dpi=180);plt.close(fig)


def markdown_table(frame,columns,decimals=6):
    lines=["| "+" | ".join(columns)+" |","| "+" | ".join("---" for _ in columns)+" |"]
    for values in frame[columns].itertuples(index=False,name=None):
        cells=[]
        for value in values:
            if isinstance(value,(float,np.floating)):
                cells.append(f"{value:.{decimals}f}" if np.isfinite(value) else "NA")
            else: cells.append(str(value))
        lines.append("| "+" | ".join(cells)+" |")
    return "\n".join(lines)


def observations(summary,paired,top):
    ranking=summary.set_index("Model")
    best_brier=ranking.Brier.idxmin()
    best_ece=ranking.ECE_quantile.idxmin()
    high=top.groupby("Model")[["Mean_Predicted","Observed_Rate",
                               "Gap_ObservedMinusPredicted"]].mean()
    external=paired.loc[paired.Comparison.isin(["CDC - Clinical-only","MEPS - Clinical-only"]) &
                        paired.Metric.isin(["Brier","ECE_quantile"])]
    supported=external.loc[(external.CI95_Lower>0)|(external.CI95_Upper<0)]
    if len(supported):
        significance=f"{len(supported)} of {len(external)} external-versus-clinical Brier/ECE intervals exclude zero."
    else:
        significance="No external-versus-clinical Brier or quantile-ECE 95% interval excludes zero."
    gaps=high.Gap_ObservedMinusPredicted
    direction=("underprediction" if gaps.mean()>.01 else "overprediction" if gaps.mean()<-.01
               else "small mean high-risk gaps")
    return [
        f"{best_brier} has the lowest observed five-fold Brier score; {best_ece} has the lowest observed quantile ECE.",
        significance,
        f"Top-decile encounters show {direction}; model-specific high-risk groups differ, so their gaps describe different selected encounters.",
    ]


def write_report(args,audit,fold,summary,pooled,bins_fold,bins_pooled,paired,diagnostics,top,overlap,high):
    ppt=observations(summary,paired,top)
    main=summary[["Model","Brier","ECE_quantile","Log_Loss","Calibration_Intercept",
                  "Calibration_Slope","Calibration_in_the_Large"]]
    high_mean=top.groupby("Model",sort=False).agg(
        Mean_Predicted=("Mean_Predicted","mean"),Observed_Rate=("Observed_Rate","mean"),
        Gap_ObservedMinusPredicted=("Gap_ObservedMinusPredicted","mean"),
        Encounters=("N","sum"),Positives=("Positives","sum")).reset_index()
    text=[
        "# 三版本正式校準分析：Clinical-only、CDC、MEPS","",
        "## 實驗與 OOF 稽核","",
        f"{audit['encounters']:,} 次就醫、{audit['patients']:,} 位病人；"
        "seed 777、病人互斥五折。三組使用完全相同的 encounter、patient、fold、label。"
        "CDC 為 CatBoost Teacher 版本；MEPS 為 All-Disease 版本。"
        "僅使用外層測試折保存的原始預測機率；沒有重新訓練、重新校準或調整融合權重。","",
        "## 主要校準指標：五折算術平均","",
        markdown_table(main,main.columns.tolist()),"",
        "Pooled OOF 指標另列，不與五折平均混用。", "",
        markdown_table(pooled,["Model","Brier","ECE_quantile","ECE_equal_width",
            "Log_Loss","Calibration_Intercept","Calibration_Slope",
            "Calibration_in_the_Large"]),"",
        "AP、AUROC 與 Top 10% 的 Precision、Recall、F1 也存於校準指標 CSV，"
        "但校準指標全由原始預測機率計算。","",
        "## 分箱與模型定義","",
        "主 ECE 使用每個模型、每個外層測試折各自的 10 個等頻分箱；"
        "pooled OOF 則使用全部對齊預測重新分箱。直接比較模型時遵守同一個預先指定的等頻規則，"
        "但模型間與 fold 間的實際邊界不同；每個 bin 的上下界、樣本數、正例數、平均預測值與觀察率"
        "均存於 bins CSV。另提供 10 個 [0,1] 等寬分箱 ECE 作敏感度分析。"
        "ECE 依分箱方式而變，不能當作門檻無關的排序指標。","",
        "Logistic recalibration 診斷擬合 logit(Y) = intercept + slope × logit(p)，"
        "理想 intercept=0、slope=1。獨立的 calibration-in-the-large 是固定 logit(p) 係數為 1 "
        "的 offset-only 截距。只為估計診斷值而擬合，**不將調整後機率回填為新 OOF**。"
        f"數值穩定所需的輸入截斷為 [{EPS}, 1−{EPS}]。","",
        "五折圖依各折的等頻 bin **分位排名** 對齊，繪製每個分位排名的五折座標平均與觀察率標準差；"
        "不同折的分箱邊界不被誤認為同一機率範圍。局部放大圖之範圍由所有 pooled bin "
        "的預測值與觀察率最大值決定。","",
        "## 病人層級配對 bootstrap","",
        "每折有放回抽樣病人 2,000 次，同一抽樣用於三組模型與三組配對差值；"
        "病人旗下 encounters 一起保留。每次對重抽樣 encounters 重新決定等頻分箱，"
        "重新估計 logistic intercept、slope 與 offset intercept。"
        "差值為五折算術平均差；95% CI 為 2.5 與 97.5 百分位。"
        "若 fit 失敗，診斷檔逐一記錄且比較表列成功與失敗次數。","",
        markdown_table(paired,["Comparison","Metric","Observed_Difference","CI95_Lower",
            "CI95_Upper","Successful_Replicates","Failed_Replicates"]),"",
        f"Bootstrap logistic/binning failures: {len(diagnostics)}。"
        "區間跨零不代表等效；Brier 同時受 discrimination 與 calibration 影響。"
        "Slope 差值本身沒有單調好壞，應看它與 1 的距離；intercept 則看與 0 的距離。","",
        "## Top 10% 高風險機率品質","",
        "每折依各模型原始 OOF 機率選出最高 10% encounters；"
        "此處的 calibration gap = 觀察再住院率 − 平均預測機率。"
        "三組 Top 10% 名單並非完全相同；各組 gap 是各自選中群體的描述。","",
        markdown_table(high_mean,high_mean.columns.tolist()),"",
        "各折 Top 10% 名單交集：", "",
        markdown_table(overlap,overlap.columns.tolist()),"",
        "Bootstrap 每次對重複的 encounters 視為重複觀察，依原先預測分數重新選取最高 10%。"
        "Top 10% gap 的區間見 top10_risk_calibration_bootstrap.csv。","",
        "## 英文 PPT 表格","",
        markdown_table(main,["Model","Brier","ECE_quantile","Log_Loss","Calibration_Slope"]),"",
        "## English slide-ready observations","",
        *["- "+s for s in ppt],"",
        "## 限制與重現","",
        "校準曲線與上述差異屬同一固定五折 OOF 的描述與抽樣不確定性；"
        "沒有獨立外部測試集，也沒有多重比較校正。"
        "SHAP 或特徵消融重要性不能推論機率校準改善。"
        "本報告沒有在外層測試 OOF 上擬合後評估 Platt 或 isotonic 轉換。","",
        "cd /media/synology/G/314554044/diabetes_project",
        "python scripts/experiments/analyze_final_calibration_three_versions.py --bootstrap 2000 --seed 777",""]
    (args.outdir/"FINAL_CALIBRATION_REPORT.md").write_text("\n".join(text),encoding="utf-8")
    return ppt


def run(args):
    data,audit=load_verified(args)
    args.outdir.mkdir(parents=True,exist_ok=True)
    fold,summary,pooled,bins_fold,bins_pooled,top,overlap=evaluate(data,args)
    (args.outdir/"oof_verification_summary.json").write_text(json.dumps(audit,indent=2)+"\n")
    (args.outdir/"run.json").write_text(json.dumps({
        "seed":args.seed,"folds":5,"bootstrap":args.bootstrap,"bins":args.bins,
        "probability_clip_epsilon":EPS,"quantile_rule":"per model and fold, re-estimated each bootstrap",
        "equal_width_rule":"10 equal-width bins over [0,1]",
        "bootstrap_unit":"patient within fold; same patient draws for all models",
        "source_paths":audit["source_paths"]},indent=2)+"\n")
    for name,frame in (
        ("calibration_metrics_by_fold.csv",fold),("calibration_metrics_summary.csv",summary),
        ("calibration_metrics_pooled.csv",pooled),("calibration_bins_by_fold.csv",bins_fold),
        ("calibration_bins_pooled.csv",bins_pooled),("top10_risk_calibration.csv",top),
        ("top10_overlap.csv",overlap)):
        frame.to_csv(args.outdir/name,index=False)
    print("[OOF verified] 99,343 encounters, 69,990 patients, identical five folds, final CDC CatBoost Teacher")
    print("[Observed five-fold metrics]\n"+summary[["Model","PR_AUC","AUROC","Brier",
        "ECE_quantile","ECE_equal_width","Log_Loss","Calibration_Intercept",
        "Calibration_Slope","Calibration_in_the_Large"]].to_string(index=False),flush=True)
    paired,high,diagnostics=bootstrap_all(data,summary,top,args)
    plot_curves(bins_pooled,bins_fold,top,args)
    ppt=write_report(args,audit,fold,summary,pooled,bins_fold,bins_pooled,
                     paired,diagnostics,top,overlap,high)
    print("\n[Paired patient bootstrap]\n"+paired[["Comparison","Metric",
        "Observed_Difference","CI95_Lower","CI95_Upper","Failed_Replicates"]].to_string(index=False),flush=True)
    print("\n[Top 10% risk calibration]\n"+top.groupby("Model")[["Mean_Predicted",
        "Observed_Rate","Gap_ObservedMinusPredicted"]].mean().to_string(),flush=True)
    print("\n[English PPT observations]\n"+"\n".join(ppt),flush=True)
    print(f"Presentation figure: {args.outdir/'calibration_curve_zoomed.png'}")
    print(f"Saved all outputs to {args.outdir}",flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-oof",type=Path,
        default=ROOT/"results/meps_event_ccs_group_hgb_seed777/oof_all.csv")
    parser.add_argument("--clinical-oof",type=Path,
        default=ROOT/"results/ccs_catboost_5fold_seed777/oof_all.csv.gz")
    parser.add_argument("--cdc-oof",type=Path,
        default=ROOT/"results/ccs_cdc_catboost_teacher_5fold_seed777/oof_all.csv.gz")
    parser.add_argument("--meps-oof",type=Path,
        default=ROOT/"results/meps_all_disease_30d_transfer_seed777/oof_all.csv.gz")
    parser.add_argument("--meps-result-dir",type=Path,
        default=ROOT/"results/final_feature_importance_ablation_seed777")
    parser.add_argument("--outdir",type=Path,
        default=ROOT/"results/final_calibration_three_versions_seed777")
    parser.add_argument("--bins",type=int,default=10)
    parser.add_argument("--bootstrap",type=int,default=2000)
    parser.add_argument("--seed",type=int,default=777)
    run(parser.parse_args())


if __name__=="__main__":
    main()
