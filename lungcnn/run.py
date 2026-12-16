"""End-to-end offline research workflow. Synthetic outputs are not medical evidence."""
import argparse
import json
import platform
from pathlib import Path
import numpy as np
import pandas as pd
import sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from .data import FEATURES,TARGET,counts,sha256,prepare,make_split,resample,scale,synthetic
from .train import fit,save_weights,load_weights
from .evaluate import metrics,permutation_auc,paired_comparison
from .eda import development_eda
from .plots import curves,history_plot,confusion,importance

def dump(path,obj):
    Path(path).write_text(json.dumps(obj,indent=2,allow_nan=False)+"\n",encoding="utf-8")

def run(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    group=p.add_mutually_exclusive_group(required=True)
    group.add_argument("--csv",type=Path)
    group.add_argument("--synthetic",action="store_true")
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--seeds",type=int,nargs="+",default=[42,43,44,45,46])
    p.add_argument("--split-seed",type=int,default=42)
    p.add_argument("--epochs",type=int,default=100)
    p.add_argument("--batch-size",type=int,default=32)
    p.add_argument("--lr",type=float,default=.001)
    p.add_argument("--patience",type=int,default=12)
    p.add_argument("--bootstrap",type=int,default=300)
    p.add_argument("--permutations",type=int,default=10)
    p.add_argument("--synthetic-size",type=int,default=120)
    p.add_argument("--compact-smoke",action="store_true",
                   help="Use reduced channel widths for software testing, synthetic only")
    a=p.parse_args(argv)
    if (a.compact_smoke and not a.synthetic) or len(set(a.seeds))!=len(a.seeds):
        raise ValueError("Compact mode is synthetic only; seeds must be unique")
    if a.bootstrap<0 or a.permutations<1:
        raise ValueError("Invalid evaluation configuration")
    if a.epochs<1 or a.batch_size<2 or a.patience<1 or not np.isfinite(a.lr) or a.lr<=0:
        raise ValueError("Invalid training configuration")
    frame=synthetic(n=a.synthetic_size) if a.synthetic else pd.read_csv(a.csv)
    x,y,audit=prepare(frame)
    split=make_split(y,a.split_seed)
    z,scaler=scale(x,split)
    z=z[:,:,None]
    status="SYNTHETIC software test only" if a.synthetic else "Local survey benchmark — research only"
    a.output.mkdir(parents=True,exist_ok=False)
    out=a.output
    width=8 if a.compact_smoke else 1
    manifest={"status":status,"source_sha256":None if a.synthetic else sha256(a.csv),
             "audit":audit,"features":list(FEATURES),"split_seed":a.split_seed,
             "seeds":a.seeds,"epoch_limit":a.epochs,"batch_size":a.batch_size,
             "learning_rate":a.lr,"patience":a.patience,"width_divisor":width,
             "threshold":.5,"bootstrap_repeats":a.bootstrap,"permutation_repeats":a.permutations,
             "python":platform.python_version(),"numpy":np.__version__,
             "sklearn":sklearn.__version__,"pandas":pd.__version__,
             "data_policy":"exact duplicate removal; conflicting profiles rejected",
             "partition_counts":{k:counts(y[getattr(split,k)]) for k in ("train","val","test")},
             "study_status":"Not original reported experiments; no clinical validation"}
    dump(out/"manifest.json",manifest)
    dump(out/"scaler.json",{"features":list(FEATURES),"mean":scaler.mean_.tolist(),
                            "scale":scaler.scale_.tolist(),"width_divisor":width})
    split_rows=[]
    for name in ("train","val","test"):
        split_rows += [{"row_id":int(i),"partition":name} for i in getattr(split,name)]
    pd.DataFrame(split_rows).to_csv(out/"local_split.csv",index=False)
    development_eda(x,z,y,split,audit,out,status,a.split_seed)
    all_metrics=[]
    per_feature=[]
    for seed in a.seeds:
        sub=out/f"seed_{seed}"
        sub.mkdir()
        sample=resample(y,split.train,seed)
        dump(sub/"training_counts.json",{"before":counts(y[split.train]),"after":counts(y[sample])})
        pd.DataFrame({"row_id":sample}).to_csv(sub/"training_resample_local.csv",index=False)
        model,h,best=fit(z,y,sample,split.val,seed,a.epochs,a.batch_size,a.lr,a.patience,width)
        pr=model.predict(z[split.test])
        m=metrics(y[split.test],pr,bootstrap=a.bootstrap,seed=seed)
        m.update({"seed":seed,"best_epoch":best,"epochs_ran":len(h),"parameter_count":model.parameter_count()})
        dump(sub/"metrics.json",m)
        all_metrics.append(m)
        pd.DataFrame(h).to_csv(sub/"history.csv",index=False)
        save_weights(model,sub/"cnn_weights.npz")
        restored=load_weights(sub/"cnn_weights.npz",width)
        if not np.array_equal(pr,restored.predict(z[split.test])):
            raise RuntimeError("Checkpoint roundtrip changed predictions")
        pd.DataFrame({"row_id":split.test,"label":y[split.test],"score_yes":pr}).to_csv(
            sub/"test_predictions_local.csv",index=False)
        trace=[]
        model.forward(z[:1],trace=trace)
        dump(sub/"shape_trace.json",trace)
        # Explanation on untouched validation data, not test-driven selection.
        pi=permutation_auc(model,z[split.val],y[split.val],a.permutations,seed)
        # RF impurity importance and univariate correlation are separate proxies.
        rf=RandomForestClassifier(n_estimators=200,min_samples_leaf=2,random_state=seed,n_jobs=1)
        rf.fit(z[sample,:,0],y[sample])
        lr=LogisticRegression(max_iter=1000,random_state=seed)
        lr.fit(z[sample,:,0],y[sample])
        baseline={}
        comparisons={}
        for name,est in [("random_forest",rf),("logistic_regression",lr)]:
            bp=est.predict_proba(z[split.test,:,0])[:,1]
            baseline[name]=metrics(y[split.test],bp,bootstrap=a.bootstrap,seed=seed)
            comparisons[name]=paired_comparison(y[split.test],pr,bp,a.bootstrap,seed)
        dump(sub/"baseline_metrics.json",baseline)
        dump(sub/"paired_comparisons.json",comparisons)
        corr=[]
        for j in range(len(FEATURES)):
            col=x[split.train,j]
            corr.append(float(np.corrcoef(col,y[split.train])[0,1]) if np.std(col)>0 else None)
        f=pd.DataFrame({"feature":FEATURES,"cnn_validation_auc_drop":[v[0] for v in pi],
                        "cnn_validation_auc_drop_sd":[v[1] for v in pi],
                        "rf_impurity_training_importance":rf.feature_importances_,
                        "original_train_pearson":corr})
        f.to_csv(sub/"feature_importance.csv",index=False)
        per_feature.append(f.assign(seed=seed))
        label=f"{status} | seed {seed}"
        curves(y[split.test],pr,sub/"roc_pr.png",label)
        history_plot(h,sub/"learning_curves.png",label)
        confusion(y[split.test],pr,sub/"confusion.png",label)
        importance(f,sub/"importance.png",label)
    fields=["accuracy","precision_positive","recall_positive","specificity","f1_positive",
            "macro_f1","balanced_accuracy","auroc","average_precision","brier"]
    summary=[]
    for k in fields:
        vals=[m[k] for m in all_metrics]
        summary.append({"metric":k,"mean":float(np.mean(vals)),
                        "sd":float(np.std(vals,ddof=1)) if len(vals)>1 else None,
                        "runs":len(vals)})
    pd.DataFrame(summary).to_csv(out/"seed_summary.csv",index=False)
    pd.concat(per_feature,ignore_index=True).to_csv(out/"importance_all_seeds.csv",index=False)
    dump(out/"complete.json",{"status":status,"runs":len(a.seeds),"completed":True})
    print(f"Completed {status}: {out}")

if __name__=="__main__":
    run()
