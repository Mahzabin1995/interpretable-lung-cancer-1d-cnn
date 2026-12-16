"""Research-only metrics, confidence intervals and importance."""
import numpy as np
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score, confusion_matrix, balanced_accuracy_score,
    brier_score_loss, classification_report)
from scipy.stats import norm, binomtest

def wilson(k,n,alpha=.05):
    if n<=0:
        return None
    z=norm.ppf(1-alpha/2)
    p=k/n
    center=(p+z*z/(2*n))/(1+z*z/n)
    half=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/(1+z*z/n)
    return [float(max(0,center-half)),float(min(1,center+half))]

def metrics(y,p,threshold=.5,bootstrap=300,seed=0):
    y,p=np.asarray(y),np.asarray(p,float)
    if y.ndim!=1 or p.shape!=y.shape or set(np.unique(y))!={0,1}:
        raise ValueError("Both classes and aligned one-dimensional probabilities required")
    if not np.isfinite(p).all() or ((p<0)|(p>1)).any() or not 0<=threshold<=1:
        raise ValueError("Invalid probabilities or threshold")
    pred=(p>=threshold).astype(int)
    tn,fp,fn,tp=map(int,confusion_matrix(y,pred,labels=[0,1]).ravel())
    out={"n":len(y),"tn":tn,"fp":fp,"fn":fn,"tp":tp,
         "accuracy":accuracy_score(y,pred),
         "precision_positive":precision_score(y,pred,zero_division=0),
         "recall_positive":recall_score(y,pred,zero_division=0),
         "specificity":tn/(tn+fp),
         "f1_positive":f1_score(y,pred,zero_division=0),
         "macro_f1":f1_score(y,pred,average="macro",zero_division=0),
         "balanced_accuracy":balanced_accuracy_score(y,pred),
         "auroc":roc_auc_score(y,p),"average_precision":average_precision_score(y,p),
         "brier":brier_score_loss(y,p),
         "accuracy_wilson95":wilson(tp+tn,len(y)),
         "sensitivity_wilson95":wilson(tp,tp+fn),
         "specificity_wilson95":wilson(tn,tn+fp),
         "classification_report":classification_report(y,pred,labels=[0,1],
             target_names=["NO","YES"],zero_division=0,output_dict=True)}
    if bootstrap>0:
        rng=np.random.default_rng(seed)
        cls=[np.flatnonzero(y==i) for i in (0,1)]
        values=[]
        for _ in range(bootstrap):
            idx=np.concatenate([rng.choice(c,len(c),replace=True) for c in cls])
            values.append(roc_auc_score(y[idx],p[idx]))
        out["auroc_stratified_bootstrap95"]=np.percentile(values,[2.5,97.5]).tolist()
    return out

def permutation_auc(model,x,y,repeats=10,seed=42):
    if repeats<1:
        raise ValueError("Positive repeats required")
    baseline=roc_auc_score(y,model.predict(x))
    rng=np.random.default_rng(seed)
    scores=[]
    for j in range(x.shape[1]):
        diffs=[]
        for _ in range(repeats):
            altered=x.copy()
            altered[:,j,:]=altered[rng.permutation(len(x)),j,:]
            diffs.append(baseline-roc_auc_score(y,model.predict(altered)))
        scores.append((float(np.mean(diffs)),float(np.std(diffs,ddof=1)) if repeats>1 else 0.))
    return scores

def paired_comparison(y,p_cnn,p_baseline,bootstrap=300,seed=42):
    """Exploratory fixed-test paired comparisons, not evidence of clinical superiority."""
    y=np.asarray(y)
    p_cnn,p_baseline=np.asarray(p_cnn),np.asarray(p_baseline)
    if y.shape!=p_cnn.shape or y.shape!=p_baseline.shape:
        raise ValueError("Paired score vectors must align")
    cnn=(p_cnn>=.5)==y
    base=(p_baseline>=.5)==y
    b=int((cnn & ~base).sum())
    c=int((~cnn & base).sum())
    out={"cnn_only_correct":b,"baseline_only_correct":c,
         "mcnemar_exact_two_sided_p":float(binomtest(b,b+c,p=.5).pvalue) if b+c else 1.,
         "auroc_difference":float(roc_auc_score(y,p_cnn)-roc_auc_score(y,p_baseline))}
    if bootstrap>0:
        rng=np.random.default_rng(seed)
        cls=[np.flatnonzero(y==i) for i in (0,1)]
        diffs=[]
        for _ in range(bootstrap):
            idx=np.concatenate([rng.choice(c,len(c),replace=True) for c in cls])
            diffs.append(roc_auc_score(y[idx],p_cnn[idx])-roc_auc_score(y[idx],p_baseline[idx]))
        out["paired_stratified_bootstrap95"]=np.percentile(diffs,[2.5,97.5]).tolist()
    return out
