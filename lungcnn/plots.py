"""Offline figures; no clinical interpretation or identifiable patient records."""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, precision_recall_curve, confusion_matrix

def save(fig,out):
    fig.tight_layout()
    fig.savefig(out,dpi=180,bbox_inches="tight")
    plt.close(fig)

def curves(y,p,out,status):
    fpr,tpr,_=roc_curve(y,p)
    pre,rec,_=precision_recall_curve(y,p)
    fig,ax=plt.subplots(1,2,figsize=(10,4))
    ax[0].plot(fpr,tpr);ax[0].plot([0,1],[0,1],"--",color="gray")
    ax[0].set(xlabel="False positive rate",ylabel="True positive rate",title="ROC")
    ax[1].plot(rec,pre);ax[1].axhline(y.mean(),ls="--",color="gray")
    ax[1].set(xlabel="Recall",ylabel="Precision",title="Precision–recall")
    fig.suptitle(status,fontsize=10)
    save(fig,out)

def history_plot(history,out,status):
    fig,ax=plt.subplots(1,2,figsize=(10,4))
    e=[r["epoch"] for r in history]
    for split in ("train","val"):
        ax[0].plot(e,[r[split+"_loss"] for r in history],label=split)
        ax[1].plot(e,[r[split+"_accuracy"] for r in history],label=split)
    for a, title in zip(ax,["Cross entropy","Accuracy"]):
        a.set(xlabel="Epoch",title=title);a.legend()
    fig.suptitle(status,fontsize=10)
    save(fig,out)

def confusion(y,p,out,status):
    cm=confusion_matrix(y,p>=.5,labels=[0,1])
    fig,ax=plt.subplots(figsize=(4.8,4))
    ax.imshow(cm,cmap="Blues")
    for i,j in np.ndindex(cm.shape):
        ax.text(j,i,str(cm[i,j]),ha="center",va="center",
                color="white" if cm[i,j]>cm.max()/2 else "black")
    ax.set(xticks=[0,1],yticks=[0,1],xticklabels=["NO","YES"],yticklabels=["NO","YES"],
           xlabel="Predicted survey label",ylabel="Actual survey label")
    fig.suptitle(status,fontsize=9)
    save(fig,out)

def importance(frame,out,status):
    f=frame.sort_values("cnn_validation_auc_drop")
    fig,ax=plt.subplots(figsize=(8,6))
    ax.barh(f.feature,f.cnn_validation_auc_drop,xerr=f.cnn_validation_auc_drop_sd)
    ax.axvline(0,color="gray",lw=.8)
    ax.set_xlabel("Validation AUROC decrease (mean ± SD over permutations)")
    fig.suptitle(status,fontsize=9)
    save(fig,out)
