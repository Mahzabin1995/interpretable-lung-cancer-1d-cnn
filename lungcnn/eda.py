"""Development-only exploratory plots. No test-based model or feature selection."""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from .plots import save
from .data import FEATURES,counts

def development_eda(x,z,y,split,audit,out,status,seed=42):
    ids=split.train
    original=y[ids]
    classes=[audit["raw_target_counts"],audit["unique_target_counts"],counts(original)]
    fig,ax=plt.subplots(figsize=(6,4))
    pos=np.arange(3)
    for k,shift in [(0,-.18),(1,.18)]:
        ax.bar(pos+shift,[d[str(k)] for d in classes],width=.36,label=f"label {k}")
    ax.set(xticks=pos,xticklabels=["Raw","Deduplicated","Fitting rows"],ylabel="Records")
    ax.legend()
    fig.suptitle(status,fontsize=10)
    save(fig,out/"cohort_counts.png")
    pca=PCA(n_components=2,random_state=seed)
    pc=pca.fit_transform(z[ids,:,0])
    ts=TSNE(n_components=2,perplexity=min(30,max(2,(len(ids)-1)//3)),
            init="pca",learning_rate="auto",random_state=seed).fit_transform(z[ids,:,0])
    fig,ax=plt.subplots(1,2,figsize=(10,4))
    for k in (0,1):
        mask=original==k
        for a,arr in zip(ax,[pc,ts]):
            a.scatter(arr[mask,0],arr[mask,1],s=16,alpha=.7,label=f"label {k}")
    ax[0].set_title(f"PCA — variance {pca.explained_variance_ratio_.sum():.1%}")
    ax[1].set_title("t-SNE (development only)")
    ax[0].legend()
    fig.suptitle(status,fontsize=10)
    save(fig,out/"development_embeddings.png")
    f=pd.DataFrame(x[ids],columns=FEATURES)
    f["label"]=original
    f.groupby("label")[["AGE","GENDER"]].agg(["count","mean","std","min","max"]).to_csv(
        out/"development_demography.csv")
