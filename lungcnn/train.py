"""Seeded minibatch learning, validation early stopping and safe local checkpoints."""
from pathlib import Path
import numpy as np
from .model import CNN, Adam, loss_and_grad

def fit(x,y,sample_ids,val_ids,seed=42,epochs=100,batch_size=32,lr=.001,patience=12,width=1):
    if epochs<1 or batch_size<2 or patience<1 or len(sample_ids)<2:
        raise ValueError("Invalid training configuration")
    if np.intersect1d(sample_ids,val_ids).size:
        raise ValueError("Training and validation overlap")
    model=CNN(seed,width)
    optimizer=Adam(lr)
    rng=np.random.default_rng(seed)
    best=float("inf")
    best_state=None
    best_epoch=0
    history=[]
    for epoch in range(1,epochs+1):
        losses=[]
        ns=[]
        ids=rng.permutation(sample_ids)
        batches=[ids[i:i+batch_size] for i in range(0,len(ids),batch_size)]
        # Dense BN requires meaningful batch stats; merge singleton remainder.
        if len(batches)>1 and len(batches[-1])==1:
            batches[-2]=np.concatenate(batches[-2:])
            batches.pop()
        for idx in batches:
            logits=model.forward(x[idx],training=True)
            loss,grad=loss_and_grad(logits,y[idx])
            if not np.isfinite(loss):
                raise FloatingPointError("Nonfinite train loss")
            model.backward(grad)
            optimizer.step(model)
            losses.append(loss)
            ns.append(len(idx))
        v_logits=model.forward(x[val_ids])
        vloss,_=loss_and_grad(v_logits,y[val_ids])
        if not np.isfinite(vloss):
            raise FloatingPointError("Nonfinite validation loss")
        history.append({"epoch":epoch,"train_loss":float(np.average(losses,weights=ns)),
                        "val_loss":vloss,
                        "train_accuracy":float(((model.predict(x[sample_ids])>=.5)==y[sample_ids]).mean()),
                        "val_accuracy":float(((model.predict(x[val_ids])>=.5)==y[val_ids]).mean())})
        if vloss < best-1e-6:
            best,best_epoch,best_state=vloss,epoch,model.snapshot()
        if epoch-best_epoch>=patience:
            break
    if best_state is None:
        raise RuntimeError("No valid validation checkpoint")
    model.restore(best_state)
    return model,history,best_epoch

def save_weights(model,path):
    np.savez_compressed(Path(path),**model.snapshot())

def load_weights(path,width=1):
    model=CNN(width=width)
    with np.load(Path(path),allow_pickle=False) as weights:
        model.restore({k:weights[k] for k in weights.files})
    return model
