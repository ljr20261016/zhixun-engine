"""Regularized class-conditional Gaussian scores on gas response profiles."""
import numpy as np


def transform(x,unit,relative):
    responses=np.arcsinh(x/unit).reshape(-1,16,8)
    return (responses-relative*responses.mean(axis=1,keepdims=True)).reshape(-1,128)


def fit(x,y,unit,scale,noise=.08,rank=24):
    rng=np.random.default_rng(118)
    # Keep the augmentation budget bounded while preserving every available class.
    if len(x)>2400:
        rows=np.concatenate([rng.choice(np.flatnonzero(y==k),min(400,np.sum(y==k)),replace=False)
                             for k in np.unique(y)])
        x,y=x[rows],y[rows]
    relative=.65 if len(x)>=800 else 0.
    blocks=[x]
    for i in range(8):
        shifts=np.repeat(rng.normal(size=(len(x),16)),8,axis=1)
        blocks.append(x+noise*shifts*scale)
    z=transform(np.vstack(blocks),unit,relative)
    y=np.tile(y,len(blocks))
    mean=z.mean(0)
    std=np.maximum(z.std(0),.01)
    z=(z-mean)/std
    _,vectors=np.linalg.eigh(z.T@z)
    axes=vectors[:,-rank:]
    small=z@axes
    labels=[]
    centers=[]
    assigned=np.zeros(len(y),dtype=int)
    for c in np.unique(y):
        rows=small[y==c]
        k=min(3,max(1,len(rows)//90)) if relative else 1
        seeds=rows[rng.choice(len(rows),k,replace=False)].copy()
        for _ in range(8):
            nearest=((rows[:,None,:]-seeds)**2).sum(2).argmin(1)
            for j in np.unique(nearest):
                seeds[j]=rows[nearest==j].mean(0)
        for j in np.unique(nearest):
            assigned[np.flatnonzero(y==c)[nearest==j]]=len(centers)
            centers.append(seeds[j])
            labels.append(c)
    centers=np.array(centers)
    differences=small-centers[assigned]
    pooled=differences.T@differences/len(y)
    prec=[]
    offsets=[]
    for c in range(len(centers)):
        e=differences[assigned==c]
        cov=.85*(e.T@e/len(e))+.15*pooled+.05*np.eye(rank)
        prec.append(np.linalg.inv(cov))
        offsets.append(np.linalg.slogdet(cov)[1])
    return dict(relative=np.asarray(relative),unit=unit,mean=mean,std=std,axes=axes,centers=centers,
                precision=np.asarray(prec),offsets=np.array(offsets),labels=np.asarray(labels))


def predict(x,h):
    z=((transform(x,h['unit'],h['relative'])-h['mean'])/h['std'])@h['axes']
    e=z[:,None,:]-h['centers']
    scores=-.5*(np.einsum('nci,cij,ncj->nc',e,h['precision'],e,optimize=True)+h['offsets'])
    p=np.exp((scores-scores.max(1,keepdims=True))/3)
    classes=np.stack([p[:,h['labels']==c].mean(1) for c in range(int(h['labels'].max())+1)],axis=1)
    return classes/classes.sum(1,keepdims=True)
