"""Reanalyse aligned binary expert scores. Runs never overwrite an existing output directory."""
from pathlib import Path
from functools import lru_cache
import argparse, hashlib, json, sys, shutil, platform
from datetime import datetime
import numpy as np
import pandas as pd
import scipy, sklearn
from scipy.stats import beta, binom
from scipy.special import expit
from scipy.optimize import minimize_scalar
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

ROOT = Path(__file__).resolve().parent
GRID = np.linspace(.5,.99,10)
METHODS = {'SFT':(0,), 'MulT':(1,), 'MMIM':(2,), 'BERT':(3,), 'SFT_MulT':(0,1),
           'SFT_MMIM':(0,2), 'BERT_MMIM':(3,2), 'MulT_MMIM':(1,2), 'Equal':(0,1,2), 'Tri':(0,1,2)}


def load(path):
    fields = ('id', 'class', 'y', 'sft', 'mult', 'mult_logits', 'mmim', 'bert')
    expected = {f'{field}_{tag}' for field in fields for tag in ('v', 't')}
    with np.load(path, allow_pickle=False) as f:
        if set(f.files) != expected or len(f.files) != len(expected):
            raise ValueError(f'Expected unique fields. Missing {sorted(expected-set(f.files))}, extra {sorted(set(f.files)-expected)}')
        d = dict(f)
    videos = []
    for tag in ('v', 't'):
        ids = d['id_'+tag]
        if ids.ndim != 1 or not ids.size or ids.dtype.kind != 'U' or len(np.unique(ids)) != len(ids):
            raise ValueError(f'id_{tag} must be a nonempty vector of unique Unicode IDs')
        parts = [s.split('$_$') for s in ids]
        if any(len(x) != 2 or not all(t.strip() for t in x) for x in parts):
            raise ValueError(f'id_{tag} must use video$_$clip')
        videos.append(np.array([x[0] for x in parts]))
        for field in fields[1:]:
            key = field+'_'+tag
            x = d[key]
            label = field in ('class', 'y')
            shape = (len(ids),) if label or field == 'mmim' else (len(ids), 2)
            if x.shape != shape or x.dtype.kind not in ('iu' if label else 'f') or not np.isfinite(x).all():
                raise ValueError(f'{key} requires finite values with shape {shape} and the documented dtype')
            if label:
                d[key] = x.astype(np.int64)
            if field in ('sft', 'mult', 'bert') and (x.min()<0 or x.max()>1 or not np.allclose(x.sum(1), 1, atol=1e-5, rtol=0)):
                raise ValueError(f'{key} rows must be probability distributions')
        cls, y = d['class_'+tag], d['y_'+tag]
        if not np.isin(cls, [0,1,2]).all() or set(y) != {0,1} or not np.array_equal(y, cls != 0):
            raise ValueError(f'class_{tag} and y_{tag} must encode both binary classes with y = (class != 0)')
        logits = d['mult_logits_'+tag].astype(float)
        if not np.allclose(expit(logits[:,1]-logits[:,0]), d['mult_'+tag][:,1], atol=1e-5, rtol=0):
            raise ValueError(f'mult_{tag} disagrees with mult_logits_{tag}')
    if set(videos[0]).intersection(videos[1]):
        raise ValueError('Validation and test video IDs overlap')
    if len(np.unique(videos[0])) < 10 or min(np.bincount(d['y_v'])) < 10:
        raise ValueError('The full sweep requires at least ten validation videos and ten examples of each binary class')
    return d, videos[0]


def nll(p,y):
    return -np.log(np.clip(np.where(y==1,p,1-p),1e-12,1)).mean(axis=-1)


def calibrate(d,idx):
    y=d['y_v'][idx]
    train=[]
    test=[]
    pars={}
    for key in ('sft','mult','mmim','bert'):
        if key=='mmim':
            x=d['mmim_v'].reshape(-1,1)
            lr=LogisticRegression(C=1e6,max_iter=2000).fit(x[idx],y)
            train.append(lr.predict_proba(x)[:,1])
            test.append(lr.predict_proba(d['mmim_t'].reshape(-1,1))[:,1])
            pars.update(slope=lr.coef_[0,0],intercept=lr.intercept_[0])
        else:
            def diff(t):
                z=d['mult_logits_'+t].astype(float) if key=='mult' else np.log(np.clip(d[key+'_'+t].astype(float),1e-12,1))
                return z[:,1]-z[:,0]
            x=diff('v')
            v=x[idx]*(1-2*y)
            opt=minimize_scalar(lambda b: np.logaddexp(0,v*b).mean(),bounds=(.01,100),method='bounded')
            assert opt.success
            pars['T_'+key]=1/opt.x
            train.append(expit(x*opt.x))
            test.append(expit(diff('t')*opt.x))
    return np.array(train),np.array(test),pars


def score(p):
    return np.maximum(p,1-p)


@lru_cache(None)
def limits(m,a,delta):
    n=np.arange(1,m+1)
    cutoff=binom.ppf(delta,n,a).astype(int)-1
    return cutoff+(binom.cdf(cutoff+1,n,a)<=delta)


def prefix(p,y,a,delta=.05):
    p=np.atleast_2d(p)
    c=score(p)
    ix=np.argsort(-c,axis=1,kind='stable')
    conf=np.take_along_axis(c,ix,axis=1)
    e=np.cumsum(np.take_along_axis((p>.5)!=y,ix,axis=1),axis=1)
    n=np.arange(1,len(y)+1)
    valid=e<=(limits(len(y),a,delta) if delta else a*n+1e-12)
    valid[:,:-1] &= conf[:,:-1]>conf[:,1:]
    num=(valid*n).max(axis=1)
    i=np.arange(len(p))
    return num,np.where(num,e[i,num-1],0),np.where(num,conf[i,num-1],np.inf)


def weights(name,steps=10):
    ix=METHODS[name]
    if len(ix)==1 or name=='Equal':
        return np.eye(4)[list(ix)].mean(0,keepdims=True)
    if len(ix)==2:
        raw=[[i,steps-i] for i in range(steps+1)]
    else:
        raw=[[i,j,steps-i-j] for i in range(steps+1) for j in range(steps-i+1)]
    return np.asarray(raw)@np.eye(4)[list(ix)]/steps


def fit(name,p,y,idx,a,steps=10):
    w=weights(name,steps)
    mix=w@p[:,idx]
    n,e,_=prefix(mix,y[idx],a)
    j=np.lexsort((np.arange(len(w)),nll(mix,y[idx]),e,-n))[0]
    return w[j],int(n[j]),int((n==n[j]).sum())


def cp(e,n,delta=.05):
    if n==0: return np.nan
    return 1. if e==n else beta.ppf(1-delta,e+1,n-e)


def threshold(p,y,a,rule):
    c=score(p)
    err=(p>.5)!=y
    delta=.05
    if rule in ('bonf','sequence'):
        if rule=='bonf': delta/=len(GRID)
        best=np.inf
        for t in GRID[::-1]:
            mask=c>=t
            if not mask.any() or binom.cdf(err[mask].sum(),mask.sum(),a)>delta:
                if rule=='sequence': break
            elif mask.sum()>(c>=best).sum(): best=t
        return best,delta,len(GRID)
    if rule=='sgr':
        lo,hi=1,len(c)
        k=int(np.ceil(np.log2(hi)))
        delta/=k
        asc=np.sort(c)
        for _ in range(k):
            j=(lo+hi+1)//2
            t=asc[j-1]
            mask=c>=t
            if cp(err[mask].sum(),mask.sum(),delta)<a: hi=j
            else: lo=j
        return t,delta,k
    return float(prefix(p,y,a,0 if rule=='emp' else .05)[2][0]),delta,len(np.unique(c))


def evaluate(p,y,t,delta=.05):
    mask=score(p)>=t
    wrong=(p>.5)!=y
    n=int(mask.sum())
    e=int(wrong[mask].sum())
    return dict(total=len(y),accepted=n,errors=e,coverage=n/len(y),risk=e/n if n else np.nan,
                selective=1-e/n if n else np.nan,ucb=cp(e,n,delta),full=1-wrong.mean())


def split(y,g,k,seed,unit='video'):
    if unit=='video':
        pairs=list(StratifiedGroupKFold(k,shuffle=True,random_state=seed).split(y,y,g))
        assert all(not set(g[i]).intersection(g[j]) for i,j in pairs)
    else:
        pairs=list(StratifiedKFold(k,shuffle=True,random_state=seed).split(y,y))
    assert np.array_equal(np.sort(np.concatenate([j for i,j in pairs])),np.arange(len(y)))
    return pairs


def run(path,out):
    d,g=load(path)
    y=d['y_v']
    yt=d['y_t']
    full=np.arange(len(y))
    pv,pt,params=calibrate(d,full)
    runid=path.stem
    rows=[]
    folds=[]
    saved={'id':d['id_t'],'y':yt,'cls':d['class_t'],'id_v':d['id_v'],'y_v':y}
    def row(name,rule,v,labels,test,w,a=.1,**kw):
        t,delta,m=threshold(v,labels,a,rule)
        val=evaluate(v,labels,t,delta)
        res=evaluate(test,yt,t)
        rows.append(dict(run=runid,dataset=runid.split('_')[0],method=name,rule=rule,alpha=a,delta=delta,
            tau=t,candidates=m,weights=json.dumps(w.tolist()),feasible=bool(val['accepted'] and
            (val['risk']<=a+1e-12 if rule=='emp' else val['ucb']<a if rule=='sgr' else val['ucb']<=a+1e-12)),
            **{'val_'+k:b for k,b in val.items()},**res,**kw))
        return score(test)>=t
    def cross(k,seed,a,names,unit='video',steps=10,primary=False):
        oof={name:np.full(len(y),np.nan) for name in names}
        for f,(tr,hold) in enumerate(split(y,g,k,seed,unit)):
            v,_,pars=calibrate(d,tr)
            if primary:
                saved.setdefault('fold',np.zeros(len(y),int))[hold]=f
            for name in names:
                w,n,ties=fit(name,v,y,tr,a,steps)
                oof[name][hold]=w@v[:,hold]
                folds.append(dict(run=runid,method=name,K=k,seed=seed,unit=unit,alpha=a,steps=steps,fold=f,
                    fit_n=len(tr),hold_n=len(hold),fit_accept=n,ties=ties,weights=json.dumps(w.tolist()),**pars))
        for name,v in oof.items():
            assert np.isfinite(v).all()
            w,n,ties=fit(name,pv,y,full,a,steps)
            test=w@pt
            kw=dict(K=k,seed=seed,unit=unit,steps=steps,fit_accept=n,ties=ties)
            mask=row(name,'cp',v,y,test,w,a,phase='oof',**kw)
            if primary:
                saved['p_'+name]=test
                saved['accept_'+name]=mask
                saved['oof_'+name]=v
                saved['valid_'+name]=w@pv
                for rule in ('emp','cp'):
                    acc=row(name,rule,w@pv,y,test,w,a,phase='same',**kw)
                    if rule=='cp': saved['insample_'+name]=acc
                row(name,'bonf',v,y,test,w,a,phase='oof',**kw)
    cross(5,0,.1,METHODS,primary=True)
    np.savez_compressed(out/'predictions'/path.name,**saved)
    print(runid,'primary ready',flush=True)
    for seed in range(5):
        for k in [2,3,5,10]:
            if (seed,k)!=(0,5): cross(k,seed,.1,['Tri'])
        tr,cal=split(y,g,2,seed)[0]
        v,test,pars=calibrate(d,tr)
        groups=np.unique(g[cal])
        np.random.default_rng(seed).shuffle(groups)
        for name in METHODS:
            w,n,ties=fit(name,v,y,tr,.1)
            for ratio in ([.25,.5,.75,1.] if name=='Tri' else [1.]):
                idx=cal[np.isin(g[cal],groups[:max(1,round(len(groups)*ratio))])]
                for rule in ('cp','bonf','sequence','sgr'):
                    row(name,rule,w@v[:,idx],y[idx],w@test,w,phase='split',K=2,seed=seed,unit='video',steps=10,
                        fraction=ratio,fit_accept=n,ties=ties,**pars)
    for a in [.05,.075,.125,.15,.2]: cross(5,0,a,['Tri'])
    cross(5,0,.1,['Tri'],unit='utterance')
    cross(5,0,.1,['Tri'],steps=5)
    pd.DataFrame(rows).to_csv(out/(runid+'.csv'),index=False)
    pd.DataFrame(folds).to_csv(out/(runid+'_folds.csv'),index=False)
    (out/(runid+'_fit.json')).write_text(json.dumps(dict(input_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        groups=len(set(g)),**params),indent=2),encoding='utf8')
    print(runid,len(rows),len(folds),flush=True)


def validate(path):
    d, g = load(path)
    y = d['y_v']
    for seed in range(5):
        for k in (2, 3, 5, 10):
            pairs = split(y, g, k, seed)
            if any(not len(hold) or len(np.unique(y[train])) != 2 for train, hold in pairs):
                raise ValueError(f'Empty fold or single-class fit for seed {seed}, K={k}')
            if k == 2:
                cal = pairs[0][1]
                groups = np.unique(g[cal])
                np.random.default_rng(seed).shuffle(groups)
                if np.isin(g[cal], groups[:max(1,round(len(groups)*.25))]).sum() < 2:
                    raise ValueError('The smallest split needs at least two calibration examples for SGR')


def main(argv=None):
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--inputs',type=Path,required=True,help='Directory of aligned NPZ runs for one inference path')
    ap.add_argument('--out',type=Path,help='Fresh output directory for this batch')
    ap.add_argument('--check',action='store_true',help='Validate schema and fold feasibility only')
    ap.add_argument('--variant',choices=['masked','unmasked','synthetic','custom'],default='custom',help='Provenance tag only')
    ap.add_argument('--pattern',default='*.npz')
    args=ap.parse_args(argv)
    if not args.check and args.out is None: ap.error('--out is required unless --check is set')
    if '/' in args.pattern or '\\' in args.pattern: ap.error('Use a filename pattern within a single directory')
    files=sorted(p for p in args.inputs.glob(args.pattern) if p.is_file() and p.suffix=='.npz')
    if not files: ap.error('Missing aligned score packages')
    if any(p.stem.endswith('_folds') for p in files): ap.error('Run IDs ending in _folds are reserved')
    for file in files:
        try:
            validate(file)
        except (ValueError, OSError, TypeError) as exc:
            ap.error(f'{file.name} failed validation. {exc}')
    if args.check:
        print('Validated', len(files), 'score packages')
        return
    if args.out.exists(): ap.error('Choose a new output directory')
    args.out.mkdir(parents=True,exist_ok=False)
    (args.out/'predictions').mkdir()
    shutil.copy2(__file__,args.out/'analysis_snapshot.py')
    (args.out/'execution.json').write_text(json.dumps(dict(start=datetime.now().isoformat(),variant=args.variant,
        python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__,sklearn=sklearn.__version__,
        pandas=pd.__version__,files=[x.name for x in files]),indent=2),encoding='utf8')
    for file in files: run(file,args.out)
    print('finished',datetime.now().isoformat())


if __name__ == '__main__':
    main()
