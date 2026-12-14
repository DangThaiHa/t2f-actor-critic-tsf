"""Corrected five-expert experiment; historical runs remain unchanged."""
import argparse
import json
import random
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
from . import core
from src.model import logger

ROOT = Path(__file__).resolve().parents[1]
FEATURES = ['HUFL','HULL','MUFL','MULL','LUFL','LULL']


def metrics(y, p, w):
    y, p, w = [np.asarray(x, dtype=float) for x in (y,p,w)]
    if not (y.shape == p.shape == w.shape) or not np.isfinite([y,p,w]).all():
        raise ValueError('Invalid evaluation arrays')
    e = np.abs(y-p)
    d = np.abs(y)+np.abs(p)
    r = np.divide(2*e,d,out=np.zeros_like(e),where=d>0)
    return {'MAE':float(e.mean()),'RMSE':float(np.sqrt((e**2).mean())),
            'sMAPE_ratio':float(r.mean()),'sMAPE_percent':float(100*r.mean()),
            'wsMAE':float((w*r).mean()),'abs_weighted_sMAPE':float(np.average(r,weights=np.abs(w))) if np.abs(w).sum() else None}


def load(dataset):
    frames = [pd.read_csv(ROOT/'data'/'final'/f'{dataset}{i}.csv',parse_dates=['date']).set_index('date') for i in (1,2)]
    times = frames[0].index.intersection(frames[1].index).sort_values()
    assert times.is_unique and len(set(times.to_series().diff().dropna())) == 1
    return [f.loc[times] for f in frames], times


def run(dataset, seed, epochs, rows, origins, output):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    torch.set_num_threads(2)
    frames,times = load(dataset)
    h = 2 if dataset=='ETTh' else 30
    lookback = max(32,h)
    n = len(times); test = int(.8*n); val = int(.7*n)
    start = max(0,val-rows)
    model = core.T2f(6,1,16,1,h,1 if dataset=='ETTh' else 35,['1','2'],logger=logger,epochs=epochs,batch_size=16)
    model.scaler.fit(np.concatenate([f[FEATURES].iloc[start:val].values for f in frames]))
    xs = [model.scaler.transform(f[FEATURES].values) for f in frames]
    ys = [f.OT.to_numpy() for f in frames]; ws = [f.HULL.to_numpy() for f in frames]
    mu = [y[start:val].mean() for y in ys]; sd = [max(y[start:val].std(),1e-8) for y in ys]
    before = [[p.detach().clone() for p in m.parameters()] for m in model.local_models[1:]]
    opts = [torch.optim.Adam(m.parameters(),lr=.001) for m in model.local_models[1:]]
    train = list(range(start+lookback,val-h+1,h))
    def window(s,i):
        x=xs[s][i-lookback:i]; return x*model.temporal_attention(x)[:,None]
    def experts(s,i):
        x=window(s,i)
        # VAR predicts target as first column, using only observed history.
        z=(ys[s][i-lookback:i]-mu[s])/sd[s]
        v=np.column_stack([z,x]); var=core.SimpleVAR(); var.fit(v)
        preds=[var.predict(v,h)[:,0]]
        with torch.no_grad():
            preds.extend(m(torch.tensor(x,dtype=torch.float32)).numpy().reshape(h) for m in model.local_models[1:])
        return np.asarray(preds,dtype=np.float32)
    for epoch in range(epochs):
        for s in range(2):
            for i in train:
                x=torch.tensor(window(s,i),dtype=torch.float32)
                y=torch.tensor((ys[s][i:i+h]-mu[s])/sd[s],dtype=torch.float32)
                for m,opt in zip(model.local_models[1:],opts):
                    opt.zero_grad(); loss=nn.functional.mse_loss(m(x).reshape(h),y); loss.backward(); opt.step()
    changed=[any(not torch.equal(a,b) for a,b in zip(old,m.parameters())) for old,m in zip(before,model.local_models[1:])]
    # Keep actor and critic architectures; use their continuous action as in upstream predict.
    td=model.global_model
    actor_before=[p.detach().clone() for p in td.actor.parameters()]
    buffer=core.ReplayBuffer(max_size=1000)
    def state(s,i,p): return np.concatenate([p.ravel(),xs[s][i-1]]).astype(np.float32)
    def action(st): return td.select_action(st.reshape(1,-1)).reshape(-1)
    for epoch in range(epochs):
        for s in range(2):
            for i in train:
                p=experts(s,i); st=state(s,i,p); a=action(st)
                pred=(a@p)*sd[s]+mu[s]
                m=metrics(ys[s][i:i+h],pred,ws[s][i:i+h]); reward=-.5*(m['sMAPE_percent']+m['wsMAE'])
                done=i+h+h>val
                nxt=st if done else state(s,i+h,experts(s,i+h))
                buffer.add((st,a,nxt,reward,done))
                if buffer.size>=16: td.train(buffer,iterations=1,batch_size=16)
    actor_changed=any(not torch.equal(a,b) for a,b in zip(actor_before,td.actor.parameters()))
    records=[]
    for split,lo,hi in [('val',val,test),('test',test,n)]:
        for i in np.linspace(lo,hi-h,min(origins,(hi-lo)//h),dtype=int):
            for s in range(2):
                p=experts(s,i); a=action(state(s,i,p)); pred=(a@p)*sd[s]+mu[s]
                for j in range(h): records.append((split,s+1,times[i-1],times[i+j],ys[s][i+j],ws[s][i+j],pred[j],ys[s][i-1]))
    df=pd.DataFrame(records,columns=['split','station','origin','timestamp','actual','weight','T2f_corrected','Persistence'])
    scores=[]
    for split,g in df.groupby('split'):
        for method in ['T2f_corrected','Persistence']:
            scores.append(dict(split=split,model=method,**metrics(g.actual,g[method],g.weight)))
    output.mkdir(parents=True,exist_ok=True)
    df.to_csv(output/'predictions.csv',index=False); pd.DataFrame(scores).to_csv(output/'metrics.csv',index=False)
    info=dict(dataset=dataset,seed=seed,epochs=epochs,train_rows=val-start,train_windows_per_series=len(train),origins=origins,local_changed=changed,actor_changed=actor_changed,replay_size=buffer.size,source='data/final CSV',horizon=h,train_end=str(times[val-1]),test_start=str(times[test]),torch=str(torch.__version__))
    (output/'run.json').write_text(json.dumps(info,indent=2)); print(info); print(pd.DataFrame(scores).to_string(index=False))

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--dataset',choices=['ETTh','ETTm'],default='ETTh'); p.add_argument('--seed',type=int,default=42); p.add_argument('--epochs',type=int,default=3); p.add_argument('--rows',type=int,default=128); p.add_argument('--origins',type=int,default=12); a=p.parse_args(); run(a.dataset,a.seed,a.epochs,a.rows,a.origins,ROOT/'results'/'corrected'/f'{a.dataset}_{a.seed}_{a.rows}_{a.epochs}_{a.origins}')
