import argparse
import json
import random
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from . import original
from .run import load, metrics, FEATURES, run, ROOT
from src.model import logger


def baseline(dataset, seed, epochs, rows, origins, output):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    torch.set_num_threads(2)
    frames, times = load(dataset)
    h = 2 if dataset == 'ETTh' else 30
    n = len(times); val = int(.7*n); test = int(.8*n)
    train = pd.concat([f.iloc[val-rows:val].assign(station=str(s+1)) for s,f in enumerate(frames)]).reset_index().set_index(['station','date']).sort_index()
    model = original.T2f(6,1,16,1,h,1 if dataset=='ETTh' else 35,['1','2'],logger=logger,epochs=epochs,batch_size=16,timestamp_col='date',series_id_col='station')
    model.fit(train[FEATURES],train[['OT']],train[['HULL']])
    records=[]
    for split,lo,hi in [('val',val,test),('test',test,n)]:
        for i in np.linspace(lo,hi-h,min(origins,(hi-lo)//h),dtype=int):
            history=pd.concat([f.iloc[i-max(32,h):i][FEATURES].assign(station=str(s+1)) for s,f in enumerate(frames)]).reset_index().set_index(['station','date']).sort_index()
            pred=model.predict(history).prediction
            for s,f in enumerate(frames):
                p=pred.loc[str(s+1)]; assert p.index.equals(times[i:i+h])
                for j in range(h): records.append((split,s+1,times[i-1],times[i+j],f.OT.iloc[i+j],f.HULL.iloc[i+j],p.iloc[j],f.OT.iloc[i-1]))
    df=pd.DataFrame(records,columns=['split','station','origin','timestamp','actual','weight','Zenodo','Persistence'])
    output.mkdir(parents=True,exist_ok=True); df.to_csv(output/'predictions.csv',index=False)
    pd.DataFrame([dict(split=k,model=m,**metrics(g.actual,g[m],g.weight)) for k,g in df.groupby('split') for m in ['Zenodo','Persistence']]).to_csv(output/'metrics.csv',index=False)
    (output/'run.json').write_text(json.dumps(dict(dataset=dataset,seed=seed,epochs=epochs,rows=rows,origins=origins,horizon=h,train_end=str(times[val-1]),test_start=str(times[test])),indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--dataset',choices=['ETTh','ETTm'],default='ETTh'); p.add_argument('--seed',type=int,default=42); p.add_argument('--epochs',type=int,default=3); p.add_argument('--rows',type=int,default=128); p.add_argument('--origins',type=int,default=12); a=p.parse_args()
    folder=ROOT/'results'/'step23'/f'{a.dataset}_{a.seed}_{a.rows}_{a.epochs}_{a.origins}'
    baseline(a.dataset,a.seed,a.epochs,a.rows,a.origins,folder/'original')
    run(a.dataset,a.seed,a.epochs,a.rows,a.origins,folder/'corrected')
    x=pd.read_csv(folder/'original/predictions.csv'); y=pd.read_csv(folder/'corrected/predictions.csv'); keys=['split','station','origin','timestamp','actual','weight']; assert x[keys].equals(y[keys])
    scores=pd.concat([pd.read_csv(folder/m/'metrics.csv') for m in ['original','corrected']]); scores.to_csv(folder/'comparison.csv',index=False); print(scores.to_string(index=False))
