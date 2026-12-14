"""Step 4: controlled comparisons on identical rolling origins."""
import argparse
from pathlib import Path
import pandas as pd
import numpy as np
from .run import ROOT, metrics
from . import run as base
from src.model import RidgeVAR


def experiment(dataset, seeds, rows, epochs, origins):
    out = ROOT/'results'/'step4'/dataset
    out.mkdir(parents=True, exist_ok=True)
    scores=[]
    original_var=base.core.SimpleVAR
    for seed in seeds:
        for name, cls in [('corrected',original_var),('ridge',RidgeVAR)]:
            base.core.SimpleVAR=cls
            folder=out/str(seed)/name
            try:
                base.run(dataset,seed,epochs,rows,origins,folder)
            finally:
                base.core.SimpleVAR=original_var
            df=pd.read_csv(folder/'predictions.csv')
            val=df[df.split=='val']; test=df[df.split=='test'].copy()
            alpha=min(np.linspace(0,1,21),key=lambda a: np.abs(val.actual-a*val.T2f_corrected-(1-a)*val.Persistence).mean())
            test['calibrated']=alpha*test.T2f_corrected+(1-alpha)*test.Persistence
            for method in ['T2f_corrected','Persistence','calibrated']:
                scores.append(dict(seed=seed,variant=name,model=method,alpha=alpha,**metrics(test.actual,test[method],test.weight)))
            test.to_csv(folder/'test_calibrated.csv',index=False)
            pd.DataFrame(scores).to_csv(out/'scores.csv',index=False)
    print(pd.DataFrame(scores).groupby(['variant','model'])[['MAE','RMSE','sMAPE_percent','wsMAE']].mean())

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--dataset',choices=['ETTh','ETTm'],required=True); p.add_argument('--seeds',nargs='+',type=int,default=[42,43,44]); p.add_argument('--rows',type=int,default=512); p.add_argument('--epochs',type=int,default=5); p.add_argument('--origins',type=int,default=48); a=p.parse_args(); experiment(a.dataset,a.seeds,a.rows,a.epochs,a.origins)
