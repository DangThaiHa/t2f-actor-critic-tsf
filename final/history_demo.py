from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from .experts import fit_experts, predict_experts, NAMES
from .xai import metrics, ROOT

def run():
    parts = {k: [] for k in ('meta','test')}
    for i in (1,2):
        g=pd.read_csv(ROOT/f'data/final/ETTm{i}.csv',parse_dates=['date']).set_index('date')
        y=g[['OT','HUFL','HULL','MUFL','MULL','LUFL','LULL']].to_numpy(float)
        n=len(y); v=int(.7*n); t=int(.8*n); cut=(v+t)//2; h=30
        models,_=fit_experts(y,g.index,v,h,96,512)
        scale=max(y[:v,0].std(),1e-4)
        for k,lo,hi,step in [('meta',v,cut,15),('test',t,n,30)]:
            idx=np.arange(lo,hi-h+1,step)
            p,_=predict_experts(models,y,g.index,idx,h,96,scale)
            actual=y[idx[:,None]+np.arange(h),0].astype('float32')
            parts[k].append((p,actual,scale))
    err=np.concatenate([((p-y[:,:,None])/np.float32(s)).reshape(-1,6) for p,y,s in parts['meta']]).astype(float)
    def objective(w):
        r=err@w
        return abs(r).mean(),np.sign(r)@err/len(err)
    fit=minimize(objective,np.ones(6)/6,jac=True,method='SLSQP',bounds=[(0,1)]*6,constraints=[dict(type='eq',fun=lambda w:w.sum()-1)],options={'ftol':1e-9,'maxiter':150})
    assert fit.success,fit.message
    p=np.concatenate([a[0] for a in parts['test']]); y=np.concatenate([a[1] for a in parts['test']]); pred=p@fit.x
    with np.load(ROOT/'results/final/full/ETTm_h30/forecasts.npz') as z:
        np.testing.assert_array_equal(y,z['actual']); full=z['stacked'].astype(float)
    table=pd.DataFrame([dict(history=k,**metrics(y.astype(float),q),median_AE=np.median(abs(y-q))) for k,q in [('512',pred),('full',full)]])
    out=ROOT/'results/slide_demo'; out.mkdir(exist_ok=True)
    table.to_csv(out/'history.csv',index=False)
    np.savez_compressed(out/'history_512.npz',actual=y,prediction=pred,weights=fit.x)
    return table
if __name__=='__main__': print(run().to_string(index=False))
