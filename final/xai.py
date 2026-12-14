from pathlib import Path
import json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def metrics(y, p):
    e = np.abs(y-p)
    d = np.abs(y)+np.abs(p)
    return dict(MAE=e.mean(), RMSE=np.sqrt((e**2).mean()), sMAPE_percent=100*np.divide(2*e,d,out=np.zeros_like(e),where=d>0).mean())


def explain(h, repeats=30):
    folder = ROOT / f'results/final/full/ETTm_h{h}'
    weights = json.loads((folder/'selection.json').read_text())['weights']
    names = list(weights)
    w = np.array(list(weights.values()))
    with np.load(folder/'forecasts.npz') as z:
        p = np.stack([z[n] for n in names],axis=-1).astype(float)
        y, series, origin = z['actual'].astype(float), z['series'], z['origin']
        saved = z['stacked']
    pred = p @ w
    np.testing.assert_allclose(pred,saved,atol=1e-5,rtol=1e-6)
    b = p[:,:,names.index('last')]
    phi = (p-b[:,:,None])*w
    np.testing.assert_allclose(b+phi.sum(-1),pred,atol=1e-12)
    groups = [np.flatnonzero(series==s) for s in np.unique(series)]
    base = metrics(y,pred)['MAE']
    importance = []
    for i in range(len(names)):
        rng = np.random.default_rng(42)
        changes = []
        for _ in range(repeats):
            shifted = p[:,:,i].copy()
            for g in groups:
                shifted[g] = np.roll(shifted[g],rng.integers(1,len(g)),axis=0)
            changes.append(metrics(y,pred+w[i]*(shifted-p[:,:,i]))['MAE']-base)
        importance.append((np.mean(changes),np.std(changes, ddof=1)))
    keep = w>1e-12
    reduced = p[:,:,keep] @ (w[keep]/w[keep].sum())
    table = pd.DataFrame(dict(model=names,weight_percent=100*w,shapley_abs=abs(phi).mean((0,1)),PFI_mean=[v[0] for v in importance],PFI_sd=[v[1] for v in importance],kept=keep))
    scores = pd.DataFrame([dict(method='full',members=len(w),**metrics(y,pred)),dict(method='pruned',members=int(keep.sum()),**metrics(y,reduced))])
    example = pd.DataFrame(dict(model=names,forecast=p[0,-1],weight_percent=100*w,shapley=phi[0,-1]))
    out = ROOT/'results/xai'/f'ETTm_h{h}'
    out.mkdir(parents=True,exist_ok=True)
    for name,frame in [('importance',table),('scores',scores),('example',example)]:
        frame.to_csv(out/f'{name}.csv',index=False)
    print(f'ETTm H{h}: {len(y)} windows, {y.size} points; max pruning difference {abs(pred-reduced).max():.3g}')
    print(table.round(4).to_string(index=False)); print(scores.round(4).to_string(index=False))
    print(f'Example: {series[0]}, {origin[0]}, baseline={b[0,-1]:.3f}, forecast={pred[0,-1]:.3f}')
    return table,scores,example

if __name__=='__main__':
    for h in (30,96):
        explain(h)
