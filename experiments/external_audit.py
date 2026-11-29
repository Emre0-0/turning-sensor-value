"""Recompute paired external-data comparisons against settings and median."""
import json,csv
import numpy as np
from sklearn.metrics import r2_score
from pathlib import Path
H=Path(__file__).resolve().parent
z=np.load(H/'data/external-oof-predictions.npz',allow_pickle=False)
n=np.load(H/'data/naive-reference-predictions.npz',allow_pickle=False)
weights=np.random.default_rng(1931).multinomial(27,[1/27]*27,size=10000)/27
rows=[];pred={}
for ti,t in enumerate(['Ra','Rz']):
    yy=z['y'][:,ti]
    methods={k.split('__')[1]:z[k] for k in z.files if k.startswith(t+'__')}
    methods['training_median']=n[f'Inconel__unseen_recipe__{t}__median']
    methods['training_mean']=n[f'Inconel__unseen_recipe__{t}__mean']
    for name,p in methods.items():
        e=np.abs(p-yy)
        for ref in ['settings','training_median']:
            gain=(np.abs(methods[ref]-yy)-e).mean(0);ci=np.quantile(weights@gain,[.025,.975])
            rows.append(dict(target=t,method=name,MAE_um=float(e.mean()),R2=float(r2_score(np.tile(yy,3),p.ravel())),reference=ref,reference_MAE_um=float(np.abs(methods[ref]-yy).mean()),gain_um=float(gain.mean()),CI95_low_um=float(ci[0]),CI95_high_um=float(ci[1]),experiments=27,seeds=3,resamples=10000))
with (H/'ikinci-veri-denetimi.csv').open('w',encoding='utf-8-sig',newline='') as f:
    w=csv.DictWriter(f,list(rows[0]));w.writeheader();w.writerows(rows)
print(json.dumps([r for r in rows if r['target']=='Ra' and r['method']=='acceleration'],indent=2))
