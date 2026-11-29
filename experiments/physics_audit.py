"""Paired uncertainty for changes in the settings-only physical baseline."""
import csv,json
import numpy as np
from threadpoolctl import threadpool_limits
import run as E
H=E.H;R=json.loads((H/'results.json').read_text());P=np.load(H/'predictions.npz',allow_pickle=False)
rows=[]
with threadpool_limits(limits=1):
    for si,sc in enumerate(['main','edge__vc_low','edge__vc_high','edge__f_low','edge__f_high']):
        orig=[r for r in R['metrics'] if r['scope']==sc and r['target']=='Ra' and r['variant']=='original' and r['stage']=='settings'];b=min(orig,key=lambda r:r['MAE'])
        base=P['___'.join([sc,'Ra','original',b['model'],'settings'])];ix=np.flatnonzero(np.isfinite(base[0]));y=E.Z['y'][ix,0]
        groups=E.Z['groups'][ix];u=np.unique(groups);counts=np.array([(groups==g).sum() for g in u]);draw=np.random.default_rng(6173+si).multinomial(len(u),[1/len(u)]*len(u),10000);den=draw@counts
        for v in ['physics','residual']:
            for model in E.FAMILIES:
                p=P['___'.join([sc,'Ra',v,model,'settings'])];diff=(np.abs(base[:,ix]-y)-np.abs(p[:,ix]-y)).mean(0);sums=np.array([diff[groups==g].sum() for g in u]);ci=np.quantile((draw@sums)/den,[.025,.975])
                rows.append(dict(scope=sc,variant=v,model=model,reference_model=b['model'],reference_MAE_um=b['MAE'],model_MAE_um=float(np.abs(p[:,ix]-y).mean()),gain_um=float(diff.mean()),CI95_low_um=float(ci[0]),CI95_high_um=float(ci[1]),recipes=len(u),reference='retrospective_best_original_settings'))
with (H/'fiziksel-temel-karsilastirmasi.csv').open('w',encoding='utf-8-sig',newline='') as f:
    w=csv.DictWriter(f,list(rows[0]));w.writeheader();w.writerows(rows)
print(json.dumps([r for r in rows if r['scope']=='edge__f_high' and r['variant']=='residual' and r['model']=='ExtraTrees'],indent=2))
