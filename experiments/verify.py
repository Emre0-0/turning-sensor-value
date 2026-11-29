"""Independent alignment, leakage, split and numerical reconstruction checks."""
import json,hashlib
from pathlib import Path
import numpy as np
from sklearn.metrics import mean_absolute_error
import run as E
H=E.H
def main():
    jobs=[json.loads(p.read_text()) for p in (H/'jobs').glob('*.json')]
    expected=list(E.jobs());assert len(jobs)==len(expected)
    assert len({(j['scenario'],j['case'],j['seed'],j['variant'],j['ti']) for j in jobs})==len(expected)
    fits=0
    for j in jobs:
        assert j['lock']==E.lock();a,b=np.array(j['train']),np.array(j['test'])
        assert not set(a)&set(b)
        if j['separation']=='recipe':assert not set(E.Z['groups'][a])&set(E.Z['groups'][b])
        else:assert not set(E.Z['materials'][a])&set(E.Z['materials'][b])
        assert j['case'] not in ['ap_low','ap_high']
        truth=E.Z['conditions'][:,j['ti']] if j['variant']=='sensor_only' else E.Z['y'][:,j['ti']]
        np.testing.assert_array_equal(j['truth'],truth[b])
        for mo,stages in j['predictions'].items():
            for stage,p in stages.items():
                X,names=E.inputs(j['variant'],stage)
                assert names==j['input_names'][stage] and E.FORBIDDEN.isdisjoint(names)
                assert len(p)==len(b) and np.isfinite(p).all();fits+=1
    # Independently recompute physical feature from metadata, not cached X.
    raw=np.array([1000*r['f']**2/(32*r['re']) for r in E.META])
    np.testing.assert_allclose(raw,E.PHYS,rtol=0,atol=1e-14)
    assert np.unique(E.Z['X'][:,4]).tolist()==[.8]
    # Poison outcome/provenance records; every design matrix must be unchanged.
    before={ (v,s):E.inputs(v,s)[0] for v in sorted(set(j['variant'] for j in jobs)) for s in E.STAGES}
    for r in E.META:
        for key in E.FORBIDDEN:r[key]=-987654321
    for k,v in before.items():np.testing.assert_array_equal(v,E.inputs(*k)[0])
    # Refit representative residual and hardness/ablation models from saved splits.
    refits=[]
    selectors=[('main','residual','Ra'),('main','physics','d_error'),('main','omit_feed','Ra'),('main','omit_material','Ra'),('material_common72','mat_none','d_error'),('material_common72','mat_onehot_hv','d_error'),('edge','residual','Ra')]
    for sc,v,t in selectors:
        j=next(j for j in jobs if j['scenario']==sc and j['variant']==v and j['target']==t and j['seed']==42)
        a,b=np.array(j['train']),np.array(j['test']);offset=E.PHYS if v=='residual' else np.zeros(453)
        for mo in ['Ridge','ExtraTrees']:
            for st in ['settings','nc_external']:
                X,_=E.inputs(v,st);model=E.estimator(mo,j['seed']+j['fold']);model.fit(X[a],E.Z['y'][a,j['ti']]-offset[a]);p=model.predict(X[b])+offset[b]
                np.testing.assert_allclose(p,j['predictions'][mo][st],rtol=0,atol=1e-12);refits.append([sc,v,t,mo,st])
    # Existing HV experiment reproduced independently for all three held-out materials.
    prior=np.load(H/'data/prior-predictions.npz',allow_pickle=False)
    for mat in ['K0025','K0026','K0027']:
        s=next(s for s in json.loads((H/'data/splits.json').read_text()) if s['scenario']=='material_common72' and s['case']==mat and s['seed']==42)
        a,b=np.array(s['train']),np.array(s['test'])
        for mo in ['Ridge','ExtraTrees']:
            for st in ['settings','nc_external']:
                X,_=E.inputs('mat_hv',st);m=E.estimator(mo,s['seed']+s['fold']);m.fit(X[a],E.Z['y'][a,2]);p=m.predict(X[b])
                np.testing.assert_allclose(p,prior[f'material_common72__{mat}___d_error___{mo}___{st}'][0,b],rtol=0,atol=1e-12)
    result=dict(status='passed',jobs=len(jobs),fits=fits,refits=len(refits),old_HV_refits=12,recipe_split_disjoint=True,material_split_disjoint=True,forbidden_metadata_poisoning=True,physical_feature_independently_recomputed=True,no_depth_edges=True,materials={'K0025':{'material':'20MnCr5','HV':175},'K0026':{'material':'EN AW-6082','HV':102},'K0027':{'material':'41Cr4','HV':300}},method_hash=E.lock())
    (H/'verification.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
if __name__=='__main__':main()
