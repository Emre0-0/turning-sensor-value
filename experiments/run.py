"""Portable locked follow-up. python run.py --workers 6 (process parallelism)."""
import os
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ[k]='1'
from pathlib import Path
import argparse,hashlib,json,time,concurrent.futures
import numpy as np
from sklearn.ensemble import ExtraTreesRegressor,HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.svm import SVR
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.compose import TransformedTargetRegressor
from threadpoolctl import threadpool_limits
H=Path(__file__).resolve().parent
Z=np.load(H/'data/features.npz',allow_pickle=False)
MAN=json.loads((H/'data/feature-manifest.json').read_text());NAMES=MAN['feature_names']
META=json.loads((H/'data/cut-metadata.json').read_text());BYID={r['group']+'/'+r['cut']:r for r in META}
META=[BYID[str(i)] for i in Z['ids']]
SEEDS=[42,123,2026,7,99];FAMILIES=['ExtraTrees','Ridge','HGB','SVR'];TARGETS=['Ra','Rz','d_error']
STAGES={'settings':[],'spindle':['I4__rms'],'nc':['I4__rms','IX__rms','IZ__rms','M4__mean','MX__mean','PosX__mean','PosZ__mean','VelX__mean','VelZ__mean','eX__rms','eZ__rms','n4__mean'],'external':['FX__mean','FY__mean','FZ__mean','aX__rms','aY__rms','aZ__rms']}
STAGES['spindle_external']=STAGES['spindle']+STAGES['external'];STAGES['nc_external']=STAGES['nc']+STAGES['external']
HV=np.array([{'K0025':175.,'K0026':102.,'K0027':300.}[str(m)] for m in Z['materials']])
PHYS=1000*Z['X'][:,1]**2/(32*Z['X'][:,4])
FORBIDDEN={'d1','T_error','d0','d1_nominal','Ra','Rz','d_error','Measurement_ID','cut','timestamp'}

def estimator(family,seed):
    if family=='ExtraTrees':return ExtraTreesRegressor(n_estimators=200,min_samples_leaf=2,max_features=1.,random_state=seed,n_jobs=1)
    if family=='Ridge':return make_pipeline(StandardScaler(),Ridge(alpha=10.))
    if family=='HGB':return HistGradientBoostingRegressor(max_iter=180,max_leaf_nodes=7,min_samples_leaf=10,learning_rate=.06,l2_regularization=1.,early_stopping=False,random_state=seed)
    if family=='SVR':return TransformedTargetRegressor(regressor=make_pipeline(StandardScaler(),SVR(C=10.,epsilon=.05,gamma='scale')),transformer=StandardScaler())
    raise ValueError(family)

def inputs(variant,stage):
    x=Z['X'];base=x[:,:8];names=NAMES[:8]
    if variant.startswith('mat_'):
        base=x[:,:5];names=NAMES[:5]
        if variant in ['mat_onehot','mat_onehot_hv']:base=np.c_[base,x[:,5:8]];names=names+NAMES[5:8]
        if variant in ['mat_hv','mat_onehot_hv']:base=np.c_[base,HV];names=names+['HV1']
    elif variant in ['physics','residual']:base=np.c_[base,PHYS];names=names+['Ra_th_um']
    elif variant=='omit_feed':base=x[:,[0,2,3,4,5,6,7]];names=[NAMES[j] for j in [0,2,3,4,5,6,7]]
    elif variant=='omit_material':base=x[:,:5];names=NAMES[:5]
    elif variant=='sensor_only':base=np.empty((453,0));names=[]
    if stage=='wide':return x.copy(),list(NAMES)
    cols=[NAMES.index(n) for n in STAGES[stage]]
    names=names+STAGES[stage];assert FORBIDDEN.isdisjoint(names)
    return np.c_[base,x[:,cols]],names

def lock():
    return hashlib.sha256(b''.join((H/p).read_bytes() for p in ['run.py','PROTOCOL.txt','data/features.npz','data/cut-metadata.json','data/feature-manifest.json','data/splits.json'])).hexdigest()

def jobs():
    for s in json.loads((H/'data/splits.json').read_text()):
        sc=s['scenario']
        if sc=='edge' and s['axis']=='ap':continue
        if sc not in ['main','edge','material_all','material_common72']:continue
        variants=['physics','residual'] if sc in ['main','edge'] else ['mat_none','mat_onehot','mat_onehot_hv']
        if sc=='main':variants+=['omit_feed','omit_material','original_wide','sensor_only']
        for v in variants:
            for ti in range(3):
                if v=='residual' and ti!=0:continue
                yield dict(s,variant=v,ti=ti)

def run_one(j):
    start=time.time();v=j['variant'];ti=j['ti'];sc=j['scenario'];case=j['case']
    name=f"{sc}_{case}_{j['seed']}_{v}_{ti}.json";path=H/'jobs'/name
    digest=lock()
    if path.exists():assert json.loads(path.read_text())['lock']==digest;return name+' cached'
    a,b=np.array(j['train']),np.array(j['test']);assert not set(a)&set(b)
    if j['separation']=='recipe':assert not set(Z['groups'][a])&set(Z['groups'][b])
    else:assert not set(Z['materials'][a])&set(Z['materials'][b])
    stages=['wide'] if v=='original_wide' else (['nc','external','nc_external'] if v=='sensor_only' else (['settings','nc','external','nc_external'] if v.startswith('omit_') else list(STAGES)))
    families=['ExtraTrees'] if v=='original_wide' else FAMILIES
    truth=Z['conditions'][:,ti] if v=='sensor_only' else Z['y'][:,ti]
    offset=PHYS if v=='residual' else np.zeros(453)
    predictions={};input_names={}
    with threadpool_limits(limits=1):
        for family in families:
            predictions[family]={}
            for stage in stages:
                A,names=inputs(v,stage);input_names[stage]=names
                assert np.isfinite(A).all()
                model=estimator(family,j['seed']+j['fold']);model.fit(A[a],truth[a]-offset[a])
                p=model.predict(A[b])+offset[b];assert np.isfinite(p).all()
                predictions[family][stage]=p.tolist()
    result=dict(j,lock=digest,target=(['vc','f','ap'] if v=='sensor_only' else TARGETS)[ti],truth=truth[b].tolist(),predictions=predictions,input_names=input_names,seconds=time.time()-start)
    tmp=path.with_suffix('.partial');tmp.write_text(json.dumps(result));tmp.replace(path)
    return name+f' {time.time()-start:.1f}s'

def main():
    p=argparse.ArgumentParser();p.add_argument('--workers',type=int,default=6);p.add_argument('--design-only',action='store_true');a=p.parse_args()
    (H/'jobs').mkdir(exist_ok=True);jj=list(jobs());digest=lock()
    if a.design_only:
        (H/'design-lock.json').write_text(json.dumps({'sha256':digest,'jobs':len(jj),'seeds':SEEDS,'variants':sorted(set(j['variant'] for j in jj))},indent=2));print(len(jj),'jobs locked');return
    assert json.loads((H/'design-lock.json').read_text())['sha256']==digest
    with concurrent.futures.ProcessPoolExecutor(max_workers=a.workers) as ex:
        futures=[ex.submit(run_one,j) for j in jj]
        for n,f in enumerate(concurrent.futures.as_completed(futures)):print(n+1,'/',len(jj),f.result(),flush=True)
if __name__=='__main__':main()
