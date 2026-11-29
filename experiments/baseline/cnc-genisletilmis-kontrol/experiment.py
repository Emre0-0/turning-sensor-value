"""Fixed feature ladder, control estimators and prespecified deployment splits."""
import os
os.environ.setdefault('OMP_NUM_THREADS','1')
os.environ.setdefault('MKL_NUM_THREADS','1')
from pathlib import Path
import argparse,hashlib,json,time
import numpy as np
from sklearn.ensemble import ExtraTreesRegressor,HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.svm import SVR
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.compose import TransformedTargetRegressor
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits

HERE=Path(__file__).resolve().parent;PUB=HERE.parent/'cnc-publication'
Z=np.load(PUB/'data/features.npz',allow_pickle=False)
MAN=json.loads((PUB/'data/feature-manifest.json').read_text())
META_RECORDS=json.loads((PUB/'data/cut-metadata.json').read_text())
BY_ID={r['group']+'/'+r['cut']:r for r in META_RECORDS}
META=[BY_ID[str(i)] for i in Z['ids']]
NAMES=MAN['feature_names'];MATERIALS=['K0025','K0026','K0027']
PREKEYS=['vc','f','ap','d0_nominal','re'];TARGETS=['Ra','Rz','d_error']
SEEDS=[42,123,2026,7,99];FAMILIES=['ExtraTrees','Ridge','HGB','SVR']
FEATURES={
 'settings':[],
 'spindle':['I4__rms'],
 'nc':['I4__rms','IX__rms','IZ__rms','M4__mean','MX__mean','PosX__mean',
       'PosZ__mean','VelX__mean','VelZ__mean','eX__rms','eZ__rms','n4__mean'],
 'external':['FX__mean','FY__mean','FZ__mean','aX__rms','aY__rms','aZ__rms']}
FEATURES['spindle_external']=FEATURES['spindle']+FEATURES['external']
FEATURES['nc_external']=FEATURES['nc']+FEATURES['external']
FORBIDDEN={'d1','d0','d1_nominal','T_error','T_length','Ra','Rz','d_error','Measurement_ID','cut','timestamp'}

def matrices(protocol,metadata=None):
    rows=META if metadata is None else metadata
    known=np.array([[r[k] for k in PREKEYS] for r in rows],dtype=float)
    np.testing.assert_array_equal(known,Z['X'][:,:5])
    material_test=protocol.startswith('material')
    if material_test:
        base=np.c_[known,[{'K0025':175.,'K0026':102.,'K0027':300.}[m] for m in Z['materials']]]
        base_names=PREKEYS+['HV1']
    else:
        base=np.c_[known,Z['X'][:,5:8]];base_names=NAMES[:8]
    arrays={};names={}
    for stage,sensors in FEATURES.items():
        names[stage]=base_names+sensors
        assert FORBIDDEN.isdisjoint(names[stage])
        assert len(sensors)==len(set(sensors))
        arrays[stage]=np.c_[base,Z['X'][:,[NAMES.index(n) for n in sensors]]]
        assert np.isfinite(arrays[stage]).all()
    return arrays,names

def estimator(family,seed):
    if family=='ExtraTrees':return ExtraTreesRegressor(n_estimators=200,min_samples_leaf=2,max_features=1.,random_state=seed,n_jobs=1)
    if family=='Ridge':return make_pipeline(StandardScaler(),Ridge(alpha=10.))
    if family=='HGB':return HistGradientBoostingRegressor(max_iter=180,max_leaf_nodes=7,min_samples_leaf=10,learning_rate=.06,l2_regularization=1.,early_stopping=False,random_state=seed)
    if family=='SVR':return TransformedTargetRegressor(regressor=make_pipeline(StandardScaler(),SVR(C=10.,epsilon=.05,gamma='scale')),transformer=StandardScaler())
    raise ValueError(family)

def definitions():
    groups=Z['groups'];all_ids=np.arange(453)
    common=sorted(g for g in np.unique(groups) if len(set(Z['materials'][groups==g]))==3)
    common_ids=all_ids[np.isin(groups,common)];assert len(common)==72 and len(common_ids)==374
    grid=all_ids[np.bincount(groups)[groups]>1];off=np.setdiff1d(all_ids,grid)
    assert len(grid)==378 and len(off)==75
    for seed in SEEDS:
        for fold,(train,test) in enumerate(GroupKFold(5,shuffle=True,random_state=seed).split(all_ids,groups=groups)):
            yield {'scenario':'main','case':str(fold),'seed':seed,'fold':fold,'train':train,'test':test,'separation':'recipe'}
        yield {'scenario':'offgrid75','case':'offgrid75','seed':seed,'fold':0,'train':grid,'test':off,'separation':'recipe'}
        for scenario,ids in [('material_all',all_ids),('material_common72',common_ids)]:
            for mi,material in enumerate(MATERIALS):
                test=ids[Z['materials'][ids]==material];train=ids[Z['materials'][ids]!=material]
                yield {'scenario':scenario,'case':material,'seed':seed,'fold':mi,'train':train,'test':test,'separation':'material'}
        for axis,parameter in enumerate(['vc','f','ap']):
            levels=np.unique(Z['conditions'][grid,axis])
            for side,level in [('low',levels[0]),('high',levels[-1])]:
                test=grid[Z['conditions'][grid,axis]==level];train=np.setdiff1d(grid,test)
                values=Z['conditions'][train,axis]
                assert (level<values.min()) if side=='low' else (level>values.max())
                yield {'scenario':'edge','case':parameter+'_'+side,'seed':seed,'fold':axis*2+(side=='high'),
                       'train':train,'test':test,'separation':'recipe','axis':parameter,
                       'test_value':float(level),'train_axis_range':[float(values.min()),float(values.max())]}

def method_hash():
    files=[HERE/'experiment.py',HERE/'protokol.txt',PUB/'data/features.npz',PUB/'data/cut-metadata.json',PUB/'data/feature-manifest.json']
    return hashlib.sha256(b''.join(p.read_bytes() for p in files)).hexdigest()

def run_case(spec,target_index):
    train,test=spec['train'],spec['test'];arrays,names=matrices(spec['scenario'])
    assert set(train).isdisjoint(test)
    if spec['separation']=='recipe':assert set(Z['groups'][train]).isdisjoint(Z['groups'][test])
    else:assert set(Z['materials'][train]).isdisjoint(Z['materials'][test])
    pred={}
    with threadpool_limits(limits=1):
        for family in FAMILIES:
            pred[family]={}
            for stage,A in arrays.items():
                model=estimator(family,int(spec['seed']+spec['fold']))
                model.fit(A[train],Z['y'][train,target_index])
                p=model.predict(A[test]);assert np.isfinite(p).all()
                pred[family][stage]=p.tolist()
    record={k:(v.tolist() if isinstance(v,np.ndarray) else v) for k,v in spec.items()}
    record.update({'target':TARGETS[target_index],'truth':Z['y'][test,target_index].tolist(),
                   'predictions':pred,'input_names':names,'feature_counts':{k:a.shape[1] for k,a in arrays.items()},
                   'test_recipe_count':len(np.unique(Z['groups'][test])),'train_n':len(train),'test_n':len(test)})
    return record

def main():
    p=argparse.ArgumentParser();p.add_argument('--worker',type=int,default=0);p.add_argument('--workers',type=int,default=1);p.add_argument('--design-only',action='store_true');args=p.parse_args()
    specs=list(definitions());assert len(specs)==90
    assert 0<=args.worker<args.workers
    lock=method_hash();folder=HERE/'jobs';folder.mkdir(exist_ok=True)
    if args.design_only:
        manifest=[]
        for s in specs:
            r={k:(v.tolist() if isinstance(v,np.ndarray) else v) for k,v in s.items()}
            r['train_n']=len(s['train']);r['test_n']=len(s['test']);r['test_recipe_count']=len(np.unique(Z['groups'][s['test']]))
            manifest.append(r)
        (HERE/'split-manifest.json').write_text(json.dumps(manifest,indent=2))
        (HERE/'method-lock.json').write_text(json.dumps({'sha256':lock,'seeds':SEEDS,'features':FEATURES,'regular_input_names':matrices('main')[1],'material_input_names':matrices('material_common72')[1]},indent=2))
        print('Locked 90 splits /270 target jobs /6480 fixed fits')
        for s in manifest:
            if s['seed']==42 and s['scenario']=='edge':print(s['case'],s['train_n'],s['test_n'],s['test_recipe_count'])
        return
    assert json.loads((HERE/'method-lock.json').read_text())['sha256']==lock
    begun=time.time()
    for number,(spec,ti) in enumerate((s,ti) for s in specs for ti in range(3)):
        if number%args.workers!=args.worker:continue
        path=folder/f"{spec['scenario']}_{spec['case']}_{spec['seed']}_{TARGETS[ti]}.json"
        if path.exists():assert json.loads(path.read_text())['method_hash']==lock;continue
        record=run_case(spec,ti);record['method_hash']=lock
        temp=path.with_suffix(f'.worker{args.worker}.partial');temp.write_text(json.dumps(record,indent=2));temp.replace(path)
        print(f"Worker{args.worker} {number+1}/270 {path.stem} {(time.time()-begun)/60:.1f}min",flush=True)
    print('COMPLETE',args.worker,flush=True)

if __name__=='__main__':main()
