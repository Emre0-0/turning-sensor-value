"""Finite, resumable benchmark. All acquisition choices use outer-training data."""
import os
os.environ.setdefault('OMP_NUM_THREADS','1')
os.environ.setdefault('MKL_NUM_THREADS','1')
from pathlib import Path
import argparse,hashlib,json,time,platform
import numpy as np
import sklearn
from sklearn.ensemble import ExtraTreesRegressor
from threadpoolctl import threadpool_limits
from data import ROOT,TARGETS,SENSOR_INDICES,complexity,columns,load
from splits import PROTOCOLS,SEEDS,make_splits,exposure

def method_hash():
    names=['EXPERIMENT_PROTOCOL.txt','src/data.py','src/splits.py','src/run_study.py']
    return hashlib.sha256(b''.join((ROOT/n).read_bytes() for n in names)).hexdigest()

def estimator(seed):
    return ExtraTreesRegressor(n_estimators=200,min_samples_leaf=2,max_features=1.,n_jobs=1,random_state=seed)

def choices(scores):
    names=list(scores)
    best=min(names,key=lambda name:(scores[name]['MAE'],complexity(name)))
    threshold=scores[best]['MAE']+scores[best]['fold_SE_heuristic']
    allowed=[n for n in names if scores[n]['MAE']<=threshold+1e-12]
    budget=min(allowed,key=lambda n:(complexity(n)[:2],scores[n]['MAE'],n))
    return {'minimum_error':best,'budget_rule':budget,'threshold':threshold,'eligible':allowed}

def run_case(d, protocol, seed, fold, target_index, split):
    train,test=split['train'],split['test']
    inner=[] if protocol=='purged_block' else make_splits(d,train,protocol,seed+fold+914,3)
    assert all(set(s['train']).union(s['test']).isdisjoint(test) for s in inner)
    scores={};prediction={}
    y=d['y'][:,target_index]
    with threadpool_limits(limits=1):
        for name in SENSOR_INDICES:
            col=columns(name);errors=[];fold_mae=[]
            for fi,s in enumerate(inner):
                model=estimator(seed+fold+fi)
                model.fit(d['X'][s['train']][:,col],y[s['train']])
                err=np.abs(model.predict(d['X'][s['test']][:,col])-y[s['test']])
                errors.extend(err.tolist());fold_mae.append(float(err.mean()))
            if inner:
                scores[name]={'MAE':float(np.mean(errors)),'fold_MAE':fold_mae,
                              'fold_SE_heuristic':float(np.std(fold_mae,ddof=1)/np.sqrt(3))}
            model=estimator(seed+fold)
            model.fit(d['X'][train][:,col],y[train])
            pred=model.predict(d['X'][test][:,col])
            assert np.isfinite(pred).all()
            prediction[name]=pred.tolist()
    return {'protocol':protocol,'seed':seed,'fold':fold,'target':TARGETS[target_index],
            'train_indices':train.tolist(),'test_indices':test.tolist(),
            'purged_indices':split['purged'].tolist(),'exposure':exposure(d,split),
            'inner_splits':[{k:v.tolist() for k,v in s.items()} for s in inner],
            'inner_scores':scores,'selection':choices(scores) if inner else None,'predictions':prediction,
            'selection_unavailable_reason':'Purged inner splits fail prespecified sample/material feasibility' if not inner else None,
            'truth':y[test].tolist(),'fits':len(SENSOR_INDICES)*(len(inner)+1)}

def cases(d):
    for protocol in PROTOCOLS:
        for seed in SEEDS:
            for fold,split in enumerate(make_splits(d,np.arange(453),protocol,seed,5)):
                for ti,target in enumerate(TARGETS):yield protocol,seed,fold,ti,target,split

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--validate-splits',action='store_true')
    parser.add_argument('--worker-index',type=int,default=0)
    parser.add_argument('--workers',type=int,default=1)
    args=parser.parse_args()
    d=load();all_cases=list(cases(d));assert len(all_cases)==180
    assert 0<=args.worker_index<args.workers
    audit=[]
    for protocol,seed,fold,ti,target,split in all_cases:
        inner=[] if protocol=='purged_block' else make_splits(d,split['train'],protocol,seed+fold+914,3)
        audit.append({'protocol':protocol,'seed':seed,'fold':fold,'target':target,
                      **exposure(d,split),'inner_train_n':[len(s['train']) for s in inner]})
    out=ROOT/'results';out.mkdir(exist_ok=True)
    if args.validate_splits:
        (out/'split-design-audit.json').write_text(json.dumps({'blocks':d['block_audit'],'cases':audit},indent=2),encoding='utf-8')
        for p in PROTOCOLS:
            rows=[r for r in audit if r['protocol']==p]
            print(p,'train',min(r['train_n'] for r in rows),max(r['train_n'] for r in rows),
                  'inner_train_min',min((n for r in rows for n in r['inner_train_n']),default=None),flush=True)
        return
    lock=method_hash();folder=out/'jobs';folder.mkdir(exist_ok=True)
    lockfile=out/'method-lock.json'
    if lockfile.exists():assert json.loads(lockfile.read_text())['sha256']==lock
    else:
        lockfile.write_text(json.dumps({'sha256':lock,'python':platform.python_version(),
                                       'sklearn':sklearn.__version__,'numpy':np.__version__},indent=2))
    begun=time.time()
    for number,case in enumerate(all_cases):
        if number%args.workers!=args.worker_index:continue
        protocol,seed,fold,ti,target,split=case
        path=folder/f'{protocol}_{seed}_{fold}_{target}.json'
        if path.exists():
            assert json.loads(path.read_text())['method_hash']==lock
            continue
        record=run_case(d,protocol,seed,fold,ti,split)
        record['method_hash']=lock
        temp=path.with_suffix(f'.worker{args.worker_index}.partial')
        temp.write_text(json.dumps(record,indent=2),encoding='utf-8');temp.replace(path)
        print(f'Worker {args.worker_index}: case {number+1}/180 {path.stem}; elapsed {(time.time()-begun)/60:.1f} min',flush=True)
    print('WORKER COMPLETE',args.worker_index,flush=True)

if __name__=='__main__':main()
