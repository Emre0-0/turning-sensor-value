"""Frozen second-data sensitivity; no transfer of a Hannover-trained model."""
import os
os.environ.setdefault('OMP_NUM_THREADS','1')
from pathlib import Path
import argparse,hashlib,json,re,time
import numpy as np
from scipy import stats
from sklearn.model_selection import GroupKFold
from sklearn.metrics import r2_score
from threadpoolctl import threadpool_limits
from data import ROOT
from run_study import estimator,choices

SEEDS=[42,123,2026]
TARGETS=['Ra','Rz']
FEATURES={'settings':np.arange(3),'force':np.arange(33),
          'acceleration':np.r_[np.arange(3),np.arange(33,63)],'external':np.arange(63)}

def method_hash():
    files=['EXTERNAL_REPLICATION_PROTOCOL.txt','src/external_replication.py','src/run_study.py','src/data.py']
    return hashlib.sha256(b''.join((ROOT/f).read_bytes() for f in files)).hexdigest()

def stats10(x):
    sd=float(x.std())
    return [float(x.mean()),sd,float(np.sqrt(np.mean(x*x))),float(np.median(x)),
            float(np.percentile(x,75)-np.percentile(x,25)),float(np.percentile(np.abs(x),95)),
            float(np.ptp(x)),float(stats.skew(x)) if sd>1e-12 else 0.,
            float(stats.kurtosis(x)) if sd>1e-12 else 0.,float(np.sqrt(np.mean(np.diff(x)**2)))]

def extract(raw):
    inventory=json.loads((ROOT/'data/external-inventory.json').read_text())
    rows=[];targets=[];ids=[];audit=[]
    records={folder:{r['filename'][2:-4]:r for r in files} for folder,files in inventory.items()}
    assert all(set(r)==set(records['Roughness']) for r in records.values())
    for number,key in enumerate(sorted(records['Roughness'])):
        rpm,feed,depth=map(float,key.split('_'))
        row=[rpm,feed,depth];rec={'id':key,'files':{},'label_points':3}
        for folder,expected_headers in [('Dynamometer',['Time','Fx','Fy','Fz','Mx','My','Mz']),
                                        ('Accelerometer',['Time','Acc_X','Acc_Y','Acc_Z']),
                                        ('Roughness',['Ra','Rq','Rz'])]:
            record=records[folder][key];path=raw/folder/record['filename']
            with path.open('rb') as stream:digest=hashlib.file_digest(stream,'sha256').hexdigest()
            assert digest==record['content_details']['sha256_hash']
            with path.open(encoding='utf-8-sig') as stream:header=stream.readline().strip().split(',')
            assert header==expected_headers,(path,header)
            if folder=='Roughness':
                values=np.loadtxt(path,delimiter=',',skiprows=1)
                assert values.shape==(3,3) and np.isfinite(values).all() and np.all(values>0)
                targets.append(values[:,[0,2]].mean(axis=0))
                rec['measurement_point_sd_um']=values[:,[0,2]].std(axis=0,ddof=1).tolist()
                continue
            values=np.loadtxt(path,delimiter=',',skiprows=1,usecols=(0,1,2,3))
            assert values.ndim==2 and values.shape[1]==4 and len(values)>100
            assert np.isfinite(values).all()
            delta=np.diff(values[:,0]);assert np.all(delta>0)
            # A few exported timestamps have microsecond rounding jitter.
            # These are time-domain summaries; do not interpolate or silently
            # discard samples to force a perfectly uniform clock.
            np.testing.assert_allclose(np.median(delta),1e-4,rtol=0,atol=2e-8)
            factor=9.80665 if folder=='Accelerometer' else 1.
            for axis in range(1,4):row.extend(stats10(values[:,axis]*factor))
            rec['files'][folder]={'sha256':digest,'samples':len(values),'first_time':float(values[0,0]),
                                  'last_time':float(values[-1,0]),'native_units':'g' if factor!=1 else 'N',
                                  'max_timestamp_step_deviation_s':float(np.max(np.abs(delta-1e-4))),
                                  'timestamp_step_deviations_over_20ns':int(np.sum(np.abs(delta-1e-4)>2e-8)),
                                  'feature_units':'m/s^2' if factor!=1 else 'N'}
        rows.append(row);ids.append(key);audit.append(rec)
        print('External features',number+1,'/27',key,flush=True)
    X,y=np.asarray(rows),np.asarray(targets)
    assert X.shape==(27,63) and y.shape==(27,2)
    np.savez_compressed(ROOT/'data/external-features.npz',X=X,y=y,ids=np.asarray(ids))
    (ROOT/'results/external-feature-audit.json').write_text(json.dumps(audit,indent=2))
    return X,y,np.asarray(ids)

def fit_all(X,y,ids):
    out=ROOT/'results/external-jobs';out.mkdir(exist_ok=True)
    lock=method_hash();lockfile=ROOT/'results/external-method-lock.json'
    if lockfile.exists():assert json.loads(lockfile.read_text())['sha256']==lock
    else:lockfile.write_text(json.dumps({'sha256':lock},indent=2))
    with threadpool_limits(limits=1):
        for seed in SEEDS:
            for fold,(train,test) in enumerate(GroupKFold(5,shuffle=True,random_state=seed).split(X,groups=np.arange(27))):
                inner=[(train[a],train[b]) for a,b in GroupKFold(3,shuffle=True,random_state=seed+fold+914).split(train,groups=train)]
                assert min(len(a) for a,b in inner)>=12
                for ti,target in enumerate(TARGETS):
                    path=out/f'{seed}_{fold}_{target}.json'
                    if path.exists():assert json.loads(path.read_text())['method_hash']==lock;continue
                    scores={};prediction={}
                    for method,col in FEATURES.items():
                        errors=[];folds=[]
                        for j,(a,b) in enumerate(inner):
                            model=estimator(seed+fold+j);model.fit(X[a][:,col],y[a,ti])
                            e=np.abs(model.predict(X[b][:,col])-y[b,ti]);errors.extend(e.tolist());folds.append(float(e.mean()))
                        scores[method]={'MAE':float(np.mean(errors)),'fold_MAE':folds,
                                        'fold_SE_heuristic':float(np.std(folds,ddof=1)/np.sqrt(3))}
                        model=estimator(seed+fold);model.fit(X[train][:,col],y[train,ti])
                        prediction[method]=model.predict(X[test][:,col]).tolist()
                    record={'method_hash':lock,'seed':seed,'fold':fold,'target':target,
                            'train':train.tolist(),'test':test.tolist(),'truth':y[test,ti].tolist(),
                            'inner':[{'train':a.tolist(),'test':b.tolist()} for a,b in inner],
                            'scores':scores,'selection':choices(scores),'predictions':prediction,'fits':16}
                    tmp=path.with_suffix('.partial');tmp.write_text(json.dumps(record,indent=2));tmp.replace(path)
                    print('External fit',seed,fold,target,flush=True)

def summarize(X,y,ids):
    jobs=[json.loads(p.read_text()) for p in (ROOT/'results/external-jobs').glob('*.json')]
    assert len(jobs)==30
    names=list(FEATURES)+['minimum_error','budget_rule']
    pred={(t,m):np.full((3,27),np.nan) for t in TARGETS for m in names}
    cover={k:np.zeros((3,27),int) for k in pred}
    for j in jobs:
        assert j['method_hash']==method_hash()
        assert j['selection']==choices(j['scores'])
        a,b=np.asarray(j['train']),np.asarray(j['test']);ri=SEEDS.index(j['seed'])
        assert set(a).isdisjoint(b);np.testing.assert_array_equal(j['truth'],y[b,TARGETS.index(j['target'])])
        for method in names:
            chosen=j['selection'][method] if method in ['minimum_error','budget_rule'] else method
            pred[j['target'],method][ri,b]=j['predictions'][chosen];cover[j['target'],method][ri,b]+=1
    assert all(np.all(c==1) for c in cover.values())
    weights=np.random.default_rng(1931).multinomial(27,[1/27]*27,size=5000)/27
    metrics=[];effects=[]
    for (target,method),p in pred.items():
        assert np.isfinite(p).all()
        yy=y[:,TARGETS.index(target)];e=p-yy
        metrics.append({'target':target,'method':method,'MAE':float(np.abs(e).mean()),
                        'RMSE':float(np.sqrt((e*e).mean())),'R2':float(r2_score(np.tile(yy,3),p.ravel())),
                        'MAE_by_seed':{str(s):float(np.abs(e[i]).mean()) for i,s in enumerate(SEEDS)}})
        if method=='settings':continue
        base=pred[target,'settings'];gain=(np.abs(base-yy)-np.abs(e)).mean(axis=0)
        effects.append({'target':target,'method':method,'MAE_gain_um':float(gain.mean()),
                        'MAE_gain_percent':float(100*gain.mean()/np.abs(base-yy).mean()),
                        'experiment_conditional_CI95_um':np.quantile(weights@gain,[.025,.975]).tolist()})
    summary={'experiments':27,'metrology_points_per_experiment':3,'targets':TARGETS,
             'jobs':30,'unique_planned_fits':480,'metrics':metrics,'paired_effects':effects,
             'method_hash':method_hash(),'independently_collected_data':True,
             'hannover_trained_model_transfer_validation':False,
             'scope':'Independent-dataset procedure replication with different available controls and time-domain-only features; not material-shift or diameter validation',
             'selection_records':[{'seed':j['seed'],'fold':j['fold'],'target':j['target'],'selection':j['selection'],'test_n':len(j['test'])} for j in jobs]}
    (ROOT/'results/external-summary.json').write_text(json.dumps(summary,indent=2))
    np.savez_compressed(ROOT/'results/external-oof-predictions.npz',y=y,ids=ids,**{'__'.join(k):v for k,v in pred.items()})
    print(json.dumps(summary,indent=2),flush=True)

def main():
    p=argparse.ArgumentParser();p.add_argument('--raw',type=Path);p.add_argument('--extract-only',action='store_true');args=p.parse_args()
    cache=ROOT/'data/external-features.npz'
    if cache.exists():
        z=np.load(cache,allow_pickle=False);X,y,ids=z['X'],z['y'],z['ids']
    else:
        if args.raw is None:p.error('--raw required for first extraction')
        X,y,ids=extract(args.raw)
    if not args.extract_only:fit_all(X,y,ids);summarize(X,y,ids)

if __name__=='__main__':main()
