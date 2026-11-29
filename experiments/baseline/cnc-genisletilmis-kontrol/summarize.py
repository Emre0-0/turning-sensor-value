"""Cut-paired, recipe-clustered bootstrap with explicit seed sensitivity."""
import csv,json
import numpy as np
from sklearn.metrics import r2_score
from threadpoolctl import threadpool_limits
import experiment as E

def bundle_name(job):
    return 'main' if job['scenario']=='main' else job['scenario']+'__'+job['case']

def dump_csv(name,rows):
    with (E.HERE/name).open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)

def build():
    jobs=[json.loads(p.read_text()) for p in sorted((E.HERE/'jobs').glob('*.json'))]
    assert len(jobs)==270,len(jobs)
    pred={};coverage={};test_ids={}
    for job in jobs:
        assert job['method_hash']==E.method_hash()
        bundle=bundle_name(job);test=np.asarray(job['test']);ri=E.SEEDS.index(job['seed'])
        test_ids.setdefault(bundle,set()).update(test.tolist())
        np.testing.assert_array_equal(job['truth'],E.Z['y'][test,E.TARGETS.index(job['target'])])
        for family,stages in job['predictions'].items():
            for stage,p in stages.items():
                key=(bundle,job['target'],family,stage)
                if key not in pred:pred[key]=np.full((5,453),np.nan);coverage[key]=np.zeros((5,453),int)
                assert not coverage[key][ri,test].any()
                pred[key][ri,test]=p;coverage[key][ri,test]+=1
    for key,p in pred.items():
        ix=sorted(test_ids[key[0]])
        assert np.all(coverage[key][:,ix]==1) and np.isfinite(p[:,ix]).all()
    for kind in ['material_all','material_common72']:
        pool=kind+'__pooled';test_ids[pool]=set()
        for material in E.MATERIALS:test_ids[pool].update(test_ids[kind+'__'+material])
        for target in E.TARGETS:
            for family in E.FAMILIES:
                for stage in E.FEATURES:
                    key=(pool,target,family,stage);pred[key]=np.full((5,453),np.nan)
                    for material in E.MATERIALS:
                        source=kind+'__'+material;ix=sorted(test_ids[source])
                        pred[key][:,ix]=pred[source,target,family,stage][:,ix]
    scopes=[('main','main',np.arange(453)),('aluminum','main',np.flatnonzero(E.Z['materials']=='K0026')),
            ('offgrid75','offgrid75__offgrid75',np.array(sorted(test_ids['offgrid75__offgrid75'])))]
    for kind in ['material_all','material_common72']:
        for suffix in ['pooled']+E.MATERIALS:
            source=kind+'__'+suffix;scopes.append((source,source,np.array(sorted(test_ids[source]))))
    for parameter in ['vc','f','ap']:
        for side in ['low','high']:
            source='edge__'+parameter+'_'+side;scopes.append((source,source,np.array(sorted(test_ids[source]))))
    return jobs,pred,scopes

def main():
    jobs,pred,scopes=build();metrics=[];seed_metrics=[];effects=[];seed_effects=[]
    np.savez_compressed(E.HERE/'predictions.npz',y=E.Z['y'],ids=E.Z['ids'],groups=E.Z['groups'],
                        **{'___'.join(k):v for k,v in pred.items()})
    with threadpool_limits(limits=1):
        for si,(scope,source,ix) in enumerate(scopes):
            _,g=np.unique(E.Z['groups'][ix],return_inverse=True);ng=int(g.max()+1)
            counts=np.bincount(g);draws=np.random.default_rng(1931+si).multinomial(ng,[1/ng]*ng,size=10000)
            denominator=draws@counts
            gains=[];gain_records=[]
            for ti,target in enumerate(E.TARGETS):
                y=E.Z['y'][ix,ti]
                strong=np.abs(pred[source,target,'ExtraTrees','settings'][:,ix]-y)
                for family in E.FAMILIES:
                    base=np.abs(pred[source,target,family,'settings'][:,ix]-y)
                    for stage in E.FEATURES:
                        p=pred[source,target,family,stage][:,ix];err=p-y;abserr=np.abs(err)
                        cut=abserr.mean(axis=0)
                        row={'scope':scope,'target':target,'model':family,'stage':stage,'cuts':len(ix),'recipes':ng,
                             'MAE_um':float(abserr.mean()),'RMSE_um':float(np.sqrt((err**2).mean())),
                             'R2':float(r2_score(np.tile(y,5),p.ravel())),
                             'equal_recipe_MAE_um':float(np.mean(np.bincount(g,weights=cut)/counts))}
                        metrics.append(row)
                        for ri,seed in enumerate(E.SEEDS):
                            seed_metrics.append({'scope':scope,'target':target,'model':family,'stage':stage,'seed':seed,
                                'cuts':len(ix),'MAE_um':float(abserr[ri].mean()),'RMSE_um':float(np.sqrt((err[ri]**2).mean())),
                                'R2':float(r2_score(y,p[ri]))})
                        for ref,reference in [('same_model_settings',base),('ExtraTrees_settings',strong)]:
                            if ref=='same_model_settings' and stage=='settings':continue
                            if ref=='ExtraTrees_settings' and family=='ExtraTrees':continue
                            gain=reference-abserr
                            for label,values in [('mean_seeds',gain.mean(axis=0))]+[(str(seed),gain[ri]) for ri,seed in enumerate(E.SEEDS)]:
                                gains.append(values)
                                gain_records.append({'scope':scope,'target':target,'model':family,'stage':stage,
                                                     'reference':ref,'seed':label,'cuts':len(ix),'recipes':ng})
            G=np.array(gains).T
            sums=np.array([np.bincount(g,weights=G[:,j],minlength=ng) for j in range(G.shape[1])]).T
            if ng>=2:
                boot=(draws@sums)/denominator[:,None]
                intervals=np.quantile(boot,[.025,.975],axis=0)
                equal_boot=(draws@(sums/counts[:,None]))/ng
                equal_intervals=np.quantile(equal_boot,[.025,.975],axis=0)
            for j,record in enumerate(gain_records):
                record.update({'gain_um':float(G[:,j].mean()),
                    'CI95_low_um':float(intervals[0,j]) if ng>=2 else None,
                    'CI95_high_um':float(intervals[1,j]) if ng>=2 else None,
                    'equal_recipe_gain_um':float(np.mean(sums[:,j]/counts)),
                    'equal_recipe_CI95_low_um':float(equal_intervals[0,j]) if ng>=2 else None,
                    'equal_recipe_CI95_high_um':float(equal_intervals[1,j]) if ng>=2 else None,
                    'interval_status':'not_estimable_single_recipe' if ng<2 else ('fragile_few_recipes' if ng<20 else 'conditional_exploratory')})
                (effects if record['seed']=='mean_seeds' else seed_effects).append(record)
            print(scope,len(ix),'cuts',ng,'recipes',flush=True)
    summary={'method_hash':E.method_hash(),'status':'Exploratory follow-up; fixed estimators and predefined splits',
        'seeds':E.SEEDS,'jobs':270,'fits':6480,'models':E.FAMILIES,'metrics':metrics,'effects':effects,
        'per_seed_metrics':seed_metrics,'per_seed_effects':seed_effects,
        'bootstrap':{'resamples':10000,'cluster':'global (vc,f,ap) recipe','pairing':'same cut, test split and seed',
                     'primary':'Average absolute errors over seeds before resampling recipe clusters',
                     'secondary':'Per-seed intervals use the same scope-specific cluster draws',
                     'retraining':False,'material_population_inference':False},
        'single_recipe_intervals':'Not estimable; do not interpret degenerate bootstrap as certainty'}
    (E.HERE/'results.json').write_text(json.dumps(summary,indent=2))
    dump_csv('ortalama-metrikler.csv',metrics);dump_csv('seed-metrikleri.csv',seed_metrics)
    dump_csv('eslestirilmis-farklar.csv',effects);dump_csv('seed-eslestirilmis-farklar.csv',seed_effects)
    print('SUMMARY COMPLETE',len(metrics),'mean metric rows,',len(effects),'mean contrasts',flush=True)

if __name__=='__main__':main()
