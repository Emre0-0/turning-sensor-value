"""All planned comparisons; retrospective strongest-setting references explicit."""
import csv,gzip,json,hashlib
from pathlib import Path
import numpy as np
from sklearn.metrics import r2_score
from threadpoolctl import threadpool_limits
import run as E
H=E.H
def write(name,rows):
    with (H/name).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,list(rows[0]));w.writeheader();w.writerows(rows)
def assemble():
    pred={};folds={}
    old=np.load(H/'data/prior-predictions.npz',allow_pickle=False)
    for key in old.files:
        if '___' not in key:continue
        scope,t,model,stage=key.split('___')
        if 'pooled' in scope or 'ap_' in scope:continue
        v='mat_hv' if scope.startswith('material') else 'original'
        pred[scope,t,v,model,stage]=old[key]
    jobs=[json.loads(p.read_text()) for p in sorted((H/'jobs').glob('*.json'))]
    assert len(jobs)==len(list(E.jobs()))
    for j in jobs:
        assert j['lock']==E.lock()
        scope='main' if j['scenario']=='main' else j['scenario']+'__'+j['case']
        ix=np.array(j['test']);ri=E.SEEDS.index(j['seed']);t=j['target'];v=j['variant']
        for model,stages in j['predictions'].items():
            for stage,pp in stages.items():
                k=(scope,t,v,model,stage)
                if k not in pred:pred[k]=np.full((5,453),np.nan)
                assert np.isnan(pred[k][ri,ix]).all()
                pred[k][ri,ix]=pp
    for k,p in list(pred.items()):
        if k[0]=='main':
            q=p.copy();q[:,E.Z['materials']!='K0026']=np.nan
            pred[('aluminum',)+k[1:]]=q
    # Deterministic Ra kinematics, same scope and test coverage.
    scopes=sorted(set(k[0] for k in pred))
    for sc in scopes:
        if sc.startswith('material'):continue
        template=pred[sc,'Ra','original','ExtraTrees','settings'];p=np.full_like(template,np.nan)
        valid=np.isfinite(template);p[valid]=np.broadcast_to(E.PHYS,template.shape)[valid]
        pred[sc,'Ra','theory','Kinematic','settings']=p
    return pred,jobs
def main():
    pred,jobs=assemble();metrics=[];seeds=[];effects=[];tables={}
    np.savez_compressed(H/'predictions.npz',ids=E.Z['ids'],groups=E.Z['groups'],materials=E.Z['materials'],y=E.Z['y'],**{'___'.join(k):p for k,p in pred.items()})
    with gzip.open(H/'kesim-bazli-tahminler.csv.gz','wt',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f);w.writerow(['scope','target','variant','model','stage','seed','cut_id','recipe','material','truth','prediction','absolute_error'])
        for k,p in pred.items():
            sc,t,v,model,stage=k;ti=(['vc','f','ap'] if v=='sensor_only' else E.TARGETS).index(t)
            yy=E.Z['conditions'][:,ti] if v=='sensor_only' else E.Z['y'][:,ti]
            ix=np.flatnonzero(np.isfinite(p[0]));assert np.isfinite(p[:,ix]).all()
            for ri,seed in enumerate(E.SEEDS):
                w.writerows([*k,seed,str(E.Z['ids'][i]),int(E.Z['groups'][i]),str(E.Z['materials'][i]),float(yy[i]),float(p[ri,i]),float(abs(p[ri,i]-yy[i]))] for i in ix)
    with threadpool_limits(limits=1):
        for si,sc in enumerate(sorted(set(k[0] for k in pred))):
            for t in E.TARGETS+['vc','f','ap']:
                keys=[k for k in pred if k[0]==sc and k[1]==t]
                if not keys:continue
                ix=np.flatnonzero(np.isfinite(pred[keys[0]][0]));yy=E.Z['conditions'][ix,['vc','f','ap'].index(t)] if t not in E.TARGETS else E.Z['y'][ix,E.TARGETS.index(t)]
                _,g=np.unique(E.Z['groups'][ix],return_inverse=True);ng=g.max()+1;counts=np.bincount(g)
                assert ng>=2
                draws=np.random.default_rng(8711+si).multinomial(ng,[1/ng]*ng,size=10000);den=draws@counts
                losses={k:np.abs(pred[k][:,ix]-yy) for k in keys}
                admissible=[k for k in keys if k[4]=='settings' and k[2] not in ['omit_feed','omit_material','sensor_only']]
                best=min(admissible,key=lambda k:losses[k].mean()) if admissible else None
                gains=[];records=[]
                for k in keys:
                    _,_,v,model,stage=k;p=pred[k][:,ix];loss=losses[k];err=p-yy
                    row=dict(scope=sc,target=t,variant=v,model=model,stage=stage,cuts=len(ix),recipes=int(ng),MAE=float(loss.mean()),RMSE=float(np.sqrt((err**2).mean())),R2=float(r2_score(np.tile(yy,5),p.ravel())),equal_recipe_MAE=float(np.mean(np.bincount(g,weights=loss.mean(0))/counts)),unit='um' if t in E.TARGETS else {'vc':'m/min','f':'mm/rev','ap':'mm'}[t])
                    metrics.append(row)
                    for ri,seed in enumerate(E.SEEDS):seeds.append(dict(row,seed=seed,MAE=float(loss[ri].mean()),RMSE=float(np.sqrt((err[ri]**2).mean())),R2=float(r2_score(yy,p[ri]))))
                    if best is None:continue
                    within=[q for q in admissible if q[2]==v];wb=min(within,key=lambda q:losses[q].mean()) if within else best
                    own=(sc,t,v,model,'settings')
                    refs=[('best_settings_oracle',best),('best_within_variant_oracle',wb)]
                    if own in losses:refs.append(('same_model_settings',own))
                    original=(sc,t,'original','ExtraTrees','settings')
                    if v=='original_wide' and original in losses:refs.append(('original_ExtraTrees_settings',original))
                    for label,r in refs:
                        gain=(losses[r]-loss).mean(0)
                        records.append(dict(scope=sc,target=t,variant=v,model=model,stage=stage,reference=label,reference_variant=r[2],reference_model=r[3],baseline_MAE=float(losses[r].mean()),model_MAE=float(loss.mean()),gain=float(gain.mean()),cuts=len(ix),recipes=int(ng),seed_gain_min=float((losses[r]-loss).mean(1).min()),seed_gain_max=float((losses[r]-loss).mean(1).max())))
                        gains.append(gain)
                if gains:
                    sums=np.stack([np.bincount(g,weights=x,minlength=ng) for x in gains],1)
                    boot=draws@sums/den[:,None];ci=np.quantile(boot,[.025,.975],axis=0)
                    eqboot=draws@(sums/counts[:,None])/ng;eci=np.quantile(eqboot,[.025,.975],axis=0)
                    for j,r in enumerate(records):
                        r.update(CI95_low=float(ci[0,j]),CI95_high=float(ci[1,j]),equal_recipe_gain=float((sums[:,j]/counts).mean()),equal_recipe_CI95_low=float(eci[0,j]),equal_recipe_CI95_high=float(eci[1,j]),interpretation='conditional_exploratory_reference_identity_fixed')
                    effects.extend(records)
            print('Summarized',sc,flush=True)
    write('mutlak-metrikler.csv',metrics);write('seed-metrikleri.csv',seeds);write('eslestirilmis-karsilastirmalar.csv',effects)
    for name,condition in [('ana-ve-kenar-sonuclar.csv',lambda r:r['scope']=='main' or r['scope'].startswith('edge')),('malzeme-mutlak-MAE.csv',lambda r:r['scope'].startswith('material')),('pozitif-kontrol.csv',lambda r:r['variant'].startswith('omit_')),('sensorlerden-ayar-tahmini.csv',lambda r:r['variant']=='sensor_only')]:
        write(name,[r for r in (metrics if 'mutlak' in name or 'tahmini' in name else effects) if condition(r)])
    result=dict(jobs=len(jobs),fits=sum(sum(len(s) for s in j['predictions'].values()) for j in jobs),metrics=metrics,effects=effects,reference_warning='Best settings is retrospective test-error oracle, not deployable selection; CI conditions on chosen reference. No multiplicity correction.',bootstrap_resamples=10000)
    (H/'results.json').write_text(json.dumps(result,indent=2));print('DONE',result['fits'],len(metrics),len(effects))
if __name__=='__main__':main()
