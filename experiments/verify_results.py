"""Reconstruct every metric plus independent clustered interval examples."""
import json,gzip,csv
import numpy as np
from sklearn.metrics import r2_score
import run as E
H=E.H
def main():
    R=json.loads((H/'results.json').read_text());P=np.load(H/'predictions.npz',allow_pickle=False)
    scopes=sorted({k.split('___')[0] for k in P.files if '___' in k});checks=0
    for r in R['metrics']:
        key='___'.join(r[k] for k in ['scope','target','variant','model','stage']);p=P[key];ix=np.flatnonzero(np.isfinite(p[0]))
        if r['variant']=='sensor_only':y=E.Z['conditions'][ix,['vc','f','ap'].index(r['target'])]
        else:y=E.Z['y'][ix,E.TARGETS.index(r['target'])]
        e=p[:,ix]-y
        np.testing.assert_allclose([r['MAE'],r['RMSE'],r['R2']],[np.abs(e).mean(),np.sqrt((e**2).mean()),r2_score(np.tile(y,5),p[:,ix].ravel())],rtol=0,atol=1e-12);checks+=1
    contrast_checks=0;interval_checks=0
    for r in R['effects']:
        k=(r['scope'],r['target'],r['variant'],r['model'],r['stage']);p=P['___'.join(k)];ix=np.flatnonzero(np.isfinite(p[0]));y=E.Z['y'][ix,E.TARGETS.index(r['target'])]
        ref=P['___'.join([r['scope'],r['target'],r['reference_variant'],r['reference_model'],'settings'])]
        d=(np.abs(ref[:,ix]-y)-np.abs(p[:,ix]-y)).mean(0)
        np.testing.assert_allclose(r['gain'],d.mean(),rtol=0,atol=1e-12);contrast_checks+=1
        if r['reference']=='best_settings_oracle' and r['stage']=='nc_external' and r['model']=='Ridge' and r['variant'] in ['physics','mat_hv','mat_none'] and (r['scope']=='main' or r['scope'].startswith('material_common72')) and r['target']=='d_error':
            groups=E.Z['groups'][ix];unique=np.unique(groups);counts=np.array([(groups==g).sum() for g in unique]);sums=np.array([d[groups==g].sum() for g in unique]);draw=np.random.default_rng(8711+scopes.index(r['scope'])).multinomial(len(unique),[1/len(unique)]*len(unique),10000)
            samples=(draw*sums).sum(1)/(draw*counts).sum(1);ci=np.percentile(samples,[2.5,97.5])
            np.testing.assert_allclose([r['CI95_low'],r['CI95_high']],ci,rtol=0,atol=1e-12);interval_checks+=1
    # Full gzip stream integrity; verify the stable column contract on initial rows.
    with gzip.open(H/'kesim-bazli-tahminler.csv.gz','rt',encoding='utf-8-sig',newline='') as f:
        reader=csv.DictReader(f);n=0
        for row in reader:
            if n<100:np.testing.assert_allclose(float(row['absolute_error']),abs(float(row['prediction'])-float(row['truth'])),rtol=0,atol=1e-12)
            n+=1
    audit=dict(status='passed',metric_rows=checks,contrast_rows=contrast_checks,independent_interval_checks=interval_checks,prediction_csv_rows=n,gzip_crc_passed=True,no_depth_edge_results=all('ap_' not in r['scope'] for r in R['metrics']))
    (H/'result-verification.json').write_text(json.dumps(audit,indent=2));print(json.dumps(audit,indent=2))
if __name__=='__main__':main()
