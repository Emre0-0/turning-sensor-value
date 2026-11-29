"""Acquire the attributed upstream data and reproduce all cut-level features."""
from pathlib import Path
import argparse,hashlib,json
import h5py,numpy as np,requests
from scipy import signal,stats
from data import ROOT,CHANNELS,MATERIALS,TARGETS

DATA_SHA256='2a2078e2ac91f484220dbd01c2ddc454a106d0e967706b1f3ca457cad6681e19'
DATA_BYTES=1029955508
DATA_URL='https://data.uni-hannover.de/dataset/2b6899b5-3ff7-4a52-8f47-2dd785682312/resource/40d471dd-1f81-4bca-a332-9d6fd88be31e/download/database.h5'
STAT_NAMES=['mean','std','rms','median','iqr','abs_p95','peak_to_peak','skew','kurtosis','diff_rms','band_1','band_2','band_3','band_4']

def sha256(path):
    with Path(path).open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()

def download(dest):
    dest=Path(dest);dest.parent.mkdir(parents=True,exist_ok=True)
    if dest.exists():
        if dest.stat().st_size!=DATA_BYTES or sha256(dest)!=DATA_SHA256:
            raise ValueError('Existing raw file does not match the published project input')
        return dest
    temp=dest.with_suffix('.download.partial')
    with requests.get(DATA_URL,stream=True,timeout=(30,120)) as response:
        response.raise_for_status()
        with temp.open('wb') as stream:
            for chunk in response.iter_content(4*1024*1024):stream.write(chunk)
    if temp.stat().st_size!=DATA_BYTES or sha256(temp)!=DATA_SHA256:
        raise ValueError('Downloaded data checksum failed; partial file retained for inspection')
    temp.replace(dest)
    return dest

def segment_features(x,sampling_rate,acceleration):
    x=np.asarray(x,dtype=np.float64)
    if len(x)<2 or not np.isfinite(x).all():raise ValueError('Invalid cutting segment')
    sd=float(x.std())
    values=[float(x.mean()),sd,float(np.sqrt(np.mean(x*x))),float(np.median(x)),
            float(np.percentile(x,75)-np.percentile(x,25)),float(np.percentile(np.abs(x),95)),
            float(np.ptp(x)),float(stats.skew(x)) if sd>1e-12 else 0.,
            float(stats.kurtosis(x)) if sd>1e-12 else 0.,float(np.sqrt(np.mean(np.diff(x)**2)))]
    freq,psd=signal.welch(x-x.mean(),fs=sampling_rate,nperseg=min(2048,len(x)))
    edges=[0,100,1000,5000,10000] if acceleration else [0,5,20,50,100]
    step=freq[1]-freq[0]
    for j,(left,right) in enumerate(zip(edges[:-1],edges[1:])):
        mask=(freq>=left)&((freq<=right) if j==3 else (freq<right))
        values.append(float(np.log1p(psd[mask].sum()*step)))
    return values

def extract(path):
    if sha256(path)!=DATA_SHA256:raise ValueError('Raw source checksum mismatch')
    rows=[];ys=[];ids=[];materials=[];conditions=[];metadata=[]
    channel_segments=0;diameter_formula_max_error=0.
    def native(v):
        if isinstance(v,np.generic):return v.item()
        if isinstance(v,bytes):return v.decode('utf-8')
        return v
    with h5py.File(path,'r') as h:
        assert sorted(h)==MATERIALS
        for material in MATERIALS:
            for name,cut in h[material].items():
                a=cut.attrs
                row=[float(a[k]) for k in ['vc','f','ap','d0_nominal','re']]
                row.extend(float(material==m) for m in MATERIALS)
                for channel in CHANNELS:
                    ds=cut[channel];sr=float(ds.attrs['sampling_rate'])
                    lo=int(np.ceil(float(ds.attrs['segment_start'])*sr))
                    hi=int(np.floor(float(ds.attrs['segment_stop'])*sr))+1
                    if not 0<=lo<hi<=len(ds):raise ValueError('Invalid segment bounds: '+ds.name)
                    row.extend(segment_features(ds[lo:hi],sr,channel.startswith('a')))
                    channel_segments+=1
                rows.append(row);ys.append([float(a[k]) for k in TARGETS])
                ids.append(material+'/'+name);materials.append(material)
                conditions.append(tuple(round(float(a[k]),6) for k in ['vc','f','ap']))
                metadata.append({'group':material,'cut':name,**{k:native(v) for k,v in a.items()}})
                calculated=1000*(float(a['d1'])-(float(a['d1_nominal'])-2*float(a['T_error'])))
                diameter_formula_max_error=max(diameter_formula_max_error,abs(calculated-float(a['d_error'])))
                if len(rows)%75==0:print('Extracted',len(rows),'cuts',flush=True)
    unique=sorted(set(conditions))
    arrays={'X':np.asarray(rows),'y':np.asarray(ys),'ids':np.asarray(ids),
            'materials':np.asarray(materials),'conditions':np.asarray(conditions),
            'groups':np.asarray([unique.index(c) for c in conditions])}
    assert arrays['X'].shape==(453,260) and len(unique)==149 and channel_segments==8154
    assert diameter_formula_max_error<.002
    return arrays,metadata,{'raw_sha256':DATA_SHA256,'channel_segments':channel_segments,
                            'diameter_formula_max_error_um':diameter_formula_max_error}

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--raw',type=Path,default=ROOT/'data/raw/Database.h5')
    p.add_argument('--download',action='store_true')
    p.add_argument('--verify-cache',action='store_true')
    args=p.parse_args()
    if args.download:download(args.raw)
    if not args.raw.exists():p.error('Supply --raw PATH or --download (approximately 1.03 GB)')
    arrays,metadata,audit=extract(args.raw)
    if args.verify_cache:
        saved=np.load(ROOT/'data/features.npz',allow_pickle=False)
        differences={}
        for key in arrays:
            if arrays[key].dtype.kind in 'f':
                np.testing.assert_allclose(arrays[key],saved[key],rtol=1e-12,atol=1e-12)
                differences[key]=float(np.max(np.abs(arrays[key]-saved[key])))
            else:np.testing.assert_array_equal(arrays[key],saved[key])
        assert metadata==json.loads((ROOT/'data/cut-metadata.json').read_text(encoding='utf-8'))
        audit['cache_max_differences']=differences
        (ROOT/'results').mkdir(exist_ok=True)
        (ROOT/'results/raw-feature-verification.json').write_text(json.dumps(audit,indent=2),encoding='utf-8')
        print('Raw-to-cache verification passed',audit,flush=True)
    else:
        # Refuse accidental replacement of delivered inputs; use verify mode.
        dest=ROOT/'data/features.npz'
        if dest.exists():raise FileExistsError('Feature cache exists; use --verify-cache')
        np.savez_compressed(dest,**arrays)
        (ROOT/'data/cut-metadata.json').write_text(json.dumps(metadata,ensure_ascii=False,indent=2),encoding='utf-8')

if __name__=='__main__':main()
