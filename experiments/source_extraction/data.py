"""Immutable, cut-level inputs and target-independent acquisition provenance."""
from pathlib import Path
import json
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
TARGETS = ['Ra','Rz','d_error']
MATERIALS = ['K0025','K0026','K0027']
CHANNELS = ['I4','IX','IZ','M4','MX','PosX','PosZ','VelX','VelZ','eX','eZ','n4',
            'FX','FY','FZ','aX','aY','aZ']
SENSOR_INDICES = {'settings':[], 'NC':list(range(12)), 'force':list(range(12,15)),
                  'acceleration':list(range(15,18)), 'external':list(range(12,18)),
                  'NC_force':list(range(15)), 'NC_acceleration':list(range(12))+list(range(15,18)),
                  'all':list(range(18))}
EXTERNAL_GROUPS = {'settings':0,'NC':0,'force':1,'acceleration':1,'external':2,
                   'NC_force':1,'NC_acceleration':1,'all':2}

def complexity(name):
    return EXTERNAL_GROUPS[name],len(SENSOR_INDICES[name]),name

def columns(name):
    return np.array(list(range(8))+[8+14*c+j for c in SENSOR_INDICES[name] for j in range(14)],dtype=int)

def load(root=ROOT):
    z=np.load(root/'data/features.npz',allow_pickle=False)
    d={k:z[k] for k in z.files}
    records=json.loads((root/'data/cut-metadata.json').read_text(encoding='utf-8'))
    rows={r['group']+'/'+r['cut']:r for r in records}
    assert len(rows)==453 and len(d['ids'])==453
    meta=[rows[str(i)] for i in d['ids']]
    assert d['X'].shape==(453,260) and d['y'].shape==(453,3)
    assert np.isfinite(d['X']).all() and np.isfinite(d['y']).all()
    blocks=np.full(453,-1,dtype=int)
    audits=[]
    for mi,material in enumerate(MATERIALS):
        indices=sorted(np.flatnonzero(d['materials']==material),key=lambda i:meta[i]['cut'])
        previous=None;block=-1
        for i in indices:
            row=meta[i]
            if previous is None or row['d0_nominal']>previous['d0_nominal']+1e-5:
                block+=1
                assert abs(row['d0_nominal']-39)<1e-5
            elif abs(row['d0_nominal']-previous['d1_nominal'])>1e-4:
                raise ValueError('Non-contiguous nominal diameter sequence: '+str(d['ids'][i]))
            blocks[i]=mi*10+block
            previous=row
        assert block==9
    for i,row in enumerate(meta):
        np.testing.assert_allclose(d['X'][i,:5],[row[k] for k in ['vc','f','ap','d0_nominal','re']],rtol=0,atol=1e-10)
        np.testing.assert_array_equal(d['y'][i],[row[k] for k in TARGETS])
    for block in np.unique(blocks):
        ix=np.flatnonzero(blocks==block)
        refs={(meta[i]['T_error'],meta[i]['T_length']) for i in ix}
        audits.append({'block':int(block),'material':str(d['materials'][ix[0]]),'cuts':len(ix),
                       'dates':sorted({meta[i]['cut'][6:16] for i in ix}),
                       'distinct_reference_pairs':len(refs),
                       'first_cut':str(d['ids'][ix[0]]),'last_cut':str(d['ids'][ix[-1]])})
    d['blocks']=blocks
    d['metadata']=meta
    d['block_audit']=audits
    return d
