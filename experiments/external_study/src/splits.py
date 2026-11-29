"""Deployment-specific outer and inner splits, including recipe purging."""
import numpy as np
from sklearn.model_selection import KFold,GroupKFold
from data import MATERIALS

PROTOCOLS=['random_cut','unseen_recipe','unseen_block','purged_block']
SEEDS=[42,123,2026]

def make_splits(d, indices, protocol, seed, n_splits):
    indices=np.asarray(indices,dtype=int)
    if protocol=='random_cut':
        pairs=[(indices[a],indices[b]) for a,b in KFold(n_splits,shuffle=True,random_state=seed).split(indices)]
    elif protocol=='unseen_recipe':
        pairs=[(indices[a],indices[b]) for a,b in GroupKFold(n_splits,shuffle=True,random_state=seed).split(indices,groups=d['groups'][indices])]
    else:
        assignments={}
        for mi,m in enumerate(MATERIALS):
            bs=np.unique(d['blocks'][indices[d['materials'][indices]==m]])
            if len(bs)<n_splits:raise ValueError('Insufficient material blocks for inner validation')
            bs=np.random.default_rng(seed+mi*101).permutation(bs)
            for fold,part in enumerate(np.array_split(bs,n_splits)):
                for block in part:assignments[int(block)]=fold
        labels=np.array([assignments[int(b)] for b in d['blocks'][indices]])
        pairs=[(indices[labels!=fold],indices[labels==fold]) for fold in range(n_splits)]
    result=[]
    for train,test in pairs:
        purged=np.array([],dtype=int)
        if protocol=='purged_block':
            mask=np.isin(d['groups'][train],d['groups'][test])
            purged=train[mask];train=train[~mask]
        assert set(train).isdisjoint(test) and len(train)>=20 and len(test)>0
        assert set(d['materials'][train])==set(MATERIALS)
        if protocol in ['unseen_recipe','purged_block']:
            assert set(d['groups'][train]).isdisjoint(d['groups'][test])
        if protocol in ['unseen_block','purged_block']:
            assert set(d['blocks'][train]).isdisjoint(d['blocks'][test])
        result.append({'train':train,'test':test,'purged':purged})
    counts=np.zeros(len(d['y']),int)
    for split in result:counts[split['test']]+=1
    assert np.all(counts[indices]==1) and counts.sum()==len(indices)
    return result

def exposure(d,split):
    train,test=split['train'],split['test']
    return {'train_n':len(train),'test_n':len(test),'purged_n':len(split['purged']),
            'test_recipe_seen_fraction':float(np.isin(d['groups'][test],d['groups'][train]).mean()),
            'test_block_seen_fraction':float(np.isin(d['blocks'][test],d['blocks'][train]).mean()),
            'train_material_counts':{m:int(np.sum(d['materials'][train]==m)) for m in MATERIALS}}
