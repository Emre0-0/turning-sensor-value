"""Independent re-implementation of the training-only nested comparison.

Usage: python3 -I nested.py DATA_DIR OUT_DIR [--workers 2]
DATA_DIR must contain features.npz, feature-manifest.json, splits.json.
"""
import os
for k in ['OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS']:
    os.environ[k] = '1'
import sys, json, time, argparse, concurrent.futures
from pathlib import Path
import numpy as np
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.svm import SVR
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.compose import TransformedTargetRegressor
from sklearn.model_selection import GroupKFold

ap = argparse.ArgumentParser()
ap.add_argument('data'); ap.add_argument('out'); ap.add_argument('--workers', type=int, default=2)
ap.add_argument('--inner', default='shuffle', choices=['shuffle', 'plain'])
ap.add_argument('--offset', type=int, default=0)
A = ap.parse_args()
D = Path(A.data); OUT = Path(A.out); OUT.mkdir(parents=True, exist_ok=True)
Z = np.load(D / 'features.npz', allow_pickle=False)
NAMES = json.loads((D / 'feature-manifest.json').read_text())['feature_names']
SPLITS = [s for s in json.loads((D / 'splits.json').read_text()) if s['scenario'] == 'main']
X = Z['X']; Y = Z['y']; G = Z['groups']
PHYS = 1000 * X[:, 1] ** 2 / (32 * X[:, 4])
FAM = ['ExtraTrees', 'Ridge', 'HGB', 'SVR']
NC = ['I4__rms', 'IX__rms', 'IZ__rms', 'M4__mean', 'MX__mean', 'PosX__mean', 'PosZ__mean',
      'VelX__mean', 'VelZ__mean', 'eX__rms', 'eZ__rms', 'n4__mean']
EXT = ['FX__mean', 'FY__mean', 'FZ__mean', 'aX__rms', 'aY__rms', 'aZ__rms']
STAGES = {'settings': [], 'spindle': ['I4__rms'], 'nc': NC, 'external': EXT,
          'spindle_external': ['I4__rms'] + EXT, 'nc_external': NC + EXT}
SENSOR = ['spindle', 'nc', 'external', 'spindle_external', 'nc_external']


def est(f, seed):
    if f == 'ExtraTrees':
        return ExtraTreesRegressor(n_estimators=200, min_samples_leaf=2, max_features=1., random_state=seed, n_jobs=1)
    if f == 'Ridge':
        return make_pipeline(StandardScaler(), Ridge(alpha=10.))
    if f == 'HGB':
        return HistGradientBoostingRegressor(max_iter=180, max_leaf_nodes=7, min_samples_leaf=10, learning_rate=.06,
                                             l2_regularization=1., early_stopping=False, random_state=seed)
    return TransformedTargetRegressor(regressor=make_pipeline(StandardScaler(), SVR(C=10., epsilon=.05, gamma='scale')),
                                      transformer=StandardScaler())


def design(v, stage):
    base = X[:, :8]
    if v in ('physics', 'residual'):
        base = np.c_[base, PHYS]
    cols = [NAMES.index(n) for n in STAGES[stage]]
    return np.c_[base, X[:, cols]]


def candidates(ti):
    vs = ['original', 'physics'] + (['residual'] if ti == 0 else [])
    s = [(v, f, 'settings') for v in vs for f in FAM]
    if ti == 0:
        s.append(('theory', 'Kinematic', 'settings'))
    e = [(v, f, st) for v in vs for f in FAM for st in SENSOR]
    return s, e


def fit_predict(c, a, b, ti, seed):
    v, f, st = c
    if v == 'theory':
        return PHYS[b].copy()
    M = design(v, st); off = PHYS if v == 'residual' else np.zeros(len(Y))
    m = est(f, seed); m.fit(M[a], Y[a, ti] - off[a])
    return m.predict(M[b]) + off[b]


def job(args):
    si, ti = args
    s = SPLITS[si]; seed = s['seed'] + s['fold']
    tr = np.array(s['train']); te = np.array(s['test'])
    assert not set(G[tr]) & set(G[te])
    if A.inner == 'shuffle':
        gkf = GroupKFold(n_splits=3, shuffle=True, random_state=seed + A.offset)
    else:
        gkf = GroupKFold(n_splits=3)
    inner = [(tr[i], tr[j]) for i, j in gkf.split(tr, groups=G[tr])]
    sc, ec = candidates(ti)
    score = {}
    for c in sc + ec:
        err = []
        for a, b in inner:
            err.append(np.abs(fit_predict(c, a, b, ti, seed) - Y[b, ti]))
        score[c] = float(np.concatenate(err).mean())
    bs = min(sc, key=score.get); be = min(ec, key=score.get); bo = min(sc + ec, key=score.get)
    out = dict(split=si, seed=s['seed'], fold=s['fold'], target=ti, test=te.tolist(),
               settings_choice=list(bs), sensor_choice=list(be), optional_choice=list(bo),
               settings_pred=fit_predict(bs, tr, te, ti, seed).tolist(),
               sensor_pred=fit_predict(be, tr, te, ti, seed).tolist(),
               inner_scores={'|'.join(k): v for k, v in score.items()})
    out['optional_pred'] = out['sensor_pred'] if bo == be else (out['settings_pred'] if bo == bs else None)
    return out


if __name__ == '__main__':
    todo = [(si, ti) for ti in range(3) for si in range(len(SPLITS))]
    todo = [t for t in todo if not (OUT / f'job_{t[0]}_{t[1]}.json').exists()]
    t0 = time.time()
    with concurrent.futures.ProcessPoolExecutor(max_workers=A.workers) as ex:
        fut = {ex.submit(job, t): t for t in todo}
        for n, f in enumerate(concurrent.futures.as_completed(fut)):
            r = f.result(); t = fut[f]
            (OUT / f'job_{t[0]}_{t[1]}.json').write_text(json.dumps(r))
            print(n + 1, '/', len(todo), t, f'{time.time() - t0:.0f}s', flush=True)
    print('DONE')
