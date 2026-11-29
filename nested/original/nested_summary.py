"""Summarise nested jobs: MAE, paired recipe-bootstrap CIs, fold choices.
Usage: python3 -I nested_summary.py DATA_DIR JOB_DIR OUT_JSON"""
import sys, json, collections
from pathlib import Path
import numpy as np

D, J, OUT = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
Z = np.load(D / 'features.npz', allow_pickle=False)
Y = Z['y']; G = Z['groups']; N = len(Y)
T = ['Ra', 'Rz', 'd_error']
_, g = np.unique(G, return_inverse=True); ng = g.max() + 1; counts = np.bincount(g)


def boot(diff, n, q, seed):
    sums = np.bincount(g, weights=diff, minlength=ng)
    rng = np.random.default_rng(seed); out = []
    for k in range(0, n, 10000):
        w = rng.multinomial(ng, [1 / ng] * ng, size=min(10000, n - k))
        out.append((w @ sums) / (w @ counts))
    out = np.concatenate(out)
    return [float(x) for x in np.quantile(out, q)]


res = {}
for ti, t in enumerate(T):
    P = {k: np.full((5, N), np.nan) for k in ['settings', 'sensor', 'optional']}
    ch = collections.defaultdict(list)
    seeds = sorted({json.loads(p.read_text())['seed'] for p in J.glob(f'job_*_{ti}.json')})
    for p in J.glob(f'job_*_{ti}.json'):
        r = json.loads(p.read_text()); si = seeds.index(r['seed']); te = np.array(r['test'])
        for k in P:
            assert np.isnan(P[k][si, te]).all()
            P[k][si, te] = r[f'{k}_pred']
        for k in ['settings_choice', 'sensor_choice', 'optional_choice']:
            ch[k].append('/'.join(r[k]))
    for k in P:
        assert np.isfinite(P[k]).all(), (t, k)
    E = {k: np.abs(P[k] - Y[:, ti]).mean(0) for k in P}
    d = E['settings'] - E['sensor']; do = E['settings'] - E['optional']
    sens_opt = sum(1 for c in ch['optional_choice'] if c.split('/')[2] != 'settings')
    res[t] = dict(
        settings_MAE=float(E['settings'].mean()), sensor_MAE=float(E['sensor'].mean()),
        optional_MAE=float(E['optional'].mean()),
        gain=float(d.mean()), rel_gain_pct=float(100 * d.mean() / E['settings'].mean()),
        CI95=boot(d, 10000, [.025, .975], 11 + ti),
        CI9833=boot(d, 120000, [.05 / 6, 1 - .05 / 6], 101 + ti),
        optional_gain=float(do.mean()),
        optional_CI95=boot(do, 10000, [.025, .975], 21 + ti),
        optional_CI9833=boot(do, 120000, [.05 / 6, 1 - .05 / 6], 201 + ti),
        optional_folds_with_sensing=sens_opt, folds=len(ch['optional_choice']),
        seed_gain=[float((np.abs(P['settings'][s] - Y[:, ti]) - np.abs(P['sensor'][s] - Y[:, ti])).mean()) for s in range(5)],
        choices={k: collections.Counter(v).most_common() for k, v in ch.items()})
OUT.write_text(json.dumps(res, indent=1))
for t, r in res.items():
    print(t, {k: (round(v, 5) if isinstance(v, float) else ([round(x, 5) for x in v] if isinstance(v, list) and v and isinstance(v[0], float) else v)) for k, v in r.items() if k != 'choices'})
    for k, v in r['choices'].items():
        print('   ', k, v[:4])
