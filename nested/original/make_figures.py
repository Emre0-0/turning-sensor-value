"""Fig. 3 and Fig. 4 for the manuscript.
Usage: python3 -I make_figures.py NESTED_JSON REVIEW_SUMMARY_JSON OUT_DIR"""
import sys, json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

NJ, RJ, OUT = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
N = json.loads(NJ.read_text()); R = json.loads(RJ.read_text())
INK, INK2, GRID, AXIS = '#191919', '#3a3a3a', '#e7e7e7', '#9a9a9a'
SET, SEN = '#257de0', '#f47230'
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10.5, 'text.color': INK,
                     'axes.labelcolor': INK, 'xtick.color': INK, 'ytick.color': INK,
                     'axes.edgecolor': AXIS, 'axes.linewidth': 0.8, 'pdf.fonttype': 42})


def clean(ax):
    for s in ['top', 'right']:
        ax.spines[s].set_visible(False)
    ax.yaxis.grid(True, color=GRID, lw=0.8); ax.set_axisbelow(True)


# ---------------- Fig. 3 ----------------
fig, (a, b) = plt.subplots(1, 2, figsize=(7.4, 3.5), gridspec_kw=dict(width_ratios=[1, 1.15], wspace=0.42))
labels = [r'$R_a$', r'$R_z$', 'Diameter\nerror']
rel, lo, hi = [], [], []
for t in ['Ra', 'Rz', 'd_error']:
    r = N[t]; base = r['settings_MAE']
    rel.append(100 * r['gain'] / base); lo.append(100 * r['CI95'][0] / base); hi.append(100 * r['CI95'][1] / base)
x = np.arange(3)
a.bar(x, rel, width=0.52, color=SEN, linewidth=0, zorder=2)
a.errorbar(x, rel, yerr=[np.array(rel) - lo, np.array(hi) - rel], fmt='none', ecolor=INK, elinewidth=1.3, capsize=5, zorder=3)
a.axhline(0, color=INK2, lw=1)
for xi, v, h, l in zip(x, rel, hi, lo):
    y = h + 0.8 if v >= 0 else l - 0.8
    a.text(xi, y, f'{v:+.1f}%'.replace('-', '\u2212'), ha='center', va='bottom' if v >= 0 else 'top', fontsize=10, color=INK)
a.set_xticks(x, labels); a.set_ylabel('MAE change with sensing (%)\n(positive = sensing better)')
lim = max(abs(min(lo)), abs(max(hi))) + 4
a.set_ylim(-lim, max(hi) + 4); clean(a)
a.set_title('(a) Training-only nested selection', loc='left', fontsize=11, fontweight='bold', color=INK)

names = ['Original\nsettings\n(SVR)', 'Residual\nsettings\n(ET)', 'Residual\n+ EXT\n(SVR)']
vals = [0.36777, 0.09032, 0.06129]
cols = [SET, SET, SEN]
b.bar(np.arange(3), vals, width=0.58, color=cols, linewidth=0, zorder=2)
for i, v in enumerate(vals):
    b.text(i, v + 0.008, f'{v:.3f}', ha='center', va='bottom', fontsize=10, color=INK)
b.set_xticks(np.arange(3), names, fontsize=9.5); b.set_ylabel(r'$R_a$ MAE ($\mu$m)')
b.set_ylim(0, 0.42); clean(b)
b.set_title('(b) High-feed boundary', loc='left', fontsize=11, fontweight='bold', color=INK)
from matplotlib.patches import Patch
b.legend(handles=[Patch(color=SET, label='Settings only'), Patch(color=SEN, label='With sensors')],
         frameon=False, fontsize=9.5, loc='upper right')
fig.savefig(OUT / 'fig3_sensor_and_physics.pdf', bbox_inches='tight')
fig.savefig(OUT / 'fig3_sensor_and_physics.png', dpi=200, bbox_inches='tight')
plt.close(fig)

# ---------------- Fig. 4 ----------------
MAT = [('K0025', '20MnCr5\n(175 HV1)'), ('K0026', 'EN AW-6082\n(102 HV1)'), ('K0027', '41Cr4\n(300 HV1)')]
ENC = [('mat_none', 'None'), ('mat_onehot', 'One-hot'), ('mat_hv', 'HV'), ('mat_onehot_hv', 'One-hot + HV')]
rows = {(r['scope'].split('__')[1], r['variant']): r for r in R['lomo_Ridge_all_sensors']}
G = np.array([[rows[(m, e)]['gain'] for e, _ in ENC] for m, _ in MAT])
S = np.array([[rows[(m, e)]['CI95_low'] > 0 or rows[(m, e)]['CI95_high'] < 0 for e, _ in ENC] for m, _ in MAT])
cmap = LinearSegmentedColormap.from_list('div', ['#b3261e', '#ec4647', '#efefef', '#338ced', '#1757ac'])
fig, ax = plt.subplots(figsize=(7.0, 3.0))
im = ax.imshow(np.clip(G, -3, 3), cmap=cmap, norm=TwoSlopeNorm(0, -3, 3), aspect='auto')
for i in range(3):
    for j in range(4):
        v = G[i, j]; dark = abs(np.clip(v, -3, 3)) > 1.6
        ax.text(j, i, (f'{v:+.2f}'.replace('-', '\u2212')) + ('*' if S[i, j] else ''), ha='center', va='center', fontsize=12,
                fontweight='bold', color='white' if dark else INK)
ax.set_xticks(range(4), [e for _, e in ENC], fontsize=10.5); ax.set_yticks(range(3), [m for _, m in MAT], fontsize=10.5)
ax.xaxis.tick_top(); ax.tick_params(length=0)
for s in ax.spines.values():
    s.set_visible(False)
ax.set_xticks(np.arange(-.5, 4), minor=True); ax.set_yticks(np.arange(-.5, 3), minor=True)
ax.grid(which='minor', color='white', lw=3); ax.tick_params(which='minor', length=0)
cb = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02, ticks=[-3, -1.5, 0, 1.5, 3])
cb.set_label(r'Diameter MAE gain ($\mu$m)', color=INK); cb.outline.set_visible(False)
ax.set_xlabel('Material encoding (settings inputs of the sensor-augmented ridge model)', fontsize=10, color=INK, labelpad=8)
fig.savefig(OUT / 'fig4_material_encoding.pdf', bbox_inches='tight')
fig.savefig(OUT / 'fig4_material_encoding.png', dpi=200, bbox_inches='tight')
plt.close(fig)
print('figures written')
