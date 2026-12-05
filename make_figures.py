import sys, json, joblib, numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
sys.path.insert(0, '.')
from sensefusion import *
from sensefusion.core import NAMES
m = joblib.load('models/21-sensefusion.joblib')
test = pd.read_csv('data/test_panel.csv', index_col=0, parse_dates=True)
ev = json.load(open('results/events.json'))
obs, fault = inject_faults(test, ev)
out = m.run(obs)
# fig1: reliability heatmap with injected-fault outlines
fig, ax = plt.subplots(figsize=(13, 4.5))
im = ax.imshow(out['reliability'].T.values, aspect='auto', cmap='RdYlGn', vmin=0, vmax=1, interpolation='nearest')
ax.set_yticks(range(len(NAMES))); ax.set_yticklabels(NAMES, fontsize=8)
ticks = np.arange(0, len(test), 24 * 30); ax.set_xticks(ticks); ax.set_xticklabels([str(test.index[t].date()) for t in ticks], fontsize=7)
for e in ev:
    j = NAMES.index(e['ch']); a = e['start']; b = e['start'] + e['len']
    ax.plot([a, b], [j + .46, j + .46], color='k', lw=1.4)
ax.set_title('Sensor reliability score (green=healthy, red=distrusted). Black bars = injected faults (ground truth)')
plt.colorbar(im, ax=ax, pad=0.01); plt.tight_layout(); plt.savefig('results/fig1_reliability.png', dpi=130); plt.close()
# fig2: reconstruction examples
def pick(kind, ch):
    return next(e for e in ev if e['kind'] == kind and e['ch'] == ch) if any(e['kind'] == kind and e['ch'] == ch for e in ev) else next(e for e in ev if e['kind'] == kind)
sel = [pick('dropout', 'TEMP'), pick('stuck', 'PM2.5'), pick('noise', 'DEWP'), pick('dropout_bias', 'NO2')]
fig, axs = plt.subplots(2, 2, figsize=(13, 7))
for ax, e in zip(axs.ravel(), sel):
    c = e['ch']; a = max(e['start'] - 48, 0); b = min(e['start'] + e['len'] + 24 * 4, len(test)); sl = slice(a, b)
    t = test.index[sl]
    ax.fill_between(t, out['lo'][c].values[sl], out['hi'][c].values[sl], color='tab:blue', alpha=.2, label='90% interval')
    ax.plot(t, test[c].values[sl], 'k', lw=1, label='true (hidden from system)')
    ax.plot(t, obs[c].values[sl], color='tab:red', lw=1, alpha=.8, label='sensor reading (faulty)')
    f = out['flagged'][c].values[sl]
    ax.plot(t, np.where(f, out['inferred'][c].values[sl], np.nan), color='tab:blue', lw=1.6, label='SenseFusion inferred')
    ax.set_title(f"{c}: {e['kind']} ({e['len']}h)", fontsize=10); ax.tick_params(labelsize=7)
axs[0, 0].legend(fontsize=7); plt.tight_layout(); plt.savefig('results/fig2_reconstruction.png', dpi=130); plt.close()
# fig3: metrics bars
r = json.load(open('results/metrics.json'))['reconstruction_RMSE_raw_units_by_fault']
kinds = list(r); names = ['raw_sensor', 'last_good_value (oracle)', 'hour_of_day_mean', 'SenseFusion']
fig, ax = plt.subplots(figsize=(11, 4)); w = .2
for i, nm in enumerate(names):
    ax.bar(np.arange(len(kinds)) + i * w, [r[k].get(nm + '_nRMSE') or 0 for k in kinds], w, label=nm)
ax.set_xticks(np.arange(len(kinds)) + 1.5 * w); ax.set_xticklabels(kinds); ax.set_ylabel('RMSE / channel std (lower is better)')
ax.set_title('Error on faulty rows vs baselines (dropout has no raw reading)'); ax.legend(fontsize=8); plt.tight_layout(); plt.savefig('results/fig3_error.png', dpi=130)
