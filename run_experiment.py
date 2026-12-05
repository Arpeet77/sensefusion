import sys, json, joblib, numpy as np, pandas as pd
sys.path.insert(0, '.')
from sensefusion import *
from sensefusion.core import make_schedule, NAMES, CHANNELS

P = load_panel('data/raw')
m = SenseFusion(n_trees=150, clip=float(sys.argv[1]) if len(sys.argv)>1 else 4.0, thr_q=float(sys.argv[2]) if len(sys.argv)>2 else 0.995).fit(P, ('2013-03-01', '2015-06-30'), ('2015-07-01', '2016-06-30'))
joblib.dump(m, 'models/21-sensefusion.joblib', compress=3)
test = P.loc['2016-07-01':'2017-02-28']
test.to_csv('data/test_panel.csv')
ev = make_schedule(test.index, seed=1)
obs, fault = inject_faults(test, ev)
out = m.run(obs)
clean_out = m.run(test)
json.dump(ev, open('results/events.json', 'w'), indent=1)
out['flagged'].to_pickle('/tmp/flag.pkl')

res = {}
valid = test.notna(); SD = test.std()
kinds = {}
for e in ev:
    kinds.setdefault(e['kind'], []).append(e)
# detection
det = {}
for k, es in kinds.items():
    hit, delays = 0, []
    for e in es:
        a, b = e['start'], min(e['start'] + e['len'], len(test))
        f = out['flagged'][e['ch']].values
        w = np.where(f[a:b])[0]
        if len(w): hit += 1; delays.append(int(w[0]))
    det[k] = dict(events=len(es), detected=hit, median_delay_h=float(np.median(delays)) if delays else None)
res['detection_event_level'] = det
nf = ~fault & valid
res['false_flag_rate_clean_rows_with_faults_elsewhere'] = float(out['flagged'].values[nf.values].mean())
res['false_flag_rate_fully_clean_run'] = float(clean_out['flagged'].values[valid.values].mean())
# sample recall for non-dropout faults
nd = pd.DataFrame(False, index=test.index, columns=NAMES)
for e in ev:
    if e['kind'] in ('stuck', 'drift', 'noise'):
        nd.iloc[e['start']:e['start'] + e['len'], nd.columns.get_loc(e['ch'])] = True
res['sample_recall_stuck_drift_noise'] = float(out['flagged'].values[nd.values].mean())
# reconstruction on faulty rows
def rmse(a, b): 
    d = (a - b); d = d[~np.isnan(d)]; return float(np.sqrt((d ** 2).mean())) if len(d) else None
rec = {}
for k in KINDS if (KINDS := ['stuck', 'drift', 'noise', 'dropout', 'dropout_bias']) else []:
    rows = {'raw_sensor': [], 'last_good_value (oracle)': [], 'hour_of_day_mean': [], 'SenseFusion': []}
    cov, wid, nrow = [], [], 0
    for e in kinds.get(k, []):
        c = e['ch']; a, b = e['start'], min(e['start'] + e['len'], len(test)); col = test.columns.get_loc(c)
        tr = test[c].values[a:b]
        okr = ~np.isnan(tr)
        if k == 'dropout_bias': b = e.get('bias_end', b); tr = test[c].values[a:b]; okr = ~np.isnan(tr)
        rawv = obs[c].values[a:b]
        lg = test[c].values[a - 1]
        hod = m.hod[c].reindex(test.index.hour[a:b]).values
        fu = out['fused'][c].values[a:b]
        for nm, v in (('raw_sensor', rawv), ('last_good_value (oracle)', np.full(len(tr), lg)), ('hour_of_day_mean', hod), ('SenseFusion', fu)):
            rows[nm].append(((v - tr) / SD[c])[okr])
        fl = out['flagged'][c].values[a:b] & okr
        lo, hi = out['lo'][c].values[a:b], out['hi'][c].values[a:b]
        cov.append(((tr >= lo) & (tr <= hi))[fl]); wid.append(((hi - lo) / SD[c])[fl]); nrow += okr.sum()
    r = {}
    for nm, l in rows.items():
        d = np.concatenate(l) if l else np.array([np.nan]); d = d[~np.isnan(d)]
        r[nm + '_nRMSE'] = float(np.sqrt((d ** 2).mean())) if len(d) else None
    cv = np.concatenate(cov) if cov else np.array([]); r['interval_coverage_on_inferred_rows'] = float(cv.mean()) if len(cv) else None
    r['rows'] = int(nrow)
    rec[k] = r
res['reconstruction_RMSE_raw_units_by_fault'] = rec
# overall (all rows where flagged and truth valid)
msk = (out['flagged'] & valid).values
tr = test.values[msk]
res['overall_flagged_rows'] = int(msk.sum())
res['overall_coverage_flagged_rows'] = float(((tr >= out['lo'].values[msk]) & (tr <= out['hi'].values[msk])).mean())
res['overall_mean_interval_width_over_channel_std'] = float(np.mean([(out['hi'][c] - out['lo'][c])[out['flagged'][c] & valid[c]].mean() / test[c].std() for c in NAMES]))
# per-type uncertainty-eval on all test rows (random mask 20%), nominal 90%
rng = np.random.default_rng(5)
from sensefusion.core import _tf
T = _tf(test); cv = {}
for c in NAMES:
    hid = rng.random(T.shape) < 0.2
    X = m._X(T, hid, c, T.index); pr = m.models[c].predict(X)
    sh = np.maximum(m.smodels[c].predict(np.c_[X, pr]), 0.05 * m.sc[c])
    y = T[c].values; ok = ~np.isnan(y)
    cv[c] = float((np.abs(y - pr) <= m.q[c] * sh)[ok].mean())
res['heldout_interval_coverage_20pct_input_masking_nominal_90'] = cv
# R2 / RMSE of cross-sensor inference with ALL other sensors healthy
inf = {}
for c in NAMES:
    pr = _inv = None
    prT = m._predT(T, np.zeros(T.shape, bool), c, T.index)
    from sensefusion.core import _inv as inv
    p = inv(prT, c); y = test[c].values; ok = ~np.isnan(y)
    inf[c] = dict(rmse=float(np.sqrt(np.mean((p[ok] - y[ok]) ** 2))), r2=float(1 - np.sum((p[ok] - y[ok]) ** 2) / np.sum((y[ok] - y[ok].mean()) ** 2)),
                  hour_mean_rmse=float(np.sqrt(np.nanmean((m.hod[c].reindex(test.index.hour).values - y) ** 2))))
res['cross_sensor_inference_all_healthy'] = inf
res['thresholds'] = m.thr
json.dump(res, open('results/metrics.json', 'w'), indent=1)
print(json.dumps({k: v for k, v in res.items() if k not in ('cross_sensor_inference_all_healthy', 'thresholds')}, indent=1))

# ---- recalibration on sensor return (post-dropout persistent bias window) ----
out_nr = m.run(obs, recalibrate=False)
rr = {'raw_returned_sensor': [], 'fused_without_recalibration': [], 'fused_with_recalibration': []}
fl_w, fl_n = [], []
for e in ev:
    if e['kind'] != 'dropout_bias': continue
    c = e['ch']; a = e['start'] + e['len']; b = e['bias_end']
    tr = test[c].values[a:b]; ok = ~np.isnan(tr)
    for nm, v in (('raw_returned_sensor', obs[c].values[a:b]), ('fused_without_recalibration', out_nr['fused'][c].values[a:b]), ('fused_with_recalibration', out['fused'][c].values[a:b])):
        rr[nm].append(((v - tr) / SD[c])[ok])
    fl_w.append(out['flagged'][c].values[a:b].mean()); fl_n.append(out_nr['flagged'][c].values[a:b].mean())
R = {k + '_nRMSE': float(np.sqrt(np.nanmean(np.concatenate(v) ** 2))) for k, v in rr.items()}
R['windows'] = len(fl_w)
R['share_of_window_still_flagged_with_recal'] = float(np.mean(fl_w))
R['share_of_window_still_flagged_without_recal'] = float(np.mean(fl_n))
res['recalibration_after_return'] = R
json.dump(res, open('results/metrics.json', 'w'), indent=1)
print(json.dumps(R, indent=1))
