"""SenseFusion demo: kill a sensor and watch the system detect it, rate reliability and reconstruct it.
Run:  streamlit run app.py"""
import sys, joblib, numpy as np, pandas as pd, streamlit as st
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
sys.path.insert(0, '.')
from sensefusion import inject_faults, CHANNELS
from sensefusion.core import NAMES

st.set_page_config(page_title='SenseFusion', layout='wide')
st.title('SenseFusion: self-healing sensor network')
st.caption('13 sensors, 3 types (particulate, gas, meteorological) from 3 Beijing stations. Public UCI Beijing Multi-Site Air-Quality data.')

@st.cache_resource
def load():
    m = joblib.load('models/21-sensefusion.joblib')
    p = pd.read_csv('data/test_panel.csv', index_col=0, parse_dates=True)
    return m, p
m, panel = load()

with st.sidebar:
    st.header('Break a sensor')
    ch = st.multiselect('Sensors to fail', NAMES, default=['PM2.5'])
    kind = st.selectbox('Fault', ['dropout', 'stuck', 'drift', 'noise', 'dropout_bias'],
                        help='dropout_bias = sensor comes back with a constant offset (tests recalibration)')
    day = st.slider('Fault starts (day index in test window)', 3, 200, 60)
    hours = st.slider('Duration (hours)', 24, 144, 72)
    recal = st.checkbox('Recalibrate on return', True)

start = day * 24
a, b = max(start - 72, 0), min(start + hours + 24 * 9, len(panel))
win = panel.iloc[a:b]
events = [dict(ch=c, kind=kind, start=start - a, len=hours) for c in ch]
obs, fault = inject_faults(win, events, seed=3)
out = m.run(obs, recalibrate=recal)

cols = st.columns(3)
fl = out['flagged']
cols[0].metric('Sensors flagged at end of fault', int(fl.iloc[start - a + hours - 1].sum()))
cols[1].metric('Mean reliability of failed sensors during fault', f"{out['reliability'].iloc[start-a:start-a+hours][ch].values.mean():.2f}" if ch else '-')
if ch:
    tr = win[ch].iloc[start - a:start - a + hours].values
    fu = out['fused'][ch].iloc[start - a:start - a + hours].values
    cols[2].metric('Reconstruction error (RMSE / std)', f"{np.sqrt(np.nanmean(((fu - tr) / win[ch].std().values) ** 2)):.2f}")

for c in ch:
    fig, ax = plt.subplots(2, 1, figsize=(11, 5), sharex=True, gridspec_kw={'height_ratios': [3, 1]})
    t = win.index
    ax[0].fill_between(t, out['lo'][c], out['hi'][c], color='tab:blue', alpha=.2, label='90% interval')
    ax[0].plot(t, win[c], 'k', lw=1, label='true value')
    ax[0].plot(t, obs[c], color='tab:red', lw=1, label='sensor reading')
    ax[0].plot(t, np.where(fl[c], out['inferred'][c], np.nan), color='tab:blue', lw=1.8, label='inferred (labelled)')
    ax[0].set_title(f'{c} ({CHANNELS[c][0]})'); ax[0].legend(fontsize=7)
    ax[1].plot(t, out['reliability'][c], color='tab:green'); ax[1].set_ylim(0, 1.05); ax[1].set_ylabel('reliability')
    st.pyplot(fig)
st.subheader('Fused output with provenance (last 24h of window)')
last = out['fused'].tail(24).copy()
lab = out['flagged'].tail(24).replace({True: 'INFERRED', False: 'observed'})
st.dataframe(last.round(1).astype(str) + ' ' + lab.astype(str).radd('(').add(')'))
