"""SenseFusion: sensor-health monitoring, reconstruction with uncertainty and
recalibration for a multi-modal sensor network (UCI Beijing Multi-Site Air Quality).

All code in this package was written from scratch for this hackathon.
Data: public UCI "Beijing Multi-Site Air-Quality Data" (CC BY 4.0).
"""
import os
import numpy as np
import pandas as pd
import xgboost as xgb

# channel -> (sensor type, station, original column)
CHANNELS = {
    "PM2.5": ("particulate", "Aotizhongxin", "PM2.5"),
    "PM10": ("particulate", "Aotizhongxin", "PM10"),
    "D_PM2.5": ("particulate", "Dongsi", "PM2.5"),
    "W_PM2.5": ("particulate", "Wanliu", "PM2.5"),
    "NO2": ("gas", "Aotizhongxin", "NO2"),
    "CO": ("gas", "Aotizhongxin", "CO"),
    "O3": ("gas", "Aotizhongxin", "O3"),
    "D_NO2": ("gas", "Dongsi", "NO2"),
    "W_NO2": ("gas", "Wanliu", "NO2"),
    "TEMP": ("meteo", "Aotizhongxin", "TEMP"),
    "PRES": ("meteo", "Aotizhongxin", "PRES"),
    "DEWP": ("meteo", "Aotizhongxin", "DEWP"),
    "WSPM": ("meteo", "Aotizhongxin", "WSPM"),
}
NAMES = list(CHANNELS)
LOGCH = {"PM2.5", "PM10", "D_PM2.5", "W_PM2.5", "NO2", "CO", "O3", "D_NO2", "W_NO2", "WSPM"}
NONNEG = LOGCH


def load_panel(raw_dir):
    cols = {}
    for st in sorted({v[1] for v in CHANNELS.values()}):
        fn = [f for f in os.listdir(raw_dir) if st in f][0]
        d = pd.read_csv(os.path.join(raw_dir, fn))
        d.index = pd.to_datetime(d[["year", "month", "day", "hour"]])
        for ch, (_, s, col) in CHANNELS.items():
            if s == st:
                cols[ch] = d[col]
    return pd.DataFrame(cols)[NAMES].astype(float)


def _tf(df):
    out = df.copy()
    for c in LOGCH:
        out[c] = np.log1p(out[c].clip(lower=0))
    return out


def _inv(arr, c):
    return np.expm1(arr) if c in LOGCH else arr


def _timefeat(index):
    h = index.hour.values / 24 * 2 * np.pi
    d = index.dayofyear.values / 365.25 * 2 * np.pi
    return np.c_[np.sin(h), np.cos(h), np.sin(d), np.cos(d)]


def _hyst(s, thr, nanm, stuck, clear=0.85):
    st = False
    out = np.zeros(len(s), bool)
    for t in range(len(s)):
        if nanm[t] or stuck[t]:
            st = True
        elif not np.isnan(s[t]):
            if s[t] > thr:
                st = True
            elif s[t] < clear * thr:
                st = False
        out[t] = st
    return out


class SenseFusion:
    def __init__(self, n_trees=120, win=12, seed=0, clip=4.0, thr_q=0.995):
        self.n_trees, self.win, self.seed, self.clip, self.thr_q = n_trees, win, seed, clip, thr_q
        self.scd, self.models, self.smodels, self.q, self.sc, self.thr, self.stuck_ok, self.rawmad = {}, {}, {}, {}, {}, {}, {}, {}
        self.hod = None

    # ---------- features ----------
    def _X(self, T, hidden, c, index):
        a = T.values.copy()
        a[hidden] = np.nan
        j = NAMES.index(c)
        a = np.delete(a, j, axis=1)
        return np.c_[a, _timefeat(index)]

    def _predT(self, T, hidden, c, index):
        return self.models[c].predict(self._X(T, hidden, c, index))

    def _stats(self, r, c, idx):
        """three health statistics from the cross-sensor residual r (transformed units):
        abs level (12h), signed bias (24h), roughness / noise (12h)."""
        w = self.win
        z = np.clip(r / self.sc[c], -self.clip, self.clip)
        zs = pd.Series(z, index=idx)
        sa = zs.abs().rolling(w, min_periods=w // 2).mean().values
        sb = zs.rolling(2 * w, min_periods=w).mean().abs().values
        d = np.clip(zs.diff().abs() / self.scd[c], 0, self.clip)
        sr = d.rolling(w, min_periods=w // 2).mean().values
        return sa, sb, sr

    def _ratio(self, r, c, idx):
        sa, sb, sr = self._stats(r, c, idx)
        t = self.thr[c]
        return np.fmax(np.fmax(sa / t[0], sb / t[1]), sr / t[2])

    # ---------- training / calibration ----------
    def fit(self, panel, train, cal, log=print):
        rng = np.random.default_rng(self.seed)
        P = panel
        Ttr = _tf(P.loc[train[0]:train[1]])
        self.hod = P.loc[train[0]:train[1]].groupby(P.loc[train[0]:train[1]].index.hour).mean()
        for c in NAMES:
            Xs, ys = [], []
            for rep in range(3):
                hid = np.zeros(Ttr.shape, bool)
                if rep:
                    p = rng.uniform(0, 0.5, size=(len(Ttr), 1))
                    hid = rng.random(Ttr.shape) < p
                Xs.append(self._X(Ttr, hid, c, Ttr.index))
                ys.append(Ttr[c].values)
            X, y = np.vstack(Xs), np.concatenate(ys)
            ok = ~np.isnan(y)
            m = xgb.XGBRegressor(n_estimators=self.n_trees, max_depth=6, learning_rate=0.1, subsample=0.8,
                                 colsample_bytree=0.8, tree_method="hist", n_jobs=1, random_state=self.seed)
            m.fit(X[ok], y[ok])
            self.models[c] = m
            log(f"trained {c}")
        # calibration
        Pc = P.loc[cal[0]:cal[1]]
        Tc = _tf(Pc)
        idx = Tc.index
        week = (np.arange(len(Tc)) // (24 * 7)) % 2
        for c in NAMES:
            pr = self._predT(Tc, np.zeros(Tc.shape, bool), c, idx)
            r = Tc[c].values - pr
            sc = 1.4826 * np.nanmedian(np.abs(r - np.nanmedian(r)))
            self.sc[c] = sc
            dd = np.diff(r / sc)
            self.scd[c] = 1.4826 * np.nanmedian(np.abs(dd - np.nanmedian(dd)))
            sa, sb, sr = self._stats(r, c, idx)
            self.thr[c] = [1.1 * float(np.nanquantile(v, self.thr_q)) for v in (sa, sb, sr)]
            x = Pc[c]
            stuck_rate = float(((x.rolling(self.win).std() == 0)).mean())
            self.stuck_ok[c] = stuck_rate < 0.01
            rr = Pc[c].values - _inv(pr, c)
            self.rawmad[c] = 1.4826 * np.nanmedian(np.abs(rr - np.nanmedian(rr)))
            # masked-input conformal
            hid = rng.random(Tc.shape) < 0.2
            X = self._X(Tc, hid, c, idx)
            prm = self.models[c].predict(X)
            res = np.abs(Tc[c].values - prm)
            F = np.c_[X, prm]
            a = (week == 0) & ~np.isnan(res)
            b = (week == 1) & ~np.isnan(res)
            sm = xgb.XGBRegressor(n_estimators=80, max_depth=3, learning_rate=0.1, tree_method="hist", n_jobs=1,
                                  random_state=self.seed)
            sm.fit(F[a], res[a])
            self.smodels[c] = sm
            sb = np.maximum(sm.predict(F[b]), 0.05 * sc)
            score = res[b] / sb
            n = len(score)
            self.q[c] = float(np.quantile(score, min(1, np.ceil((n + 1) * 0.9) / n)))
        log("calibrated")
        return self

    # ---------- inference ----------
    def run(self, obs, iters=3, recalibrate=True):
        obs = obs.copy()
        idx = obs.index
        n = len(obs)
        flagged = pd.DataFrame(False, index=idx, columns=NAMES)
        offset = pd.DataFrame(0.0, index=idx, columns=NAMES)
        nanm = obs.isna()
        for it in range(iters):
            xc = obs - offset
            for c in NONNEG:
                xc[c] = xc[c].clip(lower=0)
            T = _tf(xc)
            hid = (flagged.values | nanm.values)
            new = {}
            S = {}
            preds = {}
            for c in NAMES:
                pr = self._predT(T, hid, c, idx)
                preds[c] = pr
                ratio = self._ratio(T[c].values - pr, c, idx)
                S[c] = ratio
                if self.stuck_ok[c]:
                    stuck = ((xc[c].rolling(self.win).std() == 0) & xc[c].notna()).values
                else:
                    stuck = np.zeros(n, bool)
                new[c] = _hyst(ratio, 1.0, nanm[c].values, stuck)
            flagged = pd.DataFrame(new, index=idx)
            if recalibrate and it < iters - 1:
                for c in NAMES:
                    offset[c] = self._offsets(obs[c].values, preds[c], c)
        # final reconstruction with the last flag state
        xc = obs - offset
        for c in NONNEG:
            xc[c] = xc[c].clip(lower=0)
        T = _tf(xc)
        hid = flagged.values | nanm.values
        inf, lo, hi, rel = {}, {}, {}, {}
        for c in NAMES:
            X = self._X(T, hid, c, idx)
            pr = self.models[c].predict(X)
            sh = np.maximum(self.smodels[c].predict(np.c_[X, pr]), 0.05 * self.sc[c])
            inf[c] = _inv(pr, c)
            lo[c] = _inv(pr - self.q[c] * sh, c)
            hi[c] = _inv(pr + self.q[c] * sh, c)
            if c in NONNEG:
                inf[c] = np.maximum(inf[c], 0)
                lo[c] = np.maximum(lo[c], 0)
            s = pd.Series(S[c], index=idx).ffill().fillna(0).values
            r = 1 / (1 + s ** 3)
            r = np.where(flagged[c].values, np.minimum(r, 0.2), r)
            rel[c] = np.where(nanm[c].values, 0.0, r)
        inf, lo, hi, rel = [pd.DataFrame(d, index=idx) for d in (inf, lo, hi, rel)]
        fused = xc.where(~flagged, inf)
        return dict(flagged=flagged, reliability=rel, inferred=inf, lo=lo, hi=hi, fused=fused,
                    corrected=xc, offset=offset, observed_label=~flagged)

    def _offsets(self, x, pr_T, c, hours=24, minrun=6):
        """Recalibration on return: after a gap >= minrun hours, estimate a constant bias over the first
        `hours` valid hours against the cross-sensor prediction; apply if it exceeds the noise floor."""
        n = len(x)
        off = np.zeros(n)
        nan = np.isnan(x)
        pr = _inv(pr_T, c)
        t = 0
        runs = []
        while t < n:
            if nan[t]:
                s = t
                while t < n and nan[t]:
                    t += 1
                runs.append((s, t))
            else:
                t += 1
        for k, (s, e) in enumerate(runs):
            if e - s < minrun or e >= n:
                continue
            nxt = runs[k + 1][0] if k + 1 < len(runs) else n
            w = np.arange(e, min(e + hours, nxt))
            w = w[~np.isnan(x[w]) & ~np.isnan(pr[w])]
            if len(w) < 8:
                continue
            b = np.median(x[w] - pr[w])
            if abs(b) > 1.0 * self.rawmad[c]:
                off[e:nxt] = b
        return off


# ---------- fault injection (evaluation only) ----------
KINDS = ["stuck", "drift", "noise", "dropout", "dropout_bias"]


def make_schedule(index, seed=1, per_channel=4, spacing=24 * 7):
    rng = np.random.default_rng(seed)
    n = len(index)
    ev = []
    for c in NAMES:
        slots = np.sort(rng.choice(np.arange(24, n - 24 * 14, spacing), size=per_channel, replace=False))
        for s0 in slots:
            kind = KINDS[rng.integers(len(KINDS))]
            L = int(rng.integers(36, 121))
            ev.append(dict(ch=c, kind=kind, start=int(s0 + rng.integers(0, 24)), len=L))
    return ev


def inject_faults(clean, events, seed=2):
    rng = np.random.default_rng(seed)
    obs = clean.copy()
    fault = pd.DataFrame(False, index=clean.index, columns=NAMES)
    sd = clean.std()
    for e in events:
        c, a, L = e["ch"], e["start"], e["len"]
        b = min(a + L, len(clean))
        col = obs.columns.get_loc(c)
        seg = slice(a, b)
        v = obs.iloc[seg, col].values.copy()
        if e["kind"] == "stuck":
            v[:] = obs.iloc[a, col] if not np.isnan(obs.iloc[a, col]) else np.nanmean(v)
        elif e["kind"] == "drift":
            sign = e.get("sign", rng.choice([-1, 1]))
            v = v + sign * 1.5 * sd[c] * np.linspace(0, 1, b - a)
        elif e["kind"] == "noise":
            v = v + rng.normal(0, 0.6 * sd[c], size=b - a)
        elif e["kind"] in ("dropout", "dropout_bias"):
            v[:] = np.nan
        if c in NONNEG:
            v = np.maximum(v, 0)
        obs.iloc[seg, col] = v
        fault.iloc[seg, col] = True
        if e["kind"] == "dropout_bias":
            b2 = min(b + 24 * 7, len(clean))
            bias = rng.choice([-1, 1]) * 0.7 * sd[c]
            w = obs.iloc[b:b2, col].values + bias
            if c in NONNEG:
                w = np.maximum(w, 0)
            obs.iloc[b:b2, col] = w
            fault.iloc[b:b2, col] = True
            e["bias_end"] = b2
            e["bias"] = float(bias)
    return obs, fault
