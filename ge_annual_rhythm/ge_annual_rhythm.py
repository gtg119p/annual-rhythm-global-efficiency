"""Annual rhythm of global efficiency in Kirby (weekly, 2009-2013) and SIMON (2014-2018).

Global efficiency (GE): per session, Pearson correlation matrix of ROI time series, binarised at a
fixed edge density (top 5, 10, 15, 20 % of edges), unweighted shortest paths; GE = mean of 1/d over
all ordered pairs. Session GE = mean over the four densities.

Annual model (cosinor): GE ~ nuisance + sin(2*pi*doy/365.25) + cos(2*pi*doy/365.25).
F-test on the two annual terms; circular-shift null: the annual regressors are shifted by
k = 1..n-1 sessions and F recomputed; shift p = (1 + #(F_null >= F)) / n.
Peak date = phase of the fitted sinusoid. Partial eta^2 = 2F / (2F + df_resid).

Kirby nuisance: intercept, linear + quadratic session time, z(mean FD), z(max FD), z(DVARS), day-of-week dummies.
Kirby exclusion: mean FD > 0.5 mm (154 of 156 sessions kept).
SIMON nuisance: intercept, linear time, mean FD, manufacturer dummies, log(number of volumes),
number of empty regions (regions with zero/NaN signal in that session; GE uses the remaining regions).
SIMON alternative: scanner model (13 models) as fixed effect instead of manufacturer and empty regions.
Pooled: GE z-scored within dataset, dataset-specific nuisance blocks, one common annual term;
heterogeneity test = dataset x (sin, cos) interaction.

Usage:  python ge_annual_rhythm.py          (edit the paths below)
Outputs: ge_per_session_kirby.csv, ge_per_session_simon.csv, ge_annual_results.csv
If a time-series or SIMON file is missing, the script reads global efficiency from the per-session
CSV files in OUT (supplied with this script) and runs the statistics only.
"""
import glob, os
import numpy as np, pandas as pd, scipy.io as sio, scipy.stats as st
from scipy.sparse.csgraph import shortest_path

# ---------------- paths (edit) ----------------
ROOT = r'Z:/Ranga/Other_projects/Poldrack_fMRI_studies'   # folder holding Kirby_data and SIMON_data
KIRBY_TS = {'CC200': (ROOT + '/Kirby_data/_FINAL/ROI time series data/ts_cc200_all.mat', 'ts_cc200_all'),
            'Power272': (ROOT + '/Kirby_data/_FINAL/ROI time series data/ts_pp272_all.mat', 'ts_pp272_all')}
KIRBY_MOTION = 'motion.csv'   # columns: Date (DD-MM-YYYY or YYYY-MM-DD), Mean FD, Max FD, DVARS_BET; one row per session, same order as the .mat files
SIMON_TS = {'CC200': (ROOT + '/SIMON_data/_FINAL/ROI time series data/ts_cc200_all_study1.mat', 'ts_cc200_all_study1'),
            'Power272': (ROOT + '/SIMON_data/ts_pp272_all_study1.mat', 'ts_pp272_all_study1')}
SIMON_PHENO = ROOT + '/SIMON_data/SIMON_pheno_final_oct2020.xlsx'
SIMON_CONF = ROOT + '/SIMON_data/data'          # ses-*/*confounds.tsv with an FD column
DENSITIES = (0.05, 0.10, 0.15, 0.20)
OUT = '.'


# ---------------- global efficiency ----------------
def global_efficiency(ts, densities=DENSITIES, keep_empty=False):
    """ts: time x regions. Regions with zero variance or NaN ('empty') are dropped; with keep_empty=True
    they stay in the graph as isolated nodes (sensitivity check). Returns (GE, n_empty)."""
    ts = np.asarray(ts, float)
    good = np.isfinite(ts).all(0) & (ts.std(0) > 0)
    if keep_empty:
        C = np.zeros((ts.shape[1],) * 2); C[np.ix_(good, good)] = np.corrcoef(ts[:, good].T)
    else:
        C = np.corrcoef(ts[:, good].T)
    n = C.shape[0]
    iu = np.triu_indices(n, 1); v = C[iu]; order = np.sort(v)[::-1]; out = []
    for d in densities:
        thr = order[int(round(d * len(v))) - 1]
        A = np.zeros((n, n)); A[iu] = (v >= thr); A = A + A.T
        D = shortest_path(A, unweighted=True, directed=False)
        np.fill_diagonal(D, np.inf); out.append((1 / D).sum() / (n * (n - 1)))
    return float(np.mean(out)), int((~good).sum())


# ---------------- cosinor with circular-shift null ----------------
def _F(y, N, S):
    X = np.column_stack([N, S])
    r0 = y - N @ np.linalg.lstsq(N, y, rcond=None)[0]
    b = np.linalg.lstsq(X, y, rcond=None)[0]; r1 = y - X @ b
    df = len(y) - np.linalg.matrix_rank(X)
    return ((r0 @ r0 - r1 @ r1) / S.shape[1]) / ((r1 @ r1) / df), df, b[-S.shape[1]:]


def cosinor(y, N, doy, shift_null=True):
    S = np.column_stack([np.sin(2 * np.pi * doy / 365.25), np.cos(2 * np.pi * doy / 365.25)])
    F, df, (a, c) = _F(y, N, S)
    res = dict(F=F, df1=2, df2=df, p=st.f.sf(F, 2, df), eta2=2 * F / (2 * F + df),
               amplitude=float(np.hypot(a, c)),
               peak=(pd.Timestamp('2011-01-01') + pd.Timedelta(days=float((np.arctan2(a, c) * 365.25 / (2 * np.pi)) % 365.25) - 1)).strftime('%d %b'))
    if shift_null:
        n = len(y); Fn = np.array([_F(y, N, np.roll(S, k, 0))[0] for k in range(1, n)])
        res['shift_p'] = (1 + (Fn >= F).sum()) / n
    return res


def z(v): v = np.asarray(v, float); return (v - v.mean()) / v.std()


# ---------------- Kirby ----------------
def kirby():
    mot = pd.read_csv(KIRBY_MOTION)
    mot['date'] = pd.to_datetime(mot['Date'], dayfirst=True)
    keep = (mot['Mean FD'] <= 0.5).values
    m = mot[keep].reset_index(drop=True); n = len(m)
    t = (m.date - m.date.min()).dt.days.values / 365.25; tc = t - t.mean()
    dow = m.date.dt.dayofweek.values
    N = np.column_stack([np.ones(n), tc, tc ** 2 - (tc ** 2).mean(), z(m['Mean FD']), z(m['Max FD']), z(m['DVARS_BET'])]
                        + [(dow == k).astype(float) for k in sorted(set(dow))[1:]])
    doy = m.date.dt.dayofyear.values
    tab = pd.DataFrame({'date': m.date.dt.strftime('%Y-%m-%d'), 'mean_FD': m['Mean FD']})
    rows = []
    prev = os.path.join(OUT, 'ge_per_session_kirby.csv')
    for atlas, (fn, key) in KIRBY_TS.items():
        if os.path.exists(fn):
            ts = sio.loadmat(fn)[key][:, :, keep]
            tab['GE_' + atlas] = [global_efficiency(ts[:, :, s])[0] for s in range(n)]
        else:   # no time-series file: use the supplied per-session values
            print(f'{fn} not found; reading GE_{atlas} from {prev}')
            tab['GE_' + atlas] = pd.read_csv(prev).set_index('date').loc[tab['date'], 'GE_' + atlas].values
        rows.append(dict(dataset='Kirby', atlas=atlas, model='time + motion + weekday', n=n, **cosinor(tab['GE_' + atlas].values, N, doy)))
        rows.append(dict(dataset='Kirby', atlas=atlas, model='no motion covariates', n=n,
                         **cosinor(tab['GE_' + atlas].values, np.delete(N, [3, 4, 5], 1), doy, shift_null=False)))
        blocks = np.where(m.date.dt.year <= 2010, 2010, m.date.dt.year)
        for y in (2010, 2011, 2012):     # Dec 2009-2010, 2011, 2012 (2013 has 21 sessions, Jan-Jul only)
            i = blocks == y
            rows.append(dict(dataset='Kirby', atlas=atlas, model=f'{"Dec 2009-2010" if y == 2010 else y} only (motion covariates)', n=int(i.sum()),
                             **cosinor(tab['GE_' + atlas].values[i], N[i][:, [0, 3, 4, 5]], doy[i], shift_null=False)))
    tab.to_csv(os.path.join(OUT, 'ge_per_session_kirby.csv'), index=False)
    return tab, N, doy, rows


# ---------------- SIMON ----------------
def simon_fd(session):
    nums = session.replace('ses-', '').split('-')
    fd = []
    for s in nums:
        for d in glob.glob(os.path.join(SIMON_CONF, f'ses-{s}*')):
            for f in glob.glob(os.path.join(d, '*confounds.tsv')):
                fd.append(pd.read_csv(f, sep='\t')['FD'].values[:-1])
    return float(np.nanmean(np.concatenate(fd))) if fd else np.nan


def simon():
    prev = os.path.join(OUT, 'ge_per_session_simon.csv')
    use_csv = not os.path.exists(SIMON_PHENO)
    if use_csv:   # no SIMON source files: use the supplied per-session table
        print(f'{SIMON_PHENO} not found; using {prev}')
        P = pd.read_csv(prev)
        ph = pd.DataFrame({'Acq_date': P['date'], 'Session': P['session'], 'manufacturer': P['manufacturer'],
                           'man_model_name': P['model'], 'No. of timepoints': P['volumes'], 'mean_FD': P['mean_FD']})
    else:
        ph = pd.read_excel(SIMON_PHENO)
    ph['date'] = pd.to_datetime(ph['Acq_date']); n = len(ph)
    if not use_csv:
        ph['mean_FD'] = [simon_fd(s) for s in ph['Session']]
    t = (ph.date - ph.date.min()).dt.days.values / 365.25
    doy = ph.date.dt.dayofyear.values
    man = pd.get_dummies(ph['manufacturer'], drop_first=True).values.astype(float)
    mod = pd.get_dummies(ph['man_model_name'], drop_first=True).values.astype(float)
    tab = pd.DataFrame({'date': ph.date.dt.strftime('%Y-%m-%d'), 'session': ph['Session'], 'manufacturer': ph['manufacturer'],
                        'model': ph['man_model_name'], 'mean_FD': ph['mean_FD'], 'volumes': ph['No. of timepoints']})
    rows = []; Ns = {}
    for atlas, (fn, key) in SIMON_TS.items():
        if use_csv:
            for c in ('GE_', 'empty_', 'GEkeepempty_'): tab[c + atlas] = P[c + atlas].values
        else:
            cells = sio.loadmat(fn)[key]
            g = [global_efficiency(cells[i, 0]) for i in range(n)]
            tab['GE_' + atlas] = [x[0] for x in g]; tab['empty_' + atlas] = [x[1] for x in g]
            tab['GEkeepempty_' + atlas] = [global_efficiency(cells[i, 0], keep_empty=True)[0] for i in range(n)]
        base = [np.ones(n), t - t.mean(), z(ph['mean_FD']), z(np.log(ph['No. of timepoints'].astype(float)))]
        N1 = np.column_stack(base + [man, tab['empty_' + atlas].values]); Ns[atlas] = N1
        N2 = np.column_stack(base + [mod])
        rows.append(dict(dataset='SIMON', atlas=atlas, model='time + FD + manufacturer + log volumes + empty regions', n=n,
                         **cosinor(tab['GE_' + atlas].values, N1, doy)))
        rows.append(dict(dataset='SIMON', atlas=atlas, model='time + FD + log volumes + scanner model (fixed effect)', n=n,
                         **cosinor(tab['GE_' + atlas].values, N2, doy, shift_null=False)))
        ge0 = tab['GEkeepempty_' + atlas].values
        rows.append(dict(dataset='SIMON', atlas=atlas, model='sensitivity: empty regions kept as isolated nodes (manufacturer model)', n=n,
                         **cosinor(np.array(ge0), N1, doy)))
    tab.to_csv(os.path.join(OUT, 'ge_per_session_simon.csv'), index=False)
    return tab, Ns, doy, rows


# ---------------- pooled ----------------
def pooled(kt, NK, dk, st_, NS, ds):
    rows = []
    for atlas in KIRBY_TS:
        y = np.concatenate([z(kt['GE_' + atlas]), z(st_['GE_' + atlas])])
        nk, ns = len(kt), len(st_)
        N = np.zeros((nk + ns, NK.shape[1] + NS[atlas].shape[1]))
        N[:nk, :NK.shape[1]] = NK; N[nk:, NK.shape[1]:] = NS[atlas]
        doy = np.concatenate([dk, ds])
        rows.append(dict(dataset='Kirby + SIMON', atlas=atlas, model='dataset-specific nuisance, common annual term', n=nk + ns,
                         **cosinor(y, N, doy)))
        S = np.column_stack([np.sin(2 * np.pi * doy / 365.25), np.cos(2 * np.pi * doy / 365.25)])
        isS = np.r_[np.zeros(nk), np.ones(ns)][:, None]
        F, df, _ = _F(y, np.column_stack([N, S]), S * isS)
        rows.append(dict(dataset='Kirby + SIMON', atlas=atlas, model='test: datasets differ in amplitude/phase', n=nk + ns,
                         F=F, df1=2, df2=df, p=st.f.sf(F, 2, df)))
    return rows


if __name__ == '__main__':
    kt, NK, dk, r1 = kirby()
    stab, NS, ds, r2 = simon()
    r3 = pooled(kt, NK, dk, stab, NS, ds)
    R = pd.DataFrame(r1 + r2 + r3)
    R.to_csv(os.path.join(OUT, 'ge_annual_results.csv'), index=False)
    pd.set_option('display.width', 250); pd.set_option('display.float_format', lambda x: '%.4g' % x)
    print(R.to_string(index=False))
