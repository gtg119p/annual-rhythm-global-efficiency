"""Shared functions: data loading, global efficiency, cosinor with circular-shift null.

Paths are set in config.py (or by the environment variables listed there).
"""
import glob
import os

import numpy as np
import pandas as pd
import scipy.io as sio
import scipy.stats as st
from scipy.sparse.csgraph import shortest_path

import config as C

DENSITIES = (0.05, 0.10, 0.15, 0.20)
YEAR = 365.25


# ---------------------------------------------------------------- graph measures
def corr(ts):
    """Pearson correlation of regions (columns) with zero-variance/NaN regions removed.
    Returns (C, good_mask)."""
    ts = np.asarray(ts, float)
    good = np.isfinite(ts).all(0) & (ts.std(0) > 0)
    return np.corrcoef(ts[:, good].T), good


def binarise(Cm, d):
    n = Cm.shape[0]
    iu = np.triu_indices(n, 1)
    v = Cm[iu]
    thr = np.sort(v)[::-1][int(round(d * len(v))) - 1]
    A = np.zeros((n, n))
    A[iu] = v >= thr
    return A + A.T


def efficiency_from_adj(A):
    n = A.shape[0]
    D = shortest_path(A, unweighted=True, directed=False)
    np.fill_diagonal(D, np.inf)
    return (1 / D).sum() / (n * (n - 1))


def clustering_from_adj(A):
    k = A.sum(1)
    tri = np.diag(A @ A @ A) / 2
    with np.errstate(invalid='ignore', divide='ignore'):
        c = np.where(k > 1, 2 * tri / (k * (k - 1)), 0.0)
    return c.mean()


def global_efficiency(ts, densities=DENSITIES, keep_empty=False, per_density=False):
    """Mean over densities of binary global efficiency (Latora & Marchiori 2001).
    Regions with zero variance or NaN ('empty') are dropped; with keep_empty=True they stay as
    isolated nodes. Returns (GE, n_empty) or (list per density, n_empty)."""
    ts = np.asarray(ts, float)
    Cg, good = corr(ts)
    if keep_empty:
        Cm = np.zeros((ts.shape[1],) * 2)
        Cm[np.ix_(good, good)] = Cg
    else:
        Cm = Cg
    vals = [efficiency_from_adj(binarise(Cm, d)) for d in densities]
    return (vals if per_density else float(np.mean(vals))), int((~good).sum())


def graph_measures_from_corr(Cm, densities=DENSITIES):
    ge, cc = [], []
    for d in densities:
        A = binarise(Cm, d)
        ge.append(efficiency_from_adj(A))
        cc.append(clustering_from_adj(A))
    return float(np.mean(ge)), float(np.mean(cc))


# ---------------------------------------------------------------- cosinor
def annual(doy):
    doy = np.asarray(doy, float)
    return np.column_stack([np.sin(2 * np.pi * doy / YEAR), np.cos(2 * np.pi * doy / YEAR)])


def _F(y, N, S):
    X = np.column_stack([N, S])
    r0 = y - N @ np.linalg.lstsq(N, y, rcond=None)[0]
    b = np.linalg.lstsq(X, y, rcond=None)[0]
    r1 = y - X @ b
    df = len(y) - np.linalg.matrix_rank(X)
    return ((r0 @ r0 - r1 @ r1) / S.shape[1]) / ((r1 @ r1) / df), df, b[-S.shape[1]:]


def peak_date(a, c):
    day = float((np.arctan2(a, c) * YEAR / (2 * np.pi)) % YEAR)
    return (pd.Timestamp('2011-01-01') + pd.Timedelta(days=day - 1)).strftime('%d %b'), day


def cosinor(y, N, doy, shift_null=True):
    """F-test of the annual sine/cosine pair given nuisance matrix N (with intercept).
    Circular-shift null: annual regressors shifted by k = 1..n-1 sessions; p = (1 + #F_k >= F)/n."""
    y = np.asarray(y, float)
    S = annual(doy)
    F, df, (a, c) = _F(y, N, S)
    pk, day = peak_date(a, c)
    res = dict(F=F, df1=2, df2=df, p=st.f.sf(F, 2, df), eta2=2 * F / (2 * F + df),
               amplitude=float(np.hypot(a, c)), peak=pk, peak_doy=day)
    if shift_null:
        n = len(y)
        Fn = np.array([_F(y, N, np.roll(S, k, 0))[0] for k in range(1, n)])
        res['shift_p'] = (1 + (Fn >= F).sum()) / n
    return res


def bootstrap_peak(y, N, doy, n_boot=5000, seed=0):
    """95% interval of the peak date by resampling sessions with replacement (circular)."""
    rng = np.random.default_rng(seed)
    S = annual(doy)
    X = np.column_stack([N, S])
    days = []
    for _ in range(n_boot):
        i = rng.integers(0, len(y), len(y))
        b = np.linalg.lstsq(X[i], y[i], rcond=None)[0]
        days.append(float((np.arctan2(b[-2], b[-1]) * YEAR / (2 * np.pi)) % YEAR))
    days = np.array(days)
    _, centre = peak_date(*np.linalg.lstsq(X, y, rcond=None)[0][-2:])
    dev = (days - centre + YEAR / 2) % YEAR - YEAR / 2          # deviations around the point estimate
    lo, hi = np.percentile(dev, [2.5, 97.5])
    f = lambda d: (pd.Timestamp('2011-01-01') + pd.Timedelta(days=(centre + d) % YEAR - 1)).strftime('%d %b')
    return f(lo), f(hi)


def z(v):
    v = np.asarray(v, float)
    return (v - v.mean()) / v.std()


# ---------------------------------------------------------------- Kirby
def kirby_sessions():
    """Motion table (one row per session, same order as the .mat files), exclusion mask, nuisance."""
    mot = pd.read_csv(C.KIRBY_MOTION)
    mot['date'] = pd.to_datetime(mot['Date'], dayfirst=True)
    keep = (mot['Mean FD'] <= 0.5).values
    m = mot[keep].reset_index(drop=True)
    return mot, keep, m


def kirby_nuisance(m, motion=True):
    n = len(m)
    t = (m.date - m.date.min()).dt.days.values / YEAR
    tc = t - t.mean()
    dow = m.date.dt.dayofweek.values
    cols = [np.ones(n), tc, tc ** 2 - (tc ** 2).mean()]
    if motion:
        cols += [z(m['Mean FD']), z(m['Max FD']), z(m['DVARS_BET'])]
    cols += [(dow == k).astype(float) for k in sorted(set(dow))[1:]]
    return np.column_stack(cols)


def kirby_blocks(m):
    """Year blocks: Dec 2009-2010, 2011, 2012, Jan-Jun 2013."""
    return np.where(m.date.dt.year <= 2010, 2010, m.date.dt.year)


def kirby_ts(atlas, keep=None):
    fn, key = C.KIRBY_TS[atlas]
    ts = sio.loadmat(fn)[key]                       # time x regions x sessions
    return ts if keep is None else ts[:, :, keep]


# ---------------------------------------------------------------- SIMON
def simon_fd(session):
    fd = []
    for s in session.replace('ses-', '').split('-'):
        for d in sorted(glob.glob(os.path.join(C.SIMON_CONF, f'ses-{s}*'))):
            for f in glob.glob(os.path.join(d, '*confounds.tsv')):
                fd.append(pd.read_csv(f, sep='\t')['FD'].values[:-1])
    return float(np.nanmean(np.concatenate(fd))) if fd else np.nan


def simon_sessions():
    ph = pd.read_excel(C.SIMON_PHENO)
    ph['date'] = pd.to_datetime(ph['Acq_date'])
    ph['mean_FD'] = [simon_fd(s) for s in ph['Session']]
    return ph


def simon_cells(atlas):
    fn, key = C.SIMON_TS[atlas]
    cells = sio.loadmat(fn)[key]
    return [cells[i, 0] for i in range(cells.shape[0])]


def simon_nuisance(ph, n_empty, model=False):
    n = len(ph)
    t = (ph.date - ph.date.min()).dt.days.values / YEAR
    base = [np.ones(n), t - t.mean(), z(ph['mean_FD']), z(np.log(ph['No. of timepoints'].astype(float)))]
    if model:
        return np.column_stack(base + [pd.get_dummies(ph['man_model_name'], drop_first=True).values.astype(float)])
    man = pd.get_dummies(ph['manufacturer'], drop_first=True).values.astype(float)
    return np.column_stack(base + [man, np.asarray(n_empty, float)])


def fisher_edges(ts):
    """Upper-triangle Fisher-z edges of one session (time x regions)."""
    Cm = np.corrcoef(np.asarray(ts, float).T)
    iu = np.triu_indices(Cm.shape[0], 1)
    return np.arctanh(np.clip(Cm[iu], -0.999999, 0.999999))


def out(name):
    os.makedirs(C.RESULTS, exist_ok=True)
    return os.path.join(C.RESULTS, name)
