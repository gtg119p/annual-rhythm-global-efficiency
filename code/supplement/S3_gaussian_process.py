"""Supplementary S3: Gaussian-process decomposition of global efficiency with a non-linear motion model.

Standardised global efficiency ~ GP with an additive kernel:
  annual  : s_a^2 * exp(-2 sin^2(pi |d - d'| / 365.25) / l_a^2)              (periodic, period fixed)
  motion  : s_m^2 * exp(-|x - x'|^2 / (2 l_m^2)) + s_l^2 * x.x'              (z-scored mean FD, max FD, DVARS)
  drift   : s_d^2 * exp(-(t - t')^2 / (2 l_d^2)),  l_d >= 550 days           (Kirby only; or a removed linear+quadratic trend)
  noise   : s_n^2
Hyperparameters maximise the log marginal likelihood (L-BFGS-B, 3 random starts). Evidence for the annual part:
dLogML = logML(full) - logML(without annual), calibrated against 20 circular shifts of the dates.
Shares: variance of each component's posterior mean over sessions / variance of y.
Pooled: one shared annual part, separate motion, drift and noise for each individual.
"""
import os
import sys

import numpy as np
import pandas as pd
from scipy.optimize import minimize

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as K  # noqa: E402

P = K.YEAR


def k_periodic(d, l):
    D = np.abs(d[:, None] - d[None, :])
    return np.exp(-2 * np.sin(np.pi * D / P) ** 2 / l ** 2)


def k_rbf(X, l):
    D2 = ((X[:, None, :] - X[None, :, :]) ** 2).sum(-1)
    return np.exp(-D2 / (2 * l ** 2))


class GP:
    """Additive GP; `groups` gives a dataset label per session (separate motion/drift/noise per group)."""

    def __init__(self, y, doy, mot, t, groups, annual=True, drift=True):
        self.y, self.doy, self.mot, self.t, self.g = y, doy, mot, t, groups
        self.annual, self.drift = annual, drift
        self.G = np.unique(groups)

    def unpack(self, th):
        th = list(th)
        out = {}
        if self.annual:
            out['sa'], out['la'] = np.exp(th.pop(0)), np.exp(th.pop(0))
        for g in self.G:
            out[('sm', g)], out[('lm', g)], out[('sl', g)] = np.exp(th.pop(0)), np.exp(th.pop(0)), np.exp(th.pop(0))
            if self.drift:
                out[('sd', g)], out[('ld', g)] = np.exp(th.pop(0)), 550 + np.exp(th.pop(0))
            out[('sn', g)] = np.exp(th.pop(0))
        return out

    def n_par(self):
        return (2 if self.annual else 0) + len(self.G) * (4 + (2 if self.drift else 0))

    def parts(self, h):
        n = len(self.y)
        Ks = {}
        Ks['annual'] = h['sa'] ** 2 * k_periodic(self.doy, h['la']) if self.annual else np.zeros((n, n))
        Km, Kd, Kn = np.zeros((n, n)), np.zeros((n, n)), np.zeros((n, n))
        for g in self.G:
            w = (self.g == g).astype(float)
            W = np.outer(w, w)
            Km += W * (h[('sm', g)] ** 2 * k_rbf(self.mot, h[('lm', g)]) + h[('sl', g)] ** 2 * self.mot @ self.mot.T)
            if self.drift:
                Kd += W * h[('sd', g)] ** 2 * k_rbf(self.t[:, None], h[('ld', g)])
            Kn += np.diag(w * h[('sn', g)] ** 2)
        Ks['motion'], Ks['drift'], Ks['noise'] = Km, Kd, Kn
        return Ks

    def nlml(self, th):
        Ks = self.parts(self.unpack(th))
        Kt = sum(Ks.values()) + 1e-8 * np.eye(len(self.y))
        try:
            L = np.linalg.cholesky(Kt)
        except np.linalg.LinAlgError:
            return 1e10
        a = np.linalg.solve(L.T, np.linalg.solve(L, self.y))
        return 0.5 * self.y @ a + np.log(np.diag(L)).sum() + 0.5 * len(self.y) * np.log(2 * np.pi)

    def fit(self, starts=3, seed=0):
        rng = np.random.default_rng(seed)
        best = None
        for s in range(starts):
            x0 = rng.normal(-0.5, 0.7, self.n_par())
            r = minimize(self.nlml, x0, method='L-BFGS-B', bounds=[(-6, 4)] * self.n_par())
            if best is None or r.fun < best.fun:
                best = r
        self.th = best.x
        self.logml = -best.fun
        return self

    def components(self):
        Ks = self.parts(self.unpack(self.th))
        Kt = sum(Ks.values()) + 1e-8 * np.eye(len(self.y))
        a = np.linalg.solve(Kt, self.y)
        return {k: Ks[k] @ a for k in ('annual', 'motion', 'drift')}


def evidence(y, doy, mot, t, groups, drift, shifts=20, seed=0):
    full = GP(y, doy, mot, t, groups, True, drift).fit(seed=seed)
    red = GP(y, doy, mot, t, groups, False, drift).fit(seed=seed)
    d = full.logml - red.logml
    comp = full.components()
    vy = y.var()
    out = dict(dlogML=d, annual_share=comp['annual'].var() / vy, motion_share=comp['motion'].var() / vy)
    # peak of the annual component (cosinor fit to its posterior mean)
    out['annual_peak'] = K.cosinor(comp['annual'], np.ones((len(y), 1)), doy, shift_null=False)['peak']
    n = len(y)
    ks = np.unique(np.round(np.arange(1, shifts + 1) * n / (shifts + 1)).astype(int))
    null = []
    for k in ks:
        dk = np.roll(doy, k)
        null.append(GP(y, dk, mot, t, groups, True, drift).fit(seed=seed).logml - red.logml)
    out['shift_p'] = (1 + (np.array(null) >= d).sum()) / (len(ks) + 1)
    return out, comp


def _job(args):
    label, y, doy, mot, t, groups, drift, save = args
    o, comp = evidence(y, doy, mot, t, groups, drift=drift)
    if save:
        pd.DataFrame({'date': save, **comp}).to_csv(K.out('S3_gp_components_kirby_cc200.csv'), index=False)
    return dict(data=label, n=len(y), **o)


def main(workers=2):
    mot_tab, keep, m = K.kirby_sessions()
    ge = pd.read_csv(K.out('ge_per_session_kirby.csv'))
    doy = m.date.dt.dayofyear.values.astype(float)
    t = (m.date - m.date.min()).dt.days.values.astype(float)
    M = np.column_stack([K.z(m['Mean FD']), K.z(m['Max FD']), K.z(m['DVARS_BET'])])
    g1 = np.zeros(len(m))
    tt = (t - t.mean()) / K.YEAR
    Tq = np.column_stack([np.ones(len(t)), tt, tt ** 2])
    detrend = lambda v: K.z(v - Tq @ np.linalg.lstsq(Tq, v, rcond=None)[0])
    y = K.z(ge.GE_CC200.values)
    ydt = detrend(y)
    jobs = [('Kirby CC200, time trend removed', ydt, doy, M, t, g1, False, list(ge.date)),
            ('Kirby CC200, drift kernel', y, doy, M, t, g1, True, None),
            ('Kirby Power 272', detrend(K.z(ge.GE_Power272.values)), doy, M, t, g1, False, None)]
    ph = K.simon_sessions()
    sge = pd.read_csv(K.out('ge_per_session_simon.csv'))
    sdoy = ph.date.dt.dayofyear.values.astype(float)
    st = (ph.date - ph.date.min()).dt.days.values.astype(float)
    Ms = K.z(ph['mean_FD'].values)[:, None]
    Ns_nomotion = np.delete(K.simon_nuisance(ph, sge.empty_CC200), [2], 1)
    adj = lambda v: K.z(v - Ns_nomotion @ np.linalg.lstsq(Ns_nomotion, v, rcond=None)[0])
    for atlas in ('CC200', 'Power272'):
        jobs.append((f'SIMON {atlas}'.replace('Power272', 'Power 272'), adj(sge['GE_' + atlas].values), sdoy, Ms, st,
                     np.zeros(len(ph)), False, None))
    ysim = adj(sge.GE_CC200.values)
    MM = np.zeros((len(ydt) + len(ysim), 3))
    MM[:len(ydt)] = M
    MM[len(ydt):, 0] = Ms[:, 0]
    jobs.append(('Kirby + SIMON CC200, shared annual part', np.r_[ydt, ysim], np.r_[doy, sdoy], MM,
                 np.r_[t, st + 1e5], np.r_[np.zeros(len(ydt)), np.ones(len(ysim))], False, None))
    from multiprocessing import Pool
    with Pool(workers) as pool:
        rows = pool.map(_job, jobs)
    R = pd.DataFrame(rows)
    R.to_csv(K.out('S3_gaussian_process.csv'), index=False)
    print(R.to_string(index=False, float_format=lambda x: '%.3f' % x))


if __name__ == '__main__':
    main()
