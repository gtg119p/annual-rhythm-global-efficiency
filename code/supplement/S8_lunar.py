"""Supplementary S8: lunisolar gravity and moonlight against global efficiency.

Vertical lunisolar tidal acceleration from the formulas of Longman (1959) at 10-minute resolution for
the scan location, summarised per scan day as the peak upward deviation (daily maximum), the daily
range and the daily mean. Fraction of the lunar disc illuminated from the low-precision lunar theory
(Meeus, Astronomical Algorithms, ch. 48). Each variable is added to the primary cosinor model
(nuisance + annual terms) on the scan day and at lags of -7..+7 days; the best lag is corrected for the
number of lags by a circular-shift null (max |t| over lags). Cosinor models with synodic (29.53 d),
semilunar (14.77 d) and anomalistic (27.55 d) periods are also fitted.
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as K  # noqa: E402
import config as C  # noqa: E402


def longman(times, lat, lon, alt_m=0.0):
    """Vertical tidal acceleration (mGal, upward positive) at UTC times (pandas DatetimeIndex)."""
    mu, m_moon, m_sun = 6.670e-8, 7.3537e25, 1.993e33               # cgs
    e, mm, c, c1 = 0.05490, 0.074804, 3.84402e10, 1.495e13
    a = 6.378270e8
    i = np.radians(5.145)
    omega = np.radians(23.452)
    jd = times.to_julian_date().values
    T = (jd - 2415020.0) / 36525.0
    t0 = (times.hour.values + times.minute.values / 60.0 + times.second.values / 3600.0)
    s = 4.72000889397 + 8399.70927456 * T + 3.45575191895e-5 * T ** 2 + 3.49065850399e-8 * T ** 3
    p = 5.83515162814 + 71.0180412089 * T + 1.80108282532e-4 * T ** 2 + 1.74532925199e-7 * T ** 3
    h = 4.88162798259 + 628.331950894 * T + 5.23598775598e-6 * T ** 2
    Nn = 4.52360161181 - 33.757146295 * T + 3.6264063347e-5 * T ** 2 + 3.39369576777e-8 * T ** 3
    p1 = 4.90822941839 + 0.0300025492114 * T + 7.85398163397e-6 * T ** 2 + 5.3329504922e-8 * T ** 3
    e1 = 0.01675104 - 4.18e-5 * T - 1.26e-7 * T ** 2
    I = np.arccos(np.cos(omega) * np.cos(i) - np.sin(omega) * np.sin(i) * np.cos(Nn))
    nu = np.arcsin(np.sin(i) * np.sin(Nn) / np.sin(I))
    t = np.radians(15.0 * (t0 - 12.0) + lon)
    chi = t + h - nu
    cos_alpha = np.cos(Nn) * np.cos(nu) + np.sin(Nn) * np.sin(nu) * np.cos(omega)
    sin_alpha = np.sin(omega) * np.sin(Nn) / np.sin(I)
    alpha = 2 * np.arctan(sin_alpha / (1 + cos_alpha))
    xi = Nn - alpha
    sigma = s - xi
    l = (sigma + 2 * e * np.sin(s - p) + 1.25 * e ** 2 * np.sin(2 * (s - p)) + 3.75 * mm * e * np.sin(s - 2 * h + p)
         + 1.375 * mm ** 2 * np.sin(2 * (s - h)))
    chi1 = t + h
    l1 = h + 2 * e1 * np.sin(h - p1)
    phi = np.radians(lat)
    cos_theta = (np.sin(phi) * np.sin(I) * np.sin(l) + np.cos(phi) * (np.cos(I / 2) ** 2 * np.cos(l - chi)
                                                                       + np.sin(I / 2) ** 2 * np.cos(l + chi)))
    cos_phi = (np.sin(phi) * np.sin(omega) * np.sin(l1) + np.cos(phi) * (np.cos(omega / 2) ** 2 * np.cos(l1 - chi1)
                                                                          + np.sin(omega / 2) ** 2 * np.cos(l1 + chi1)))
    ap = 1 / (c * (1 - e ** 2))
    ap1 = 1 / (c1 * (1 - e1 ** 2))
    inv_d = 1 / c + ap * e * np.cos(s - p) + ap * e ** 2 * np.cos(2 * (s - p)) + 1.875 * ap * mm * e * np.cos(
        s - 2 * h + p) + ap * mm ** 2 * np.cos(2 * (s - h))
    inv_D = 1 / c1 + ap1 * e1 * np.cos(h - p1)
    C_ = np.sqrt(1 / (1 + 0.006738 * np.sin(phi) ** 2))
    r = C_ * a + alt_m * 100.0
    gm = mu * m_moon * r * inv_d ** 3 * (3 * cos_theta ** 2 - 1) + 1.5 * mu * m_moon * r ** 2 * inv_d ** 4 * (
        5 * cos_theta ** 3 - 3 * cos_theta)
    gs = mu * m_sun * r * inv_D ** 3 * (3 * cos_phi ** 2 - 1)
    return (gm + gs) * 1e3                                               # gal -> mGal


def moon_illumination(dates):
    jd = pd.DatetimeIndex(pd.to_datetime(dates)).to_julian_date().values + 0.5                  # noon UTC of each day
    T = (jd - 2451545.0) / 36525
    D = np.radians((297.8501921 + 445267.1114034 * T) % 360)
    M = np.radians((357.5291092 + 35999.0502909 * T) % 360)
    Mp = np.radians((134.9633964 + 477198.8675055 * T) % 360)
    i = np.radians(180 - np.degrees(D) - 6.289 * np.sin(Mp) + 2.100 * np.sin(M) - 1.274 * np.sin(2 * D - Mp)
                   - 0.658 * np.sin(2 * D) - 0.214 * np.sin(2 * Mp) - 0.110 * np.sin(D))
    return (1 + np.cos(i)) / 2


def daily_gravity(days, lat, lon):
    out = []
    for d in pd.to_datetime(days):
        tt = pd.date_range(d, d + pd.Timedelta(hours=23, minutes=50), freq='10min')
        g = longman(tt, lat, lon)
        out.append((g.max(), g.max() - g.min(), g.mean()))
    return np.array(out)


def t_add(y, base, x):
    F, df, _ = K._F(y, base, x[:, None])
    b = np.linalg.lstsq(np.column_stack([base, x]), y, rcond=None)[0][-1]
    return np.sign(b) * np.sqrt(F), df


def lag_test(y, base, series_fn, dates, lags=range(-7, 8), n_shift=None):
    tv = {L: t_add(y, base, K.z(series_fn(dates + pd.Timedelta(days=L))))[0] for L in lags}
    scan = tv[0]
    best = max(tv, key=lambda L: abs(tv[L]))
    n = len(y)
    stat = abs(tv[best])
    null = []
    X = {L: K.z(series_fn(dates + pd.Timedelta(days=L))) for L in lags}
    for k in range(1, n):
        null.append(max(abs(t_add(y, base, np.roll(X[L], k))[0]) for L in lags))
    p_best = (1 + (np.array(null) >= stat).sum()) / n
    null0 = [abs(t_add(y, base, np.roll(X[0], k))[0]) for k in range(1, n)]
    p_scan = (1 + (np.array(null0) >= abs(scan)).sum()) / n
    r_scan = np.corrcoef(y - base @ np.linalg.lstsq(base, y, rcond=None)[0], X[0])[0, 1]
    r_best = np.corrcoef(y - base @ np.linalg.lstsq(base, y, rcond=None)[0], X[best])[0, 1]
    return dict(r_scan=r_scan, p_scan=p_scan, best_lag=best, r_best=r_best, p_best_corrected=p_best)


def run(dataset, y, Nm, dates, lat, lon):
    base = np.column_stack([Nm, K.annual(dates.dt.dayofyear.values)])
    rows = []
    cache = {}

    def grav(ds, j):
        key = tuple(pd.to_datetime(ds).strftime('%Y-%m-%d'))
        if key not in cache:
            cache[key] = daily_gravity(ds, lat, lon)
        return cache[key][:, j]
    for j, lab in enumerate(('peak gravity', 'daily range', 'daily mean')):
        rows.append(dict(dataset=dataset, variable=lab, **lag_test(y, base, lambda ds: grav(ds, j), pd.DatetimeIndex(dates))))
    rows.append(dict(dataset=dataset, variable='moon illumination',
                     **lag_test(y, base, moon_illumination, pd.DatetimeIndex(dates))))
    days = (pd.DatetimeIndex(dates) - pd.Timestamp('2000-01-06')).days.values.astype(float)
    for per, lab in ((29.530589, 'synodic'), (14.765294, 'semilunar'), (27.554550, 'anomalistic')):
        S = np.column_stack([np.sin(2 * np.pi * days / per), np.cos(2 * np.pi * days / per)])
        F, df, _ = K._F(y, base, S)
        rows.append(dict(dataset=dataset, variable=f'{lab} cosinor ({per:.2f} d)', F=F, p=K.st.f.sf(F, 2, df)))
    return rows


def main():
    mot, keep, m = K.kirby_sessions()
    ge = pd.read_csv(K.out('ge_per_session_kirby.csv'))
    N = K.kirby_nuisance(m)
    g = longman(pd.date_range('2011-03-01', periods=144 * 30, freq='10min'), *C.BALTIMORE)
    print('check: Baltimore vertical tide, 30 days of March 2011: min %.3f, max %.3f mGal' % (g.min(), g.max()))
    rows = []
    for atlas in ('CC200', 'Power272'):
        for r in run('Kirby', ge['GE_' + atlas].values, N, m.date, *C.BALTIMORE):
            rows.append(dict(atlas=atlas, **r))
    ph = K.simon_sessions()
    sge = pd.read_csv(K.out('ge_per_session_simon.csv'))
    coords = ph['GPS coordinates'].astype(str).str.split(',', expand=True).astype(float)
    for atlas in ('CC200', 'Power272'):
        NS = K.simon_nuisance(ph, sge['empty_' + atlas])
        y = sge['GE_' + atlas].values
        # SIMON scans were at several sites: compute the tide at each scan's own site
        base = np.column_stack([NS, K.annual(ph.date.dt.dayofyear.values)])
        G = np.array([daily_gravity([d], la, lo)[0] for d, la, lo in zip(ph.date, coords[0], coords[1])])
        for j, lab in enumerate(('peak gravity', 'daily range', 'daily mean')):
            x = K.z(G[:, j])
            tv, df = t_add(y, base, x)
            null = [abs(t_add(y, base, np.roll(x, k))[0]) for k in range(1, len(y))]
            rows.append(dict(atlas=atlas, dataset='SIMON', variable=lab + ' (scan day, own site)',
                             r_scan=np.corrcoef(y - base @ np.linalg.lstsq(base, y, rcond=None)[0], x)[0, 1],
                             p_scan=(1 + (np.array(null) >= abs(tv)).sum()) / len(y)))
        for r in run('SIMON', y, NS, ph.date, *C.MONTREAL):
            if r['variable'] in ('moon illumination',) or 'cosinor' in r['variable']:
                rows.append(dict(atlas=atlas, **r))
    R = pd.DataFrame(rows)
    R.to_csv(K.out('S8_lunar.csv'), index=False)
    # all Kirby session-level measures (from S1) against the four lunar variables on the scan day
    from S1_measure_screen import bh
    meas = pd.read_csv(K.out('measures_per_session_kirby.csv'))
    cols = [c for c in meas.columns if c != 'date' and not c.startswith('Regional')]
    G = daily_gravity(m.date, *C.BALTIMORE)
    lun = {'peak gravity': G[:, 0], 'daily range': G[:, 1], 'daily mean': G[:, 2], 'moon illumination': moon_illumination(m.date)}
    base = np.column_stack([N, K.annual(m.date.dt.dayofyear.values)])
    tests = []
    for c in cols:
        y = meas[c].values
        for lab, x in lun.items():
            xz = K.z(x)
            tv, _ = t_add(y, base, xz)
            null = [abs(t_add(y, base, np.roll(xz, k))[0]) for k in range(1, len(y))]
            tests.append(dict(measure=c, variable=lab, p=(1 + (np.array(null) >= abs(tv)).sum()) / len(y)))
    Tm = pd.DataFrame(tests)
    Tm['q'] = bh(Tm.p)
    Tm.to_csv(K.out('S8_lunar_all_measures_kirby.csv'), index=False)
    print('Kirby: %d measures x 4 lunar variables = %d tests; shift p < 0.05: %d; minimum q = %.2f'
          % (len(cols), len(Tm), (Tm.p < 0.05).sum(), Tm.q.min()))
    pd.set_option('display.width', 250)
    print(R.to_string(index=False, float_format=lambda x: '%.3f' % x))


if __name__ == '__main__':
    main()
