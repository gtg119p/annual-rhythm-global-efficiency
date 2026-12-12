"""Supplementary S2: partial-correlation networks and non-deconvolved A424 series (Kirby).

Partial correlations from the Ledoit-Wolf shrinkage covariance (sklearn), then the same binarisation
and global efficiency as the main analysis. The A424 series (BrainLM parcellation, 424 regions) were
extracted from the preprocessed, non-deconvolved 4D images. Edge density and SIMON isolated-node
analyses are in 02_robustness_kirby.py and 01_global_efficiency_cosinor.py.
"""
import os
import sys

import numpy as np
import pandas as pd
from sklearn.covariance import LedoitWolf

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as K  # noqa: E402
import config as C  # noqa: E402


def partial_corr(ts):
    ts = np.asarray(ts, float)
    good = np.isfinite(ts).all(0) & (ts.std(0) > 0)
    x = ts[:, good]
    x = (x - x.mean(0)) / x.std(0)
    P = np.linalg.inv(LedoitWolf().fit(x).covariance_)
    d = np.sqrt(np.diag(P))
    R = -P / np.outer(d, d)
    np.fill_diagonal(R, 1)
    return R


def a424_series(dates):
    ts, ds = [], []
    for f in C.KIRBY_A424:
        z = np.load(f, allow_pickle=True)
        ts.append(z['timeseries'])
        ds += [str(d)[:10] for d in z['dates']]
    ts = np.concatenate(ts)
    idx = {d: i for i, d in enumerate(ds)}
    return ts[[idx[d] for d in dates]]


def main():
    mot, keep, m = K.kirby_sessions()
    N = K.kirby_nuisance(m)
    doy = m.date.dt.dayofyear.values
    ge = pd.read_csv(K.out('ge_per_session_kirby.csv'))
    rows = []
    for atlas in ('CC200', 'Power272'):
        ts = K.kirby_ts(atlas, keep)
        gp = np.array([K.graph_measures_from_corr(partial_corr(ts[:, :, s]))[0] for s in range(len(m))])
        print('%s partial-correlation GE: r with Pearson GE = %.2f, r with mean FD = %.2f'
              % (atlas, np.corrcoef(gp, ge['GE_' + atlas])[0, 1], np.corrcoef(gp, m['Mean FD'])[0, 1]))
        rows.append(dict(analysis='Partial-correlation GE', atlas=atlas, **K.cosinor(gp, N, doy)))
    A = a424_series(ge.date.values)
    ga = np.array([K.global_efficiency(A[s])[0] for s in range(len(A))])
    print('A424 non-deconvolved GE: r with CC200 GE = %.2f' % np.corrcoef(ga, ge.GE_CC200)[0, 1])
    rows.append(dict(analysis='Non-deconvolved A424 GE', atlas='A424', **K.cosinor(ga, N, doy)))
    pd.DataFrame({'date': ge.date, 'GE_A424_nondeconvolved': ga}).to_csv(K.out('ge_a424_kirby.csv'), index=False)
    R = pd.DataFrame(rows)
    R.to_csv(K.out('S2_robustness_extra.csv'), index=False)
    print(R[['analysis', 'atlas', 'F', 'p', 'shift_p', 'peak', 'eta2']].to_string(index=False, float_format=lambda x: '%.3g' % x))


if __name__ == '__main__':
    main()
