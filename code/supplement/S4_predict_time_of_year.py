"""Supplementary S4: multivariate prediction of the time of year from CC200 edges (Kirby).

Ridge regression (RidgeCV) predicts the sine and cosine of the day of year and the day length from all
CC200 edges (Fisher z), with each year block held out in turn. Median circular error in days;
day-length R^2. p: circular shifts of the targets (39). Compared with the three motion measures
alone, and with motion and session time removed from the edges within folds.
"""
import os
import sys

import numpy as np
import pandas as pd
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as K  # noqa: E402
import environment as E  # noqa: E402
import config as C  # noqa: E402

ALPHAS = np.logspace(0, 6, 13)


def heldout(X, Y, blocks, Nrm=None):
    P = np.full(Y.shape, np.nan)
    for b in np.unique(blocks):
        tr, te = blocks != b, blocks == b
        Xtr, Xte = X[tr], X[te]
        if Nrm is not None:
            B = np.linalg.lstsq(Nrm[tr], Xtr, rcond=None)[0]
            Xtr, Xte = Xtr - Nrm[tr] @ B, Xte - Nrm[te] @ B
        P[te] = make_pipeline(StandardScaler(), RidgeCV(alphas=ALPHAS)).fit(Xtr, Y[tr]).predict(Xte)
    return P


def circ_err(doy, P):
    ang = np.arctan2(P[:, 0], P[:, 1]) % (2 * np.pi)
    pd_ = ang * K.YEAR / (2 * np.pi)
    d = np.abs((pd_ - doy + K.YEAR / 2) % K.YEAR - K.YEAR / 2)
    return np.median(d)


def main():
    mot, keep, m = K.kirby_sessions()
    doy = m.date.dt.dayofyear.values.astype(float)
    blocks = K.kirby_blocks(m)
    n = len(m)
    Ed = np.array([K.fisher_edges(K.kirby_ts('CC200', keep)[:, :, s]) for s in range(n)])
    mo = m[['Mean FD', 'Max FD', 'DVARS_BET']].values
    t = (m.date - m.date.min()).dt.days.values / K.YEAR
    Nrm = np.column_stack([np.ones(n), t, mo])
    dl = E.day_length(m.date, C.BALTIMORE[0])
    Y = np.column_stack([K.annual(doy), dl])
    shifts = np.unique(np.round(np.arange(1, 40) * n / 40).astype(int))
    rows = []
    for lab, X, nr in (('edges', Ed, None), ('motion measures only', mo, None), ('edges, motion and time removed', Ed, Nrm)):
        P = heldout(X, Y, blocks, nr)
        err = circ_err(doy, P[:, :2])
        r2 = 1 - ((Y[:, 2] - P[:, 2]) ** 2).sum() / ((Y[:, 2] - Y[:, 2].mean()) ** 2).sum()
        if lab != 'motion measures only':
            nul_e, nul_r = [], []
            for k in shifts:
                Yk = np.roll(Y, k, 0)
                Pk = heldout(X, Yk, blocks, nr)
                nul_e.append(circ_err(np.roll(doy, k), Pk[:, :2]))
                nul_r.append(1 - ((Yk[:, 2] - Pk[:, 2]) ** 2).sum() / ((Yk[:, 2] - Yk[:, 2].mean()) ** 2).sum())
            pe = (1 + (np.array(nul_e) <= err).sum()) / (len(shifts) + 1)
            pr = (1 + (np.array(nul_r) >= r2).sum()) / (len(shifts) + 1)
            rows.append(dict(predictors=lab, median_error_days=err, null_median_error=np.median(nul_e), p_error=pe,
                             daylength_R2=r2, p_R2=pr))
        else:
            rows.append(dict(predictors=lab, median_error_days=err, daylength_R2=r2))
    R = pd.DataFrame(rows)
    R.to_csv(K.out('S4_predict_time_of_year.csv'), index=False)
    print(R.to_string(index=False, float_format=lambda x: '%.3f' % x))


if __name__ == '__main__':
    main()
