"""Lagged environmental prediction of global efficiency (Section 3.5, Table 2 rows 1-5, Fig. 2).

Target: global efficiency (CC200) with the Kirby nuisance terms removed.
Single-variable models: day length on the day L days before the scan; temperature and sunlight as
30-day means ending L days before. L is chosen in the training years (lags 0-240 days, step 5) and the
model is evaluated in the held-out year block. Calendar model: ridge regression on the sine and cosine
of the date. All lagged variables: ridge regression on the 23-variable block of environment.latent_block.
p: the target is shifted circularly by 39 equally spaced numbers of sessions and the whole procedure
(including lag selection) is repeated.
SIMON: models trained on all Kirby sessions, applied to SIMON with Montreal environmental data.
Short-term weather: anomalies (from the 1991-2020 daily climatology) averaged from the scan day to
56 days before, added to the primary cosinor model.
"""
import os
import sys

import numpy as np
import pandas as pd
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as K  # noqa: E402
import environment as E  # noqa: E402

LAGS = np.arange(0, 241, 5)
N_SHIFTS = 39
ALPHAS = np.logspace(-3, 3, 13)


def resid(y, N):
    return y - N @ np.linalg.lstsq(N, y, rcond=None)[0]


def lag_features(df, dates):
    F = {}
    for L in LAGS:
        F[('daylength', L)] = E.lagged_value(df['daylength'], dates, L)
        F[('temp', L)] = E.lagged_mean(df['T2M'], dates, L)
        F[('sun', L)] = E.lagged_mean(df['ALLSKY_SFC_SW_DWN'], dates, L)
    return F


def heldout_single(y, F, var, blocks):
    pred = np.full(len(y), np.nan)
    chosen = []
    for b in np.unique(blocks):
        tr, te = blocks != b, blocks == b
        r = [np.corrcoef(F[(var, L)][tr], y[tr])[0, 1] for L in LAGS]
        L = LAGS[int(np.nanargmax(r))]
        chosen.append(L)
        x = F[(var, L)]
        A = np.column_stack([np.ones(tr.sum()), x[tr]])
        c = np.linalg.lstsq(A, y[tr], rcond=None)[0]
        pred[te] = c[0] + c[1] * x[te]
    return pred, chosen


def heldout_matrix(y, X, blocks):
    pred = np.full(len(y), np.nan)
    for b in np.unique(blocks):
        tr, te = blocks != b, blocks == b
        mdl = make_pipeline(StandardScaler(), RidgeCV(alphas=ALPHAS)).fit(X[tr], y[tr])
        pred[te] = mdl.predict(X[te])
    return pred


def score(y, pred):
    r = np.corrcoef(y, pred)[0, 1]
    r2 = 1 - ((y - pred) ** 2).sum() / ((y - y.mean()) ** 2).sum()
    return r, r2


def main():
    mot, keep, m = K.kirby_sessions()
    N = K.kirby_nuisance(m)
    dates = m.date
    ge = pd.read_csv(K.out('ge_per_session_kirby.csv'))
    y = resid(ge.GE_CC200.values, N)
    blocks = K.kirby_blocks(m)
    n = len(y)
    shifts = np.unique(np.round(np.arange(1, N_SHIFTS + 1) * n / (N_SHIFTS + 1)).astype(int))
    df = E.site_daily('baltimore')
    F = lag_features(df, dates)

    # lag profile (all sessions)
    prof = pd.DataFrame({'lag': LAGS, **{v: [np.corrcoef(F[(v, L)], y)[0, 1] for L in LAGS]
                                         for v in ('daylength', 'temp', 'sun')}})
    prof.to_csv(K.out('environment_lag_profile.csv'), index=False)
    for v in ('daylength', 'temp', 'sun'):
        i = prof[v].idxmax()
        print('max r(GE, %s) = %.2f at lag %d days' % (v, prof.loc[i, v], prof.loc[i, 'lag']))

    # SIMON target
    ph = K.simon_sessions()
    sge = pd.read_csv(K.out('ge_per_session_simon.csv'))
    ys = resid(sge.GE_CC200.values, K.simon_nuisance(ph, sge.empty_CC200))
    dfm = E.site_daily('montreal')
    Fs = lag_features(dfm, ph.date)
    blk = E.latent_block(df, dates).values
    blk_s = E.latent_block(dfm, ph.date).values
    cal = K.annual(dates.dt.dayofyear.values)
    cal_s = K.annual(ph.date.dt.dayofyear.values)
    ns = len(ys)

    rows = []
    preds = {}
    for name in ('daylength', 'temp', 'sun', 'calendar', 'all lagged (ridge)'):
        def run(yy):
            if name in ('daylength', 'temp', 'sun'):
                return heldout_single(yy, F, name, blocks)
            X = cal if name == 'calendar' else blk
            return heldout_matrix(yy, X, blocks), None
        pred, chosen = run(y)
        r, r2 = score(y, pred)
        null = np.array([score(np.roll(y, k), run(np.roll(y, k))[0])[0] for k in shifts])
        p = (1 + (null >= r).sum()) / (len(null) + 1)
        # SIMON: train on all Kirby sessions
        if name in ('daylength', 'temp', 'sun'):
            rr = [np.corrcoef(F[(name, L)], y)[0, 1] for L in LAGS]
            L = LAGS[int(np.nanargmax(rr))]
            c = np.polyfit(F[(name, L)], y, 1)
            ps = np.polyval(c, Fs[(name, L)])
        else:
            X, Xs = (cal, cal_s) if name == 'calendar' else (blk, blk_s)
            ps = make_pipeline(StandardScaler(), RidgeCV(alphas=ALPHAS)).fit(X, y).predict(Xs)
        rs = np.corrcoef(ys, ps)[0, 1]
        nulls = np.array([np.corrcoef(np.roll(ys, k), ps)[0, 1] for k in range(1, ns)])
        ps_p = (1 + (nulls >= rs).sum()) / ns
        preds[name] = pred
        rows.append(dict(predictor=name, lags_chosen=chosen, kirby_r=r, kirby_R2=r2, kirby_p=p, simon_r=rs, simon_p=ps_p))
    T = pd.DataFrame(rows)
    T.to_csv(K.out('table2_environment_prediction.csv'), index=False)
    pd.DataFrame({'date': ge.date, 'y': y, 'block': blocks, **preds}).to_csv(K.out('environment_heldout_predictions.csv'), index=False)
    pd.set_option('display.width', 250)
    print(T.to_string(index=False, float_format=lambda x: '%.3f' % x))

    # short-term weather anomalies in the primary model
    doy = dates.dt.dayofyear.values
    S = K.annual(doy)
    for v, lab in (('T2M', 'temperature'), ('ALLSKY_SFC_SW_DWN', 'sunlight'), ('cloud', 'cloudiness')):
        a = K.z(E.anomalies(df, dates, v))
        F_, df2, _ = K._F(ge.GE_CC200.values, np.column_stack([N, S]), a[:, None])
        print('anomaly %s (0-56 days): F(1,%d) = %.3f, p = %.2f' % (lab, df2, F_, K.st.f.sf(F_, 1, df2)))


if __name__ == '__main__':
    main()
