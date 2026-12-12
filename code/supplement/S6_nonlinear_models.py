"""Supplementary S6: linear and non-linear prediction of motion-adjusted global efficiency (CC200)
from the 23 environmental variables (scikit-learn).

The target is standardised within each fit. Each Kirby year block is held out in turn; hyperparameters are chosen by an inner leave-one-block-out
loop within the training blocks (GridSearchCV with LeaveOneGroupOut). p: the target is shifted
circularly by 39 equally spaced numbers of sessions and the whole procedure repeated.
SIMON: model trained on all Kirby sessions (hyperparameters by leave-one-block-out), applied to SIMON.
"""
import os
import sys
import warnings

import numpy as np
import pandas as pd
from sklearn.cross_decomposition import PLSRegression
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import ExtraTreesRegressor, GradientBoostingRegressor, RandomForestRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel, WhiteKernel
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.model_selection import GridSearchCV, LeaveOneGroupOut
from sklearn.neighbors import KNeighborsRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as K  # noqa: E402
import environment as E  # noqa: E402

warnings.filterwarnings('ignore')
SEED = 0


def models():
    return {
        'Calendar (sine and cosine), linear': (make_pipeline(StandardScaler(), LinearRegression()), {}),
        'Ridge regression': (make_pipeline(StandardScaler(), Ridge()), {'ridge__alpha': np.logspace(-2, 4, 7)}),
        'Partial least squares': (make_pipeline(StandardScaler(), PLSRegression()), {'plsregression__n_components': [1, 2, 3]}),
        'Support vector regression (RBF)': (make_pipeline(StandardScaler(), SVR()),
                                            {'svr__C': [0.1, 1, 10]}),
        'k-nearest neighbours': (make_pipeline(StandardScaler(), KNeighborsRegressor()),
                                 {'kneighborsregressor__n_neighbors': [5, 10, 20, 40]}),
        'Random forest': (RandomForestRegressor(n_estimators=200, random_state=SEED, n_jobs=-1),
                          {'min_samples_leaf': [5, 20]}),
        'Extra trees': (ExtraTreesRegressor(n_estimators=200, random_state=SEED, n_jobs=-1),
                        {'min_samples_leaf': [5, 20]}),
        'Gradient boosting': (GradientBoostingRegressor(random_state=SEED),
                              {'max_depth': [1, 2], 'n_estimators': [100], 'learning_rate': [0.05]}),
        'Gaussian process (RBF + noise)': (make_pipeline(StandardScaler(), GaussianProcessRegressor(
            ConstantKernel() * RBF(length_scale=5.0) + WhiteKernel(), normalize_y=True, random_state=SEED)), {}),
        'Neural network (multilayer perceptron)': (make_pipeline(StandardScaler(), MLPRegressor(
            max_iter=2000, early_stopping=False, random_state=SEED)),
            {'mlpregressor__hidden_layer_sizes': [(16,)], 'mlpregressor__alpha': [1.0, 10.0]}),
    }


def fit(est, grid, X, y, groups):
    # the target (motion-adjusted GE, SD ~0.01) is standardised inside every fit, so that
    # scale-dependent settings (SVR epsilon, MLP initialisation) act on unit-variance data
    est = TransformedTargetRegressor(regressor=est, transformer=StandardScaler())
    grid = {'regressor__' + k: v for k, v in grid.items()}
    if grid and len(np.unique(groups)) > 1:
        g = GridSearchCV(est, grid, cv=LeaveOneGroupOut(), scoring='neg_mean_squared_error')
        g.fit(X, y, groups=groups)
        return g.best_estimator_
    return est.fit(X, y)


def heldout(est, grid, X, y, blocks):
    pred = np.full(len(y), np.nan)
    for b in np.unique(blocks):
        tr, te = blocks != b, blocks == b
        pred[te] = np.ravel(fit(est, grid, X[tr], y[tr], blocks[tr]).predict(X[te]))
    return pred


def main(n_shifts=39):
    mot, keep, m = K.kirby_sessions()
    N = K.kirby_nuisance(m)
    blocks = K.kirby_blocks(m)
    n = len(m)
    ge = pd.read_csv(K.out('ge_per_session_kirby.csv'))
    y = ge.GE_CC200.values - N @ np.linalg.lstsq(N, ge.GE_CC200.values, rcond=None)[0]
    X = E.latent_block(E.site_daily('baltimore'), m.date).values
    cal = K.annual(m.date.dt.dayofyear.values)
    ph = K.simon_sessions()
    sge = pd.read_csv(K.out('ge_per_session_simon.csv'))
    NS = K.simon_nuisance(ph, sge.empty_CC200)
    ys = sge.GE_CC200.values - NS @ np.linalg.lstsq(NS, sge.GE_CC200.values, rcond=None)[0]
    Xs = E.latent_block(E.site_daily('montreal'), ph.date).values
    cals = K.annual(ph.date.dt.dayofyear.values)
    shifts = np.unique(np.round(np.arange(1, n_shifts + 1) * n / (n_shifts + 1)).astype(int))
    rows = []
    for name, (est, grid) in models().items():
        XX, XXs = (cal, cals) if name.startswith('Calendar') else (X, Xs)
        pred = heldout(est, grid, XX, y, blocks)
        r = np.corrcoef(y, pred)[0, 1]
        r2 = 1 - ((y - pred) ** 2).sum() / ((y - y.mean()) ** 2).sum()
        null = [np.corrcoef(np.roll(y, k), heldout(est, grid, XX, np.roll(y, k), blocks))[0, 1] for k in shifts]
        p = (1 + (np.array(null) >= r).sum()) / (len(null) + 1)
        ps = np.ravel(fit(est, grid, XX, y, blocks).predict(XXs))
        rs = np.corrcoef(ps, ys)[0, 1]
        psim = (1 + sum(np.corrcoef(np.roll(ps, k), ys)[0, 1] >= rs for k in range(1, len(ys)))) / len(ys)
        rows.append(dict(model=name, kirby_r=r, kirby_R2=r2, p=p, simon_r=rs, simon_p=psim))
        print(rows[-1], flush=True)
    R = pd.DataFrame(rows)
    R.to_csv(K.out('S6_nonlinear_models.csv'), index=False)
    print(R.to_string(index=False, float_format=lambda x: '%.3f' % x))


if __name__ == '__main__':
    main()
