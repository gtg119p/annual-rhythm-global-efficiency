"""Latent-variable analysis of the environment (Section 3.6, Table 2 rows 6-7, Fig. 3).

Environmental block: 23 variables (environment.latent_block), z-scored.
1. Principal components of the block; peak date of each component; correlation with motion-adjusted
   global efficiency (CC200); principal-component regression with 2 and 3 components, evaluated in
   held-out year blocks (PCA and regression fitted in the training years).
2. Partial least squares (sklearn PLSRegression, 2 components) between the environmental block and the
   connectivity edges (Fisher z; Kirby nuisance terms, including head motion, removed with training-year
   coefficients). Correlations of the held-out connectivity scores with mean FD and global efficiency. Held-out
   correlation between environmental and connectivity scores, per component, pooled over blocks.
p: circular shifts of the brain data relative to the environment (39 equally spaced shifts).
SIMON: models fitted on all Kirby sessions, applied to SIMON (Montreal environment; edges of regions
with signal in every SIMON session).
"""
import os
import sys

import numpy as np
import pandas as pd
from sklearn.cross_decomposition import PLSRegression
from sklearn.decomposition import PCA

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as K  # noqa: E402
import environment as E  # noqa: E402

N_SHIFTS = 39


def zs(X, ref=None):
    ref = X if ref is None else ref
    return (X - ref.mean(0)) / ref.std(0)


def pcr_heldout(y, X, blocks, k):
    pred = np.full(len(y), np.nan)
    for b in np.unique(blocks):
        tr, te = blocks != b, blocks == b
        pca = PCA(k).fit(zs(X[tr]))
        T = pca.transform(zs(X[tr]))
        A = np.column_stack([np.ones(tr.sum()), T])
        c = np.linalg.lstsq(A, y[tr], rcond=None)[0]
        pred[te] = np.column_stack([np.ones(te.sum()), pca.transform(zs(X[te], X[tr]))]) @ c
    return pred


def pls_heldout(X, Ed, N, blocks, ncomp=2):
    xs = np.full((len(X), ncomp), np.nan)
    ys = np.full((len(X), ncomp), np.nan)
    for b in np.unique(blocks):
        tr, te = blocks != b, blocks == b
        bN = np.linalg.lstsq(N[tr], Ed[tr], rcond=None)[0]
        Ytr, Yte = Ed[tr] - N[tr] @ bN, Ed[te] - N[te] @ bN
        mu, sd = Ytr.mean(0), Ytr.std(0) + 1e-12
        pls = PLSRegression(ncomp, scale=False).fit(zs(X[tr]), (Ytr - mu) / sd)
        xs[te] = pls.transform(zs(X[te], X[tr]))
        ys[te] = ((Yte - mu) / sd) @ pls.y_rotations_
    return xs, ys


def main():
    mot, keep, m = K.kirby_sessions()
    N = K.kirby_nuisance(m)
    dates = m.date
    blocks = K.kirby_blocks(m)
    n = len(m)
    shifts = np.unique(np.round(np.arange(1, N_SHIFTS + 1) * n / (N_SHIFTS + 1)).astype(int))
    ge = pd.read_csv(K.out('ge_per_session_kirby.csv'))
    y = ge.GE_CC200.values - N @ np.linalg.lstsq(N, ge.GE_CC200.values, rcond=None)[0]
    df = E.site_daily('baltimore')
    Xdf = E.latent_block(df, dates)
    X = Xdf.values
    Xdf.assign(date=ge.date).to_csv(K.out('environment_block_kirby.csv'), index=False)

    # ---- PCA on all sessions
    pca = PCA(5).fit(zs(X))
    T = pca.transform(zs(X))
    doy = dates.dt.dayofyear.values
    one = np.ones((n, 1))
    for j in range(3):
        r = K.cosinor(T[:, j], one, doy, shift_null=False)
        print('PC%d: %.1f%% of variance, peak %s, r(GE) = %.2f' % (j + 1, 100 * pca.explained_variance_ratio_[j], r['peak'],
                                                                   np.corrcoef(T[:, j], y)[0, 1]))
    load = pd.DataFrame(pca.components_[:2].T, index=Xdf.columns, columns=['PC1', 'PC2'])
    load.to_csv(K.out('pca_loadings.csv'))

    rows = []
    for k in (2, 3):
        pred = pcr_heldout(y, X, blocks, k)
        r = np.corrcoef(y, pred)[0, 1]
        r2 = 1 - ((y - pred) ** 2).sum() / ((y - y.mean()) ** 2).sum()
        null = np.array([np.corrcoef(np.roll(y, s), pcr_heldout(np.roll(y, s), X, blocks, k))[0, 1] for s in shifts])
        rows.append(dict(model=f'PCR, {k} components', kirby_r=r, kirby_R2=r2, p=(1 + (null >= r).sum()) / (len(null) + 1)))

    # ---- PLS environment vs edges
    for atlas in ('CC200', 'Power272'):
        Ed = np.array([K.fisher_edges(K.kirby_ts(atlas, keep)[:, :, s]) for s in range(n)])
        xs, ys = pls_heldout(X, Ed, N, blocks)
        obs = [np.corrcoef(xs[:, c], ys[:, c])[0, 1] for c in range(2)]
        nulls = []
        for s in shifts:
            ix = np.roll(np.arange(n), s)
            a, b_ = pls_heldout(X, Ed[ix], N[ix], blocks)
            nulls.append([np.corrcoef(a[:, c], b_[:, c])[0, 1] for c in range(2)])
        nulls = np.array(nulls)
        # full-sample fit for description
        bN = np.linalg.lstsq(N, Ed, rcond=None)[0]
        Y = Ed - N @ bN
        Yz = (Y - Y.mean(0)) / (Y.std(0) + 1e-12)
        pls = PLSRegression(2, scale=False).fit(zs(X), Yz)
        xsc, ysc = pls.transform(zs(X), Yz)
        # expression of each connectivity pattern in edges with only time trend and weekday removed
        N0 = K.kirby_nuisance(m, motion=False)
        Y0 = Ed - N0 @ np.linalg.lstsq(N0, Ed, rcond=None)[0]
        expr = ((Y0 - Y0.mean(0)) / (Y.std(0) + 1e-12)) @ pls.y_rotations_
        for c in range(2):
            pk = K.cosinor(xsc[:, c], one, doy, shift_null=False)['peak']
            rows.append(dict(model=f'PLS component {c + 1} ({atlas})', kirby_r=obs[c], p=(1 + (nulls[:, c] >= obs[c]).sum()) / (len(nulls) + 1),
                             env_peak=pk, r_env_PC=abs(np.corrcoef(xsc[:, c], T[:, c])[0, 1]),
                             r_heldout_brain_meanFD=np.corrcoef(ys[:, c], m['Mean FD'])[0, 1],
                             r_heldout_brain_GE=np.corrcoef(ys[:, c], ge['GE_' + atlas])[0, 1],
                             r_brain_GE=np.corrcoef(ysc[:, c], ge['GE_' + atlas])[0, 1],
                             r_pattern_unadjusted_meanFD=np.corrcoef(expr[:, c], m['Mean FD'])[0, 1],
                             r_pattern_unadjusted_GE=np.corrcoef(expr[:, c], ge['GE_' + atlas])[0, 1]))
        if atlas == 'Power272':
            # composition of the second connectivity pattern: mean weight within each Power network
            import scipy.io as sio
            import config as C
            ids = sio.loadmat(C.PP272_NETWORKS)['pp272_netID'].ravel()
            iu = np.triu_indices(len(ids), 1)
            same = ids[iu[0]] == ids[iu[1]]
            w = pls.y_rotations_[:, 1] * np.sign(np.corrcoef(ysc[:, 1], ge['GE_' + atlas])[0, 1])
            comp = pd.Series({int(i): w[same & (ids[iu[0]] == i)].mean() for i in np.unique(ids)}).sort_values()
            print('Power 272, 2nd pattern (oriented to higher GE): mean weight within networks %.4f, between %.4f'
                  % (w[same].mean(), w[~same].mean()))
            print('lowest within-network weights (network id: mean):', comp.head(4).round(4).to_dict())
        if atlas == 'CC200':
            np.save(K.out('pls_heldout_scores_CC200.npy'), np.stack([xs, ys]))
            # ---- SIMON transfer
            ph = K.simon_sessions()
            cells = K.simon_cells('CC200')
            good = np.all([np.isfinite(c).all(0) & (c.std(0) > 0) for c in cells], 0)
            print('SIMON: %d of 190 CC200 regions have signal in all sessions' % good.sum())
            sge = pd.read_csv(K.out('ge_per_session_simon.csv'))
            NS = K.simon_nuisance(ph, sge.empty_CC200)
            ys_ge = sge.GE_CC200.values - NS @ np.linalg.lstsq(NS, sge.GE_CC200.values, rcond=None)[0]
            iu = np.triu_indices(190, 1)
            keep_e = good[iu[0]] & good[iu[1]]
            Es = np.array([np.arctanh(np.clip(np.corrcoef(c[:, good].T)[np.triu_indices(good.sum(), 1)], -.999999, .999999)) for c in cells])
            Ys = Es - NS @ np.linalg.lstsq(NS, Es, rcond=None)[0]
            Xs = E.latent_block(E.site_daily('montreal'), ph.date).values
            pls_k = PLSRegression(2, scale=False).fit(zs(X), Yz[:, keep_e])
            ysd = Ys.std(0) + 1e-12
            sx = pls_k.transform(zs(Xs, X))
            sy = ((Ys - Ys.mean(0)) / ysd) @ pls_k.y_rotations_
            rS = np.corrcoef(sx[:, 1], sy[:, 1])[0, 1]
            ns = len(sx)
            pS = (1 + sum(np.corrcoef(np.roll(sx[:, 1], k), sy[:, 1])[0, 1] >= rS for k in range(1, ns))) / ns
            print('SIMON: PLS component 2 coupling r = %.2f (p = %.2f); r(Kirby pattern score, SIMON GE) = %.2f'
                  % (rS, pS, np.corrcoef(sy[:, 1], sge.GE_CC200)[0, 1]))
            for k in (2, 3):
                pk_ = PCA(k).fit(zs(X))
                A = np.column_stack([np.ones(n), pk_.transform(zs(X))])
                c = np.linalg.lstsq(A, y, rcond=None)[0]
                ps = np.column_stack([np.ones(ns), pk_.transform(zs(Xs, X))]) @ c
                r_ = np.corrcoef(ps, ys_ge)[0, 1]
                p_ = (1 + sum(np.corrcoef(np.roll(ps, j), ys_ge)[0, 1] >= r_ for j in range(1, ns))) / ns
                print('SIMON: PCR %d components r = %.2f (p = %.2f)' % (k, r_, p_))
    R = pd.DataFrame(rows)
    R.to_csv(K.out('latent_environment.csv'), index=False)
    pd.set_option('display.width', 250)
    print(R.to_string(index=False, float_format=lambda x: '%.3f' % x))


if __name__ == '__main__':
    main()
