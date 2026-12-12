"""Does the annual connectivity pattern generalise to held-out years? (Section 3.3; Suppl. S4, Fig. S1b)

For each held-out year block, every edge (Fisher z) is regressed on the Kirby nuisance terms and the
annual sine/cosine pair in the other three blocks. In the held-out block, nuisance terms are removed with
the training coefficients, and the annual pattern predicted for each session (training annual
coefficients at that session's day of year) is correlated across edges with the observed residual
pattern. Agreement = mean of these correlations; pooled = mean over all held-out sessions.
Null: the annual regressors are shifted circularly by 39 equally spaced numbers of sessions.
Also reports, for Power 272, the predicted change at the global-efficiency peak within and between networks.
"""
import os
import sys

import numpy as np
import pandas as pd
import scipy.io as sio

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as K  # noqa: E402
import config as C  # noqa: E402

N_SHIFTS = 39


def edges_all(ts):
    return np.array([K.fisher_edges(ts[:, :, s]) for s in range(ts.shape[2])])


def heldout_agreement(E, N, S, blocks):
    """Returns per-session agreement for held-out sessions (array aligned to sessions)."""
    agree = np.full(len(E), np.nan)
    for b in np.unique(blocks):
        tr, te = blocks != b, blocks == b
        X = np.column_stack([N[tr], S[tr]])
        B = np.linalg.lstsq(X, E[tr], rcond=None)[0]
        bN, bS = B[:N.shape[1]], B[N.shape[1]:]
        resid = E[te] - N[te] @ bN
        resid = resid - resid.mean(0)                      # centre each edge within the held-out block
        pred = S[te] @ bS
        pred = pred - pred.mean(0)
        for k, i in enumerate(np.where(te)[0]):
            agree[i] = np.corrcoef(pred[k], resid[k])[0, 1]
    return agree


def main():
    mot, keep, m = K.kirby_sessions()
    N = K.kirby_nuisance(m)
    doy = m.date.dt.dayofyear.values
    S = K.annual(doy)
    blocks = K.kirby_blocks(m)
    n = len(m)
    shifts = np.unique(np.round(np.arange(1, N_SHIFTS + 1) * n / (N_SHIFTS + 1)).astype(int))
    rows = []
    for atlas in ('CC200', 'Power272'):
        E = edges_all(K.kirby_ts(atlas, keep))
        a = heldout_agreement(E, N, S, blocks)
        per_block = [np.nanmean(a[blocks == b]) for b in np.unique(blocks)]
        pooled = np.nanmean(a)
        null = np.array([np.nanmean(heldout_agreement(E, N, np.roll(S, k, 0), blocks)) for k in shifts])
        p = (1 + (null >= pooled).sum()) / (len(null) + 1)
        null_block = np.array([[np.nanmean(x[blocks == b]) for b in np.unique(blocks)]
                               for x in [heldout_agreement(E, N, np.roll(S, k, 0), blocks) for k in shifts]])
        rows.append(dict(atlas=atlas, block_2010=per_block[0], block_2011=per_block[1], block_2012=per_block[2],
                         block_2013=per_block[3], pooled=pooled, null_median=np.median(null), shift_p=p,
                         n_shifts=len(null)))
        np.save(K.out(f'heldout_null_blocks_{atlas}.npy'), null_block)
        print(atlas, 'per block', np.round(per_block, 3), 'pooled %.3f null median %.3f p %.3f'
              % (pooled, np.median(null), p))
        if atlas == 'Power272':
            # predicted annual pattern at the GE peak, from all sessions
            B = np.linalg.lstsq(np.column_stack([N, S]), E, rcond=None)[0][N.shape[1]:]
            ge = pd.read_csv(K.out('ge_per_session_kirby.csv'))
            pk = K.cosinor(ge.GE_Power272.values, N, doy, shift_null=False)['peak_doy']
            delta = K.annual([pk]) @ B
            delta = delta[0]
            net = sio.loadmat(C.PP272_NETWORKS)
            ids = net['pp272_netID'].ravel()
            names = {int(r[0]): str(r[1][0]) if hasattr(r[1], '__len__') else str(r[1])
                     for r in [(i, net['pp272_netName'][k, 1]) for k, i in enumerate(ids)]}
            iu = np.triu_indices(len(ids), 1)
            same = ids[iu[0]] == ids[iu[1]]
            out = []
            for i in np.unique(ids):
                w = same & (ids[iu[0]] == i)
                out.append(dict(network=names.get(int(i), str(i)), n_edges=int(w.sum()),
                                within_change_at_peak=float(delta[w].mean())))
            T = pd.DataFrame(out).sort_values('within_change_at_peak')
            T.to_csv(K.out('within_network_change_at_peak_Power272.csv'), index=False)
            print(T.to_string(index=False))
            print('mean change within networks %.4f, between networks %.4f'
                  % (delta[same].mean(), delta[~same].mean()))
    pd.DataFrame(rows).to_csv(K.out('heldout_edge_pattern.csv'), index=False)


if __name__ == '__main__':
    main()
