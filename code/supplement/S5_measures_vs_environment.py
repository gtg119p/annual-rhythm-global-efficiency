"""Supplementary S5: session-level brain measures against the environmental components (Kirby).

Each measure of results/measures_per_session_kirby.csv (from S1) is regressed on the Kirby nuisance
terms and correlated with the first five principal components of the 23-variable environmental block.
p: circular shift of the residual measure (n - 1 shifts); FDR (Benjamini-Hochberg) over all tests.
Held-out prediction from the first two components (principal-component regression) for each measure.
"""
import os
import sys

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as K  # noqa: E402
import environment as E  # noqa: E402
from S1_measure_screen import bh  # noqa: E402
from importlib import import_module  # noqa: E402

pcr_heldout = import_module('05_latent_environment').pcr_heldout


def main():
    mot, keep, m = K.kirby_sessions()
    N = K.kirby_nuisance(m)
    blocks = K.kirby_blocks(m)
    meas = pd.read_csv(K.out('measures_per_session_kirby.csv'))
    X = E.latent_block(E.site_daily('baltimore'), m.date).values
    Z = (X - X.mean(0)) / X.std(0)
    T = PCA(5).fit_transform(Z)
    T[:, 1] *= np.sign(np.corrcoef(T[:, 1], meas['Global efficiency, CC200'])[0, 1])
    n = len(m)
    rows = []
    cols = [c for c in meas.columns if c != 'date' and not c.startswith('Regional')]
    for c in cols:
        y = meas[c].values
        y = y - N @ np.linalg.lstsq(N, y, rcond=None)[0]
        for j in range(5):
            r = np.corrcoef(y, T[:, j])[0, 1]
            null = np.array([np.corrcoef(np.roll(y, k), T[:, j])[0, 1] for k in range(1, n)])
            rows.append(dict(measure=c, component=j + 1, r=r, shift_p=(1 + (np.abs(null) >= abs(r)).sum()) / n))
    R = pd.DataFrame(rows)
    R['q'] = bh(R.shift_p)
    R.to_csv(K.out('S5_measures_vs_environment.csv'), index=False)
    print('%d measures x 5 components = %d tests; minimum q = %.2f; uncorrected shift p < 0.05: %d'
          % (len(cols), len(R), R.q.min(), (R.shift_p < 0.05).sum()))
    pd.set_option('display.width', 250)
    print(R[R.shift_p < 0.05].sort_values('shift_p').to_string(index=False, float_format=lambda x: '%.3f' % x))
    out = []
    for c in cols:
        y = meas[c].values
        y = y - N @ np.linalg.lstsq(N, y, rcond=None)[0]
        pred = pcr_heldout(y, X, blocks, 2)
        out.append(dict(measure=c, heldout_r=np.corrcoef(y, pred)[0, 1]))
    H = pd.DataFrame(out).sort_values('heldout_r', ascending=False)
    H.to_csv(K.out('S5_heldout_pcr_by_measure.csv'), index=False)
    print(H.head(6).to_string(index=False, float_format=lambda x: '%.3f' % x))


if __name__ == '__main__':
    main()
