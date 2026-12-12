"""Supplementary S7: do BrainLM session embeddings carry the annual component of global efficiency?

Inputs (see brainlm/README.md): out/emb_<model>_fold<k>.npz written by brainlm/finetune_brainlm.py
  fold -1 = fine-tuned on all usable sessions; fold k = fine-tuned without year block k;
  --epochs 0 gives the released (not fine-tuned) model, saved by this script's convention as
  emb_<model>_released.npz. Each file holds 'cls' and 'mean' embeddings (156 sessions) and 'dates'.
For each held-out year block, ridge regression (RidgeCV) is trained on the other blocks, using the
embeddings of the model that had not seen the held-out block (fine-tuned case). Targets:
  mean FD (raw features); day of year (sine, cosine) after removal of motion and time within folds;
  session-to-session global efficiency (CC200, nuisance removed). The predicted global efficiency is
  then tested for an annual rhythm. Comparison: Fisher-z connectivity edges of the same A424 input.
Masked-reconstruction R^2 before and after fine-tuning is read from the training logs.
"""
import glob
import json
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
import config as C  # noqa: E402

BLM = os.environ.get('BRAINLM_OUT', os.path.join(C.REPO, 'data', 'brainlm', 'out'))
INPUT = os.environ.get('BRAINLM_INPUT', os.path.join(C.REPO, 'data', 'brainlm', 'kirby_brainlm_input.npz'))
ALPHAS = np.logspace(-2, 5, 15)
BLOCK_OF = {2010: 0, 2011: 1, 2012: 2, 2013: 3}


def ridge_heldout(F_by_block, y, blocks, Nrm=None):
    pred = np.full(y.shape, np.nan)
    for b in np.unique(blocks):
        F = F_by_block(b)
        tr, te = blocks != b, blocks == b
        Ftr, Fte = F[tr], F[te]
        if Nrm is not None:
            B = np.linalg.lstsq(Nrm[tr], Ftr, rcond=None)[0]
            Ftr, Fte = Ftr - Nrm[tr] @ B, Fte - Nrm[te] @ B
        pred[te] = make_pipeline(StandardScaler(), RidgeCV(alphas=ALPHAS)).fit(Ftr, y[tr]).predict(Fte)
    return pred


def circ_err(doy, P):
    ang = np.arctan2(P[:, 0], P[:, 1]) % (2 * np.pi)
    d = np.abs((ang * K.YEAR / (2 * np.pi) - doy + K.YEAR / 2) % K.YEAR - K.YEAR / 2)
    return np.median(d)


def evaluate(label, F_by_block, m, N, ge_y, doy, blocks, shifts):
    n = len(m)
    mo = m[['Mean FD', 'Max FD', 'DVARS_BET']].values
    t = (m.date - m.date.min()).dt.days.values / K.YEAR
    Nrm = np.column_stack([np.ones(n), t, mo])
    pfd = ridge_heldout(F_by_block, m['Mean FD'].values, blocks)
    Y = K.annual(doy)
    P = ridge_heldout(F_by_block, Y, blocks, Nrm)
    err = circ_err(doy, P)
    nul = [circ_err(np.roll(doy, k), ridge_heldout(F_by_block, np.roll(Y, k, 0), blocks, Nrm)) for k in shifts]
    p_err = (1 + (np.array(nul) <= err).sum()) / (len(shifts) + 1)
    pge = ridge_heldout(F_by_block, ge_y, blocks, Nrm)
    r_ge = np.corrcoef(pge, ge_y)[0, 1]
    ann = K.cosinor(pge, N, doy)
    return dict(features=label, r_meanFD=np.corrcoef(pfd, m['Mean FD'])[0, 1], doy_median_error=err, doy_p=p_err,
                r_GE=r_ge, predGE_annual_p=ann['p'], predGE_annual_shift_p=ann['shift_p'], predGE_peak=ann['peak'],
                predGE_eta2=ann['eta2'])


def main():
    mot, keep, m = K.kirby_sessions()
    N = K.kirby_nuisance(m)
    doy = m.date.dt.dayofyear.values.astype(float)
    blocks = K.kirby_blocks(m)
    ge = pd.read_csv(K.out('ge_per_session_kirby.csv'))
    y = ge.GE_CC200.values - N @ np.linalg.lstsq(N, ge.GE_CC200.values, rcond=None)[0]
    n = len(m)
    shifts = np.unique(np.round(np.arange(1, 40) * n / 40).astype(int))
    rows, recon = [], []
    for model in ('111M', '650M'):
        files = {k: os.path.join(BLM, f'emb_{model}_fold{k}.npz') for k in (-1, 0, 1, 2, 3)}
        rel = os.path.join(BLM, f'emb_{model}_released.npz')
        for kind in ('cls', 'mean'):
            if os.path.exists(rel):
                E = np.load(rel, allow_pickle=True)
                Ek = E[kind][keep]
                rows.append(dict(model=model, version='released', embedding=kind,
                                 **evaluate(kind, lambda b: Ek, m, N, y, doy, blocks, shifts)))
            if all(os.path.exists(f) for f in files.values()):
                Ef = {k: np.load(files[k], allow_pickle=True)[kind][keep] for k in (0, 1, 2, 3)}
                rows.append(dict(model=model, version='fine-tuned', embedding=kind,
                                 **evaluate(kind, lambda b: Ef[BLOCK_OF[b]], m, N, y, doy, blocks, shifts)))
                print(rows[-1], flush=True)
        for f in sorted(glob.glob(os.path.join(BLM, f'log_{model}_fold*.json'))):
            L = json.load(open(f))
            recon.append(dict(model=model, fold=L['args']['fold'], R2_before=L['val_before']['R2'], R2_after=L['val_after']['R2']))
    # connectivity edges of the same A424 input
    D = np.load(INPUT, allow_pickle=True)
    pix = D['pix'][keep]
    Ed = np.array([K.fisher_edges(pix[s].T) for s in range(n)])
    rows.append(dict(model='-', version='connectivity edges (same A424 input)', embedding='-',
                     **evaluate('edges', lambda b: Ed, m, N, y, doy, blocks, shifts)))
    R = pd.DataFrame(rows)
    R.to_csv(K.out('S7_brainlm_embeddings.csv'), index=False)
    pd.DataFrame(recon).to_csv(K.out('S7_brainlm_reconstruction.csv'), index=False)
    pd.set_option('display.width', 250)
    print(R.to_string(index=False, float_format=lambda x: '%.3f' % x))
    print(pd.DataFrame(recon).to_string(index=False, float_format=lambda x: '%.3f' % x))


if __name__ == '__main__':
    main()
