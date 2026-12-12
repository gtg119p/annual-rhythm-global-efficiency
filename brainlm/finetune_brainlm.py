"""Self-supervised fine-tuning of BrainLM (masked reconstruction) on Kirby weekly sessions,
then embedding extraction for all 156 sessions.

fold = -1 : fine-tune on all usable sessions (mean FD <= 0.5)
fold = 0..3 : fine-tune on usable sessions outside year block `fold`
              (0 = Dec 2009-2010, 1 = 2011, 2 = 2012, 3 = 2013); held-out block used for validation.
No seasonal or behavioural label is used in training.
"""
import argparse, json, math, os, sys, time
import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from transformers import ViTMAEConfig
from brainlm_mae.modeling_vit_mae_with_padding import ViTMAEForPreTraining

ap = argparse.ArgumentParser()
ap.add_argument('--model', default='111M', choices=['111M', '650M'])
ap.add_argument('--fold', type=int, default=-1)
ap.add_argument('--epochs', type=int, default=None)
ap.add_argument('--lr', type=float, default=None)
ap.add_argument('--bs', type=int, default=8)
ap.add_argument('--mask_ratio', type=float, default=0.75)
ap.add_argument('--weights', default=os.path.join(HERE, 'weights'))
ap.add_argument('--data', default=os.path.join(HERE, 'kirby_brainlm_input.npz'))
ap.add_argument('--out', default=os.path.join(HERE, 'out'))
ap.add_argument('--seed', type=int, default=0)
ap.add_argument('--smoke', action='store_true', help='2 steps on CPU/GPU to test the pipeline')
a = ap.parse_args()
if a.epochs is None: a.epochs = 100 if a.model == '111M' else 60
if a.lr is None: a.lr = 2e-5 if a.model == '111M' else 1e-5

torch.manual_seed(a.seed); np.random.seed(a.seed)
dev = 'cuda' if torch.cuda.is_available() else 'cpu'
amp = dict(device_type='cuda', dtype=torch.bfloat16) if dev == 'cuda' else dict(device_type='cpu', enabled=False)
name = f'vitmae_{a.model}'; wdir = os.path.join(a.weights, name)
if not os.path.exists(os.path.join(wdir, 'pytorch_model.bin')):
    from huggingface_hub import snapshot_download
    snapshot_download('vandijklab/brainlm', allow_patterns=[f'{name}/config.json', f'{name}/pytorch_model.bin'], local_dir=a.weights)

def load(mask_ratio):
    cfg = ViTMAEConfig.from_pretrained(wdir)
    cfg.update({'mask_ratio': mask_ratio, 'timepoint_patching_size': 20, 'num_timepoints_per_voxel': 200,
                'hidden_dropout_prob': 0.0, 'attention_probs_dropout_prob': 0.0, 'train_mode': 'auto_encode'})
    return ViTMAEForPreTraining.from_pretrained(wdir, config=cfg)

D = np.load(a.data, allow_pickle=True)
P = D['pix'].astype(np.float32)               # 156 x 424 (Y-ordered parcels) x 200, already scaled for BrainLM
blk, usable = D['block'], D['usable'].astype(bool)
tr = usable & (blk != a.fold); va = usable & (blk == a.fold) if a.fold >= 0 else usable.copy()
pix_all = torch.from_numpy(P).unsqueeze(1).repeat(1, 3, 1, 1)   # 3 identical channels, as in BrainLM

model = load(a.mask_ratio).to(dev)
R = model.config.image_size; R = R[0] if isinstance(R, (list, tuple)) else R; ps = model.config.patch_size
L = (R // ps) ** 2

@torch.no_grad()
def val_metrics(idx, seed=123):
    """Masked reconstruction R2 and r on sessions idx with a fixed random mask (data region only)."""
    model.eval(); g = torch.Generator().manual_seed(seed); sse = sst = 0.0; xs, ys = [], []
    for i in np.where(idx)[0]:
        noise = torch.rand(1, L, generator=g).to(dev)
        with torch.autocast(**amp):
            o = model(pixel_values=pix_all[i:i + 1].to(dev), noise=noise)
        m = o.mask[0] > 0.5; y = pix_all[i, 0].to(dev); p = o.logits[0].float()
        yt, pt = y[m], p[m]; sse += ((yt - pt) ** 2).sum().item(); sst += ((yt - yt.mean()) ** 2).sum().item()
        xs.append(pt.cpu()); ys.append(yt.cpu())
    x = torch.cat(xs); y = torch.cat(ys)
    return dict(R2=1 - sse / sst, r=float(torch.corrcoef(torch.stack([x, y]))[0, 1]))

@torch.no_grad()
def embed_all():
    model.eval(); model.config.mask_ratio = 0.0
    hp = (R - P.shape[1]) // 2; wp = (R - P.shape[2]) // 2; c0, c1 = wp // ps, (wp + 199) // ps
    cls, mean = [], []
    for i in range(len(P)):
        pad = F.pad(pix_all[i:i + 1], (wp, wp, hp, hp), 'constant', -1).to(dev)
        with torch.autocast(**amp):
            o = model.vit(pad)
        hs = o.last_hidden_state.float(); ir = o.ids_restore
        tok = torch.gather(hs[:, 1:], 1, ir.unsqueeze(-1).repeat(1, 1, hs.shape[-1])).reshape(1, R // ps, R // ps, -1)
        cls.append(hs[0, 0].cpu().numpy()); mean.append(tok[0, :, c0:c1 + 1].mean((0, 1)).cpu().numpy())
    model.config.mask_ratio = a.mask_ratio
    return np.array(cls), np.array(mean)

tag = f'{a.model}_released' if a.epochs == 0 else f'{a.model}_fold{a.fold}'; os.makedirs(a.out, exist_ok=True)
log = dict(args=vars(a), n_train=int(tr.sum()), n_val=int(va.sum()), device=dev,
           gpu=torch.cuda.get_device_name(0) if dev == 'cuda' else None, history=[])
log['val_before'] = val_metrics(va); print('before', log['val_before'], flush=True)

opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.05, betas=(0.9, 0.95))
ids = np.where(tr)[0]; steps_ep = math.ceil(len(ids) / a.bs); total = 2 if a.smoke else max(1, a.epochs * steps_ep)
warm = max(1, int(0.05 * total))
sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm))))
step = 0; t0 = time.time()
for ep in range(a.epochs):
    model.train(); perm = np.random.permutation(ids); tl = []
    for k in range(0, len(perm), a.bs):
        b = perm[k:k + a.bs]
        with torch.autocast(**amp):
            loss = model(pixel_values=pix_all[b].to(dev)).loss
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sched.step(); step += 1; tl.append(loss.item())
        if step >= total: break
    rec = dict(epoch=ep + 1, train_loss=float(np.mean(tl)), minutes=(time.time() - t0) / 60)
    if (ep + 1) % 10 == 0 or step >= total: rec['val'] = val_metrics(va)
    log['history'].append(rec); print(rec, flush=True)
    if step >= total: break
log['val_after'] = val_metrics(va) if a.epochs > 0 else log['val_before']; print('after', log['val_after'], flush=True)

cls, mean = embed_all()
np.savez_compressed(os.path.join(a.out, f'emb_{tag}.npz'), cls=cls, mean=mean, dates=D['dates'])
json.dump(log, open(os.path.join(a.out, f'log_{tag}.json'), 'w'), indent=1)
print('done', tag, 'minutes', (time.time() - t0) / 60, flush=True)
