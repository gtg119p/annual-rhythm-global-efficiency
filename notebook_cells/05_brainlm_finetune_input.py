# Original analysis cells, copied verbatim from the analysis notebook, in the order they were run.
# They ran in one persistent Python session: later cells use variables set by earlier cells,
# and paths are those of the original analysis machine. "[Bash]" cells were shell commands.

# %% [Python] Prepare the BrainLM input array for the GPU package and check it reproduces the cached embeddings
import numpy as np, pandas as pd, glob, os, sys, torch
C_=os.environ['CS_WORKDIR']+'/.cache/'; REPO='/tmp/claude-0/-home-claude/c440600a-b326-55e1-b576-52a0682283df/scratchpad/blm/BrainLM'
fs=sorted(glob.glob('/mnt/user-data/outputs/Kirby_MNI_denoised_4D/Kirby_A424_timeseries_gm10000_*.npz'))
ad=[];TS=[]
for f in fs:
    A=np.load(f,allow_pickle=True); ad+=list(A['dates']); TS.append(A['timeseries'])
ad=pd.to_datetime(ad); TS=np.concatenate(TS).astype(np.float64)
Ez=np.load(C_+'kirby_brainlm_embeddings.npz',allow_pickle=True); ed=pd.to_datetime(Ez['dates'])
idx=[np.where(ad==d)[0][0] for d in ed]; X=TS[idx]                         # 156 x 200 x 424, same order as cached embeddings
Xd=X-X.mean(1,keepdims=True)
med=np.zeros(424); iqr=np.ones(424)
for k in range(424):
    v=Xd[:,:,k].ravel(); v=v[v!=0]
    if len(v): med[k]=np.median(v); q=np.percentile(v,[25,75]); iqr[k]=q[1]-q[0] if q[1]>q[0] else 1.0
YA=((Xd-med)/iqr)/5.6430855
coords=np.loadtxt(REPO+'/toolkit/atlases/A424_Coordinates.dat') if os.path.exists(REPO+'/toolkit/atlases/A424_Coordinates.dat') else None
print(coords.shape, coords[:2])
order=np.array(sorted(range(424),key=lambda k: coords[k,2]))
P=np.ascontiguousarray(np.transpose(YA,(0,2,1))[:,order,:]).astype(np.float32)    # 156 x 424 x 200
print(P.shape, np.isnan(P).sum(), P.std())
# sanity check against cached 111M native embeddings
sys.path.insert(0,REPO)
from transformers import ViTMAEConfig
from brainlm_mae.modeling_vit_mae_with_padding import ViTMAEForPreTraining
W=C_+'brainlm'
def load(name):
    cfg=ViTMAEConfig.from_pretrained(f'{W}/{name}')
    cfg.update({'mask_ratio':0.0,'timepoint_patching_size':20,'num_timepoints_per_voxel':200,'hidden_dropout_prob':0.0,'attention_probs_dropout_prob':0.0,'train_mode':'auto_encode'})
    return ViTMAEForPreTraining.from_pretrained(f'{W}/{name}',config=cfg).float().eval()
def embed(mdl,P):
    ps=mdl.config.patch_size; R=mdl.config.image_size
    pix=torch.from_numpy(P).unsqueeze(1).repeat(1,3,1,1)
    hp=(R-pix.shape[2])//2; wp=(R-pix.shape[3])//2
    pad=torch.nn.functional.pad(pix,(wp,wp,hp,hp),'constant',-1)
    with torch.no_grad(): o=mdl.vit(pad)
    hs=o.last_hidden_state; ir=o.ids_restore
    tok=torch.gather(hs[:,1:],1,ir.unsqueeze(-1).repeat(1,1,hs.shape[-1]))
    g=R//ps; tok=tok.reshape(len(P),g,g,-1)
    c0=wp//ps; c1=(wp+199)//ps
    return hs[:,0].numpy(), tok[:,:,c0:c1+1].mean((1,2)).numpy()
M=load('vitmae_111M'); print('image',M.config.image_size,'patch',M.config.patch_size)
cls,mn=embed(M,P[:3])
for a,b,nm in [(cls,Ez['111M_native_cls'][:3],'cls'),(mn,Ez['111M_native_mean'][:3],'mean')]:
    print(nm,[np.corrcoef(a[i],b[i])[0,1].round(5) for i in range(3)], np.abs(a-b).max())
np.savez_compressed(C_+'brainlm_input_kirby.npz',pix=P,dates=np.array([d.strftime('%Y-%m-%d') for d in ed]),order=order,med=med,iqr=iqr)

# %% [Python] Check the prepared input reproduces the cached BrainLM embeddings
def embed(mdl,P):
    ps=mdl.config.patch_size; R=mdl.config.image_size; R=R[0] if isinstance(R,(list,tuple)) else R
    pix=torch.from_numpy(P).unsqueeze(1).repeat(1,3,1,1)
    hp=(R-pix.shape[2])//2; wp=(R-pix.shape[3])//2
    pad=torch.nn.functional.pad(pix,(wp,wp,hp,hp),'constant',-1)
    with torch.no_grad(): o=mdl.vit(pad)
    hs=o.last_hidden_state; ir=o.ids_restore
    tok=torch.gather(hs[:,1:],1,ir.unsqueeze(-1).repeat(1,1,hs.shape[-1]))
    g=R//ps; tok=tok.reshape(len(P),g,g,-1)
    c0=wp//ps; c1=(wp+199)//ps
    return hs[:,0].numpy(), tok[:,:,c0:c1+1].mean((1,2)).numpy()
cls,mn=embed(M,P[:3])
for a,b,nm in [(cls,Ez['111M_native_cls'][:3],'cls'),(mn,Ez['111M_native_mean'][:3],'mean')]:
    print(nm,[np.corrcoef(a[i],b[i])[0,1].round(5) for i in range(3)], np.abs(a-b).max())
np.savez_compressed(C_+'brainlm_input_kirby.npz',pix=P,dates=np.array([d.strftime('%Y-%m-%d') for d in ed]),order=order,med=med,iqr=iqr)

# %% [Write] Write the package data file and smoke-test the fine-tuning script on CPU
r'''
import subprocess
PK='/tmp/claude-0/-home-claude/c440600a-b326-55e1-b576-52a0682283df/scratchpad/pkg/PES_BrainLM_finetune'
mot=pd.read_csv('/tmp/claude-0/-home-claude/c440600a-b326-55e1-b576-52a0682283df/scratchpad/mail/motion.csv'); mot['date']=pd.to_datetime(mot['Date'],format='%d-%m-%Y')
assert (mot.date.values==ed.values).all()
yrs=ed.year.values; block=np.where(yrs<=2010,0,yrs-2010); usable=(mot['Mean FD']<=0.5).values
print(np.bincount(block[usable]), usable.sum())
np.savez_compressed(PK+'/kirby_brainlm_input.npz',pix=P,dates=np.array([d.strftime('%Y-%m-%d') for d in ed]),block=block,usable=usable,parcel_order=order)
os.makedirs('/tmp/smokew',exist_ok=True)
if not os.path.exists('/tmp/smokew/vitmae_111M'): os.symlink(C_+'brainlm/vitmae_111M','/tmp/smokew/vitmae_111M')
r=subprocess.run([sys.executable,PK+'/finetune_brainlm.py','--model','111M','--fold','3','--smoke','--epochs','1','--weights','/tmp/smokew','--out','/tmp/smokeout'],capture_output=True,text=True,timeout=3000)
print(r.stdout[-3000:]); print(r.stderr[-3000:])
e=np.load('/tmp/smokeout/emb_111M_fold3.npz',allow_pickle=True); print(e['cls'].shape,e['mean'].shape)

# Note: finetune_brainlm.py, setup_env.sh, run_array.sbatch, run_all.sh and README.txt written in this turn
# are kept as the files that were copied to Box\PES_BrainLM_finetune and run on the AI@AU cluster.
'''

