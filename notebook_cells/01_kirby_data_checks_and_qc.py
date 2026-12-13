# Original analysis cells, copied verbatim from the analysis notebook, in the order they were run.
# They ran in one persistent Python session: later cells use variables set by earlier cells,
# and paths are those of the original analysis machine. "[Bash]" cells were shell commands.

# %% [Bash] Summarise Kirby_data folder listing
r'''
F=/root/.claude/projects/-home-claude/c440600a-b326-55e1-b576-52a0682283df/tool-results/mcp-remote-devices-device_list_dir-1793977224822.txt; python3 -I - "$F" <<'EOF'
import json,sys,re,collections,os
d=json.load(open(sys.argv[1])); e=d['entries']
print('entries',len(e),'truncated',d.get('truncated'))
dirs=[x['name'] for x in e if x['type']=='dir']
print('dirs (depth<=2):'); [print(' ',x) for x in dirs if x.count('\\')+x.count('/')<=1]
# group files by parent dir, count + total size + example
g=collections.defaultdict(lambda:[0,0,[]])
for x in e:
    if x['type']=='file':
        p=re.split(r'[\\/]',x['name']); par='/'.join(p[:-1]); g[par][0]+=1; g[par][1]+=x.get('size',0);
        if len(g[par][2])<3: g[par][2].append(p[-1])
for k in sorted(g):
    if g[k][0]>0: print(f"{k} | n={g[k][0]} | {g[k][1]/1e9:.2f} GB | {g[k][2]}")
EOF
'''

# %% [Bash] Classify functional file types
r'''
F=/root/.claude/projects/-home-claude/c440600a-b326-55e1-b576-52a0682283df/tool-results/mcp-remote-devices-device_list_dir-1793977224822.txt; python3 -I - "$F" <<'EOF'
import json,sys,re,collections
e=json.load(open(sys.argv[1]))['entries']
f=[x for x in e if x['type']=='file' and re.match(r'func[\\/]',x['name'])]
pat=collections.defaultdict(lambda:[0,0,None])
for x in f:
    n=re.split(r'[\\/]',x['name'])[-1]; k=re.sub(r'\d{8}','DATE',n); pat[k][0]+=1; pat[k][1]+=x.get('size',0); pat[k][2]=n
for k,v in sorted(pat.items()): print(f"{k:55s} n={v[0]:4d} avg={v[1]/max(v[0],1)/1e6:8.1f} MB  e.g. {v[2]}")
dates=sorted(set(re.findall(r'(\d{8})',' '.join(x['name'] for x in f))))
print('dates seen',len(dates),dates[:2],dates[-2:])
print([x['name'] for x in e if 'anat' in x['name']][:25])
EOF
'''

# %% [Bash] List CONN project and scripts entries
r'''
F=/root/.claude/projects/-home-claude/c440600a-b326-55e1-b576-52a0682283df/tool-results/mcp-remote-devices-device_list_dir-1793977224822.txt; python3 -I - "$F" <<'EOF'
import json,sys,re
e=json.load(open(sys.argv[1]))['entries']
for x in e:
    n=x['name']
    if n.startswith('conn_KirbyPreproc') or n.startswith('scripts') or n.startswith('preprocessing_screenshots') or (x['type']=='file' and '\\' not in n and '/' not in n):
        print(x['type'][0], n, round(x.get('size',0)/1e6,1))
EOF
'''

# %% [Bash] Summarise CONN results and read logfile
r'''
F=/root/.claude/projects/-home-claude/c440600a-b326-55e1-b576-52a0682283df/tool-results/mcp-remote-devices-device_list_dir-1793977254515.txt; python3 -I - "$F" <<'EOF'
import json,sys,re,collections
d=json.load(open(sys.argv[1])); e=d['entries']; print(len(e), d.get('truncated'))
pat=collections.defaultdict(lambda:[0,0,None])
for x in e:
    n=x['name']; k=re.sub(r'\d{3}','###',n); pat[(x['type'],k)][0]+=1; pat[(x['type'],k)][1]+=x.get('size',0); pat[(x['type'],k)][2]=n
for k,v in sorted(pat.items()): print(k[0],f"{k[1]:70s} n={v[0]:4d} avg={v[1]/max(v[0],1)/1e6:8.1f}MB e.g. {v[2]}")
EOF
L=/mnt/user-data/uploads/Ranga/Other_projects/Poldrack_fMRI_studies/Kirby_data/conn_KirbyPreproc/logfile.txt; sleep 2; wc -l $L; grep -n -i "preprocessing\|step\|functional_\|structural_\|fwhm\|smooth\|slice\|despik\|regression\|filter\|denois\|bandpass\|confound\|voxel" $L | head -60
'''

# %% [Bash] Read CONN preprocessing log
r'''
L=/mnt/user-data/uploads/Ranga/Other_projects/Poldrack_fMRI_studies/Kirby_data/conn_KirbyPreproc/logfile.txt; sed -n 1,80p $L | cut -c1-200; echo ...; grep -v "Saving SPM regressor\|Session [0-9]*\|^\s*$" $L | sed -n 1,400p | cut -c1-180 | awk '!seen[$0]++' | head -150
'''

# %% [Bash] Extract CONN preprocessing steps and parameters
r'''
L=/mnt/user-data/uploads/Ranga/Other_projects/Poldrack_fMRI_studies/Kirby_data/conn_KirbyPreproc/logfile.txt; grep -n "Preparing\|Performing\|^20[0-9][0-9]-\|fwhm\|vox\|bb\|\.prefix\|interp\|despik\|filter\|tpm\|template\|bbox\|resolution" $L | grep -v "scans(\|Saving SPM" | cut -c1-200 | awk '!seen[substr($0,index($0,":")+1)]++' | head -120
'''

# %% [Bash] Read normalization and denoising log sections
r'''
L=/mnt/user-data/uploads/Ranga/Other_projects/Poldrack_fMRI_studies/Kirby_data/conn_KirbyPreproc/logfile.txt; sed -n 1596,1660p $L | grep -v "scans(\|vols(\|\.data(" | cut -c1-200; echo ====; sed -n 1656,1849p $L | grep -v "Saving SPM\|dwufunc_20[0-9]*.nii\b" | cut -c1-220 | awk '!seen[$0]++' | head -120; grep -c "dwufunc" $L; grep -m5 -n "dwufunc\|prefix" $L | cut -c1-200
'''

# %% [Bash] Inspect dwufunc file and shared CC200 time series
r'''
sleep 8; pip install -q h5py scipy --break-system-packages 2>&1 | tail -0; D=/mnt/user-data/uploads/Ranga/Other_projects/Poldrack_fMRI_studies/Kirby_data; ls -la $D/func $D/_FINAL/"ROI time series data"; python3 -I - <<EOF
import nibabel as nib, numpy as np, scipy.io as sio
D='$D'
im=nib.load(D+'/func/dwufunc_20101216.nii.gz'); print(im.shape, im.header.get_zooms(), im.get_data_dtype()); print(np.round(im.affine,2))
x=np.asarray(im.dataobj,dtype=np.float32)
m=np.abs(x).sum(3)>0; v=x[m]; print('nonzero vox',m.sum())
print('voxel mean: median',np.median(v.mean(1)),'pct5/95',np.percentile(v.mean(1),[5,95]))
print('voxel sd median',np.median(v.std(1)))
f=np.fft.rfftfreq(200,2.0); P=np.abs(np.fft.rfft(v-v.mean(1,keepdims=True),axis=1))**2
tot=P.sum(1); print('power frac <0.01Hz',np.median(P[:,(f>0)&(f<0.01)].sum(1)/tot),' >0.1Hz',np.median(P[:,f>0.1].sum(1)/tot))
t=np.arange(200); r=np.array([np.corrcoef(t,vv)[0,1] for vv in v[::50]]); print('median |r| with time',np.median(np.abs(r)))
ts=sio.loadmat(D+'/_FINAL/ROI time series data/ts_cc200_all.mat')['ts_cc200_all']; print('ts',ts.shape)
s=ts[:,:,list(range(156))]
y=ts[:,:,0]; print('ROI mean/sd (session1):',np.round(y.mean(0)[:3],3),np.round(y.std(0)[:3],3))
Py=np.abs(np.fft.rfft(y-y.mean(0),axis=0))**2; print('ts power frac >0.1Hz',np.median(Py[f>0.1].sum(0)/Py.sum(0)), '<0.01',np.median(Py[(f>0)&(f<0.01)].sum(0)/Py.sum(0)))
EOF
'''

# %% [Bash] Test which file the shared CC200 series came from
r'''
sleep 6; D=/mnt/user-data/uploads/Ranga/Other_projects/Poldrack_fMRI_studies/Kirby_data; cat $D/scripts/timeseries_extract/eigenvariate_timeseries.m; python3 -I - <<EOF
import nibabel as nib, numpy as np, scipy.io as sio, re, json
D='$D'
# session index of 20101216 from dir listing order
F='/root/.claude/projects/-home-claude/c440600a-b326-55e1-b576-52a0682283df/tool-results/mcp-remote-devices-device_list_dir-1793977224822.txt'
e=json.load(open(F))['entries']
dates=sorted(set(re.findall(r'dwufunc_(\d{8})_deconv_filt',' '.join(x['name'] for x in e))))
k=dates.index('20101216'); print('n dates',len(dates),'index',k)
ts=sio.loadmat(D+'/_FINAL/ROI time series data/ts_cc200_all.mat')['ts_cc200_all'][:,:,k]
at=np.asarray(nib.load(D+'/scripts/timeseries_extract/cc200_atlas/cc200_all_ROIs_combined_2mm.nii').dataobj)
labs=np.unique(at); labs=labs[labs>0]; print('labels',len(labs))
def eig(Y):  # Y voxels x time
    Y=np.nan_to_num(Y); Yc=Y.T  # time x vox
    u,s,vt=np.linalg.svd(Yc,full_matrices=False); return u[:,0]*s[0]
for name in ['dwufunc_20101216_deconv_filt.nii.gz','dwufunc_20101216.nii.gz']:
    x=np.asarray(nib.load(D+'/func/'+name).dataobj,dtype=np.float32)
    rs=[]
    for j,l in enumerate(labs[:30]):
        Y=x[at==l]; m=np.abs(np.corrcoef(eig(Y), ts[:,j])[0,1]); mm=np.abs(np.corrcoef(Y.mean(0), ts[:,j])[0,1]); rs.append((m,mm))
    rs=np.array(rs); print(name,'median |r| eigenvariate',np.median(rs[:,0]).round(4),' mean-ts',np.median(rs[:,1]).round(4))
EOF
'''

# %% [Bash] Summarise SIMON_data folder listing
r'''
F=/root/.claude/projects/-home-claude/c440600a-b326-55e1-b576-52a0682283df/tool-results/mcp-remote-devices-device_list_dir-1793977420047.txt; python3 -I - "$F" <<'EOF'
import json,sys,re,collections
d=json.load(open(sys.argv[1])); e=d['entries']; print(len(e),'truncated',d.get('truncated'))
for x in e:
    if x['type']=='dir' and x['name'].count('\\')+x['name'].count('/')<=2: print('D',x['name'])
pat=collections.defaultdict(lambda:[0,0,None])
for x in e:
    if x['type']!='file': continue
    p=re.split(r'[\\/]',x['name']); par='/'.join(p[:-1]); n=re.sub(r'\d+','#',p[-1]); k=(par if par.count('/')<2 else '/'.join(par.split('/')[:2])+'/…', n)
    pat[k][0]+=1; pat[k][1]+=x.get('size',0); pat[k][2]=x['name']
for k,v in sorted(pat.items()):
    if v[0]>=1: print(f"{k[0][:60]:60s} {k[1][:60]:60s} n={v[0]:4d} {v[1]/1e9:6.2f}GB e.g. {v[2][-70:]}")
EOF
'''

# %% [Bash] Classify SIMON session files
r'''
F=/root/.claude/projects/-home-claude/c440600a-b326-55e1-b576-52a0682283df/tool-results/mcp-remote-devices-device_list_dir-1793977420047.txt; python3 -I - "$F" <<'EOF'
import json,sys,re,collections
e=json.load(open(sys.argv[1]))['entries']
pat=collections.defaultdict(lambda:[0,0,set(),None])
for x in e:
    if x['type']!='file': continue
    p=re.split(r'[\\/]',x['name'])
    if p[0]!='data': continue
    n=re.sub(r'ses-\d+[a-e]?','ses-X',p[-1]); n=re.sub(r'run-\d+','run-#',n)
    pat[n][0]+=1; pat[n][1]+=x.get('size',0); pat[n][2].add(p[1]); pat[n][3]=x['name']
for k,v in sorted(pat.items(), key=lambda t:-t[1][0]): print(f"{k[:75]:75s} n={v[0]:3d} sessions={len(v[2]):3d} avg={v[1]/v[0]/1e6:7.1f}MB e.g. {v[3]}")
EOF
'''

# %% [Bash] Check SIMON preprocessed 4D header
r'''
sleep 10; f="/mnt/user-data/uploads/Ranga/Other_projects/Poldrack_fMRI_studies/SIMON_data/data/ses-073/dwusub-032633_ses-073_task-rest_run-1_preprocessed.nii.gz"; ls -la "$f"; python3 -I - "$f" <<'EOF'
import nibabel as nib, numpy as np, sys
im=nib.load(sys.argv[1]); print(im.shape, im.header.get_zooms()); print(np.round(im.affine,2))
x=np.asarray(im.dataobj,dtype=np.float32); m=np.abs(x).sum(3)>0; v=x[m]
f=np.fft.rfftfreq(x.shape[3],2.0)
P=np.abs(np.fft.rfft(v-v.mean(1,keepdims=True),axis=1))**2; tot=P.sum(1)
print('nonzero',m.sum(),'mean median',np.median(v.mean(1)),'pow<0.01',np.median(P[:,(f>0)&(f<0.01)].sum(1)/tot),'>0.1',np.median(P[:,f>0.1].sum(1)/tot))
EOF
'''

# %% [Bash] Test whether motion was regressed from dwufunc
r'''
sleep 3; D=/mnt/user-data/uploads/Ranga/Other_projects/Poldrack_fMRI_studies/Kirby_data/func; python3 -I - <<EOF
import scipy.io as sio, numpy as np, nibabel as nib
r=sio.loadmat('$D/art_regression_outliers_and_movement_ufunc_20101216.mat'); print({k:np.shape(v) for k,v in r.items() if not k.startswith('__')})
R=r['R']; mot=R[:,-6:]; print('motion cols sd',mot.std(0).round(4))
x=np.asarray(nib.load('$D/dwufunc_20101216.nii.gz').dataobj,dtype=np.float32); m=np.abs(x).sum(3)>0; v=x[m][::20]; v=v-v.mean(1,keepdims=True)
M=np.column_stack([mot, np.vstack([np.zeros((1,6)),np.diff(mot,axis=0)])]); M=M-M.mean(0)
# fraction of voxel variance explained by 12 motion regressors
B=np.linalg.lstsq(M,v.T,rcond=None)[0]; fit=(M@B).T; r2=(fit**2).sum(1)/(v**2).sum(1)
print('median R2 of motion12 in dwufunc',np.median(r2).round(4),' (chance for 12 regs/200 tp ~0.06)')
# compare against raw-ish: use deconv? not available; also check WM-like global: correlation of global mean with motion
g=v.mean(0); print('global-signal R2 with motion12', (1-((g-M@np.linalg.lstsq(M,g,rcond=None)[0])**2).sum()/(g**2).sum()).round(4))
EOF
'''

# %% [Bash] Write QC script and test on pilot session
r'''
U=/mnt/user-data/uploads/Ranga/Other_projects/Poldrack_fMRI_studies; rm -f "$U/Kirby_data/func/dwufunc_20101216_deconv_filt.nii.gz" "$U/SIMON_data/data/ses-073/"*.nii.gz 2>/dev/null; S=/tmp/claude-0/-home-claude/c440600a-b326-55e1-b576-52a0682283df/scratchpad; mkdir -p $S/qc/ts $S/qc/means /mnt/user-data/outputs/Kirby_MNI_denoised_4D; cat > $S/qc_kirby.py <<'EOF'
import sys, os, glob, json, numpy as np, nibabel as nib, pandas as pd
S='/tmp/claude-0/-home-claude/c440600a-b326-55e1-b576-52a0682283df/scratchpad'
SRC='/mnt/user-data/uploads/Ranga/Other_projects/Poldrack_fMRI_studies/Kirby_data/func'
DST='/mnt/user-data/outputs/Kirby_MNI_denoised_4D'
atlas_img=nib.load(S+'/blm/BrainLM/toolkit/atlases/A424+2mm.nii.gz'); atlas=np.asarray(atlas_img.dataobj).astype(int)
REF_AFF=atlas_img.affine
labels=np.arange(1,425); lab_idx=[np.flatnonzero(atlas.ravel()==l) for l in labels]
TR=2.0; f=np.fft.rfftfreq(200,TR)
rows_path=S+'/qc/qc_rows.jsonl'
done=set(json.loads(l)['date'] for l in open(rows_path)) if os.path.exists(rows_path) else set()
for p in sorted(glob.glob(SRC+'/dwufunc_*.nii.gz')):
    date=os.path.basename(p)[8:16]
    if date in done: continue
    im=nib.load(p); x=np.asarray(im.dataobj,dtype=np.float32)
    r={'date':date,'shape':list(x.shape),'zooms':[float(z) for z in im.header.get_zooms()[:3]],
       'affine_match_A424':bool(np.allclose(im.affine,REF_AFF,atol=1e-3)),'n_nan':int(np.isnan(x).sum())}
    x=np.nan_to_num(x); X=x.reshape(-1,x.shape[3])
    sd=X.std(1); mu=X.mean(1); sig=sd>0
    r['n_signal_vox']=int(sig.sum())
    gm=float(mu[sig].mean()); r['grand_mean']=gm
    r['tsnr_median']=float(np.median(mu[sig]/sd[sig]))
    # spectrum / drift on a voxel sample
    V=X[np.flatnonzero(sig)[::25]]; Vc=V-V.mean(1,keepdims=True)
    P=np.abs(np.fft.rfft(Vc,axis=1))**2; tot=P.sum(1)+1e-12
    r['pow_lt_001']=float(np.median(P[:,(f>0)&(f<0.01)].sum(1)/tot)); r['pow_gt_01']=float(np.median(P[:,f>0.1].sum(1)/tot))
    t=np.arange(200)-99.5; r['median_abs_r_time']=float(np.median(np.abs(Vc@t/np.sqrt((Vc**2).sum(1)*(t**2).sum()+1e-12))))
    # A424
    Xs=X*(10000.0/gm)
    ts=np.zeros((x.shape[3],424),np.float32); cov=np.zeros(424)
    for i,idx in enumerate(lab_idx):
        ok=idx[sig[idx]]; cov[i]=len(ok)/len(idx)
        if len(ok): ts[:,i]=Xs[ok].mean(0)
    np.save(S+f'/qc/ts/A424_gm10000_{date}.npy',ts); np.save(S+f'/qc/cov_{date}.npy',cov)
    d=ts-ts.mean(0); iqr=np.percentile(d,75,0)-np.percentile(d,25,0)
    r['A424_cov_min']=float(cov.min()); r['A424_n_cov_lt80']=int((cov<0.8).sum()); r['A424_n_cov0']=int((cov==0).sum()); r['A424_mean_cov']=float(cov.mean())
    r['A424_median_IQR_gm10000']=float(np.median(iqr[cov>0]))
    np.save(S+f'/qc/means/mean_{date}.npy',mu.reshape(x.shape[:3]).astype(np.float32))
    np.save(S+f'/qc/means/sig_{date}.npy',sig.reshape(x.shape[:3]))
    open(rows_path,'a').write(json.dumps(r)+'\n')
    os.replace(p, DST+'/'+os.path.basename(p))
    print(date, r['shape'], r['affine_match_A424'], r['n_nan'], r['n_signal_vox'], round(gm,1), round(r['tsnr_median'],1), round(r['pow_lt_001'],5), round(r['pow_gt_01'],3), r['A424_n_cov_lt80'], round(r['A424_median_IQR_gm10000'],1))
EOF
cd $S && python3 -I qc_kirby.py; df -h / | tail -1
'''

# %% [Bash] Fix move step and rerun on pilot session
r'''
S=/tmp/claude-0/-home-claude/c440600a-b326-55e1-b576-52a0682283df/scratchpad; sed -i 's|    os.replace(p, DST+./.+os.path.basename(p))|    import shutil; shutil.copyfile(p, DST+"/"+os.path.basename(p)); os.remove(p)|' $S/qc_kirby.py; grep -n "shutil" $S/qc_kirby.py; rm -f $S/qc/qc_rows.jsonl; cd $S && time python3 -I qc_kirby.py; ls -la /mnt/user-data/outputs/Kirby_MNI_denoised_4D
'''

# %% [Bash] Run QC on first staged batch
r'''
S=/tmp/claude-0/-home-claude/c440600a-b326-55e1-b576-52a0682283df/scratchpad; python3 - <<'EOF'
p='/tmp/claude-0/-home-claude/c440600a-b326-55e1-b576-52a0682283df/scratchpad/qc_kirby.py'
s=open(p).read()
s=s.replace("    im=nib.load(p); x=np.asarray(im.dataobj,dtype=np.float32)\n","    import time\n    s0=os.path.getsize(p); time.sleep(0.5)\n    if os.path.getsize(p)!=s0: print('still arriving',date); continue\n    try:\n        im=nib.load(p); x=np.asarray(im.dataobj,dtype=np.float32)\n    except Exception as ex:\n        print('read fail',date,ex); continue\n")
open(p,'w').write(s)
EOF
sleep 15; ls /mnt/user-data/uploads/Ranga/Other_projects/Poldrack_fMRI_studies/Kirby_data/func/ | wc -l; cd $S && python3 -I qc_kirby.py 2>&1 | tail -25
'''

# %% [Bash] Run QC on second batch
r'''
S=/tmp/claude-0/-home-claude/c440600a-b326-55e1-b576-52a0682283df/scratchpad; sleep 10; cd $S && python3 -I qc_kirby.py 2>&1 | tail -30; wc -l $S/qc/qc_rows.jsonl
'''

# %% [Bash] Run QC on third batch
r'''
S=/tmp/claude-0/-home-claude/c440600a-b326-55e1-b576-52a0682283df/scratchpad; sleep 10; cd $S && python3 -I qc_kirby.py 2>&1 | tail -34; wc -l $S/qc/qc_rows.jsonl
'''

# %% [Bash] Run QC on fourth batch
r'''
S=/tmp/claude-0/-home-claude/c440600a-b326-55e1-b576-52a0682283df/scratchpad; sleep 10; cd $S && python3 -I qc_kirby.py 2>&1 | tail -34; wc -l $S/qc/qc_rows.jsonl
'''

# %% [Bash] Run QC on fifth batch
r'''
S=/tmp/claude-0/-home-claude/c440600a-b326-55e1-b576-52a0682283df/scratchpad; sleep 10; cd $S && python3 -I qc_kirby.py 2>&1 | tail -34; wc -l $S/qc/qc_rows.jsonl
'''

# %% [Bash] Run QC on final batch
r'''
S=/tmp/claude-0/-home-claude/c440600a-b326-55e1-b576-52a0682283df/scratchpad; sleep 10; cd $S && python3 -I qc_kirby.py 2>&1 | tail -14; wc -l $S/qc/qc_rows.jsonl; ls /mnt/user-data/outputs/Kirby_MNI_denoised_4D | wc -l; ls /mnt/user-data/uploads/Ranga/Other_projects/Poldrack_fMRI_studies/Kirby_data/func/
'''

# %% [Bash] Aggregate QC across all 156 sessions
r'''
sleep 3; S=/tmp/claude-0/-home-claude/c440600a-b326-55e1-b576-52a0682283df/scratchpad; cat > $S/qc_agg.py <<'EOF'
import json, numpy as np, pandas as pd, nibabel as nib, scipy.io as sio, datetime as dt
from scipy import stats
S='/tmp/claude-0/-home-claude/c440600a-b326-55e1-b576-52a0682283df/scratchpad'
R=pd.DataFrame([json.loads(l) for l in open(S+'/qc/qc_rows.jsonl')]).sort_values('date').reset_index(drop=True)
D=pd.to_datetime(R.date); R['doy']=D.dt.dayofyear; R['t_years']=(D-D.min()).dt.days/365.25
print('n',len(R),'dates unique',R.date.nunique(),'first/last',R.date.iloc[0],R.date.iloc[-1])
print('missing release dates present?', [d for d in ['20100709','20120315'] if d in set(R.date)])
print('flagged discards present', [d for d in ['20120823','20130510'] if d in set(R.date)])
print('all shapes ok', all(s==[91,109,91,200] for s in R['shape']), 'affine ok', R.affine_match_A424.all(), 'nan counts', R.n_nan.unique(), 'signal vox', R.n_signal_vox.unique())
# mask identity across sessions
sig0=np.load(S+'/qc/means/sig_20091207.npy'); same=all((np.load(S+f'/qc/means/sig_{d}.npy')==sig0).all() for d in R.date); print('identical signal mask all sessions', same)
bm=np.asarray(nib.load('/mnt/user-data/uploads/Ranga/Other_projects/Poldrack_fMRI_studies/Kirby_data/_FINAL/BrainMask_05_91x109x91.nii').dataobj)>0.5
atl=np.asarray(nib.load(S+'/blm/BrainLM/toolkit/atlases/A424+2mm.nii.gz').dataobj).astype(int)
print('BrainMask vox',bm.sum(),'signal∩brainmask',(sig0&bm).sum(),'brainmask outside signal',(bm&~sig0).sum(),'Dice',2*(sig0&bm).sum()/(sig0.sum()+bm.sum()))
print('A424 voxels',(atl>0).sum(),'A424 vox outside signal mask',((atl>0)&~sig0).sum())
# inter-session alignment: corr of each mean image with grand mean (within mask)
M=np.stack([np.load(S+f'/qc/means/mean_{d}.npy')[sig0] for d in R.date]); Mn=M/M.mean(1,keepdims=True); G=Mn.mean(0)
R['meanimg_r']=[np.corrcoef(m,G)[0,1] for m in Mn]
med=R.meanimg_r.median(); mad=stats.median_abs_deviation(R.meanimg_r); R['meanimg_outlier']=R.meanimg_r<med-3*mad*1.4826
print('mean-image r with grand mean: min %.4f median %.4f max %.4f; outliers(3 MAD): %s'%(R.meanimg_r.min(),med,R.meanimg_r.max(), list(R.date[R.meanimg_outlier])))
# parcel signal level: per-parcel mean intensity relative to median parcel (grand mean scaled ts mean)
TS={d:np.load(S+f'/qc/ts/A424_gm10000_{d}.npy') for d in R.date}
lev=np.stack([TS[d].mean(0) for d in R.date]); rel=lev/np.median(lev,1,keepdims=True)
lowp=(rel<0.5).mean(0); print('parcels with mean signal <50% of median parcel in >=1 session:',int((lowp>0).sum()),' in all sessions:',int((lowp==1).sum()), 'labels(all):', list(np.flatnonzero(lowp==1)+1)[:30])
# per-parcel tSNR-like: temporal SD
tsd=np.stack([TS[d].std(0) for d in R.date]); print('parcels with zero temporal SD in any session', int((tsd==0).any(0).sum()))
# seasonal / trend confound tests for QC metrics
c=np.cos(2*np.pi*R.doy/365.25); s=np.sin(2*np.pi*R.doy/365.25)
def seas(y):
    X=np.column_stack([np.ones(len(y)),R.t_years,c,s]); X0=X[:,:2]
    b=np.linalg.lstsq(X,y,rcond=None)[0]; b0=np.linalg.lstsq(X0,y,rcond=None)[0]
    rss=((y-X@b)**2).sum(); rss0=((y-X0@b0)**2).sum(); F=((rss0-rss)/2)/(rss/(len(y)-4)); p=1-stats.f.cdf(F,2,len(y)-4)
    rt=stats.pearsonr(R.t_years,y); return F,p,np.hypot(b[2],b[3]),rt[0],rt[1]
lowcov_mean=np.array([ (rel[i]<0.5).sum() for i in range(len(R))])
for k,y in [('meanimg_r',R.meanimg_r.values),('tsnr_median',R.tsnr_median.values),('grand_mean',R.grand_mean.values),('A424_median_IQR_gm10000',R.A424_median_IQR_gm10000.values),('n_lowsignal_parcels',lowcov_mean.astype(float))]:
    F,p,amp,r,pr=seas(y); print(f'{k:26s} mean {np.mean(y):9.3f} sd {np.std(y):8.3f} | annual F={F:5.2f} p={p:.3f} amp={amp:.4f} | linear-time r={r:+.2f} p={pr:.3g}')
print('IQR gm10000 per session: min %.1f median %.1f max %.1f ; reference median 46.21 -> ratio median %.2f'%(R.A424_median_IQR_gm10000.min(),R.A424_median_IQR_gm10000.median(),R.A424_median_IQR_gm10000.max(),R.A424_median_IQR_gm10000.median()/46.21158))
print('pow<0.01 max',R.pow_lt_001.max(),' pow>0.1 range',R.pow_gt_01.min(),R.pow_gt_01.max(),' |r time| max',R.median_abs_r_time.max())
# homotopic sanity check
co=pd.read_csv(S+'/blm/BrainLM/toolkit/atlases/A424_Coordinates.dat',sep=r'\s+',header=None,names=['i','x','y','z'])
xyz=co[['x','y','z']].values; mir=xyz.copy(); mir[:,0]*=-1
from scipy.spatial import cKDTree
dd,ii=cKDTree(xyz).query(mir); pairs=[(a,b) for a,(b,d0) in enumerate(zip(ii,dd)) if d0<8 and a<b and abs(xyz[a,0])>8]
homo=[];allr=[]
for d in R.date:
    C=np.corrcoef(TS[d].T); iu=np.triu_indices(424,1); allr.append(np.nanmedian(C[iu])); homo.append(np.nanmedian([C[a,b] for a,b in pairs]))
print('homotopic pairs',len(pairs),' median homotopic r %.3f vs median all-pairs r %.3f (min session homotopic %.3f)'%(np.median(homo),np.median(allr),np.min(homo)))
# correspondence with shared CC200 data (same sessions): per-session mean FC
ts_cc=sio.loadmat('/mnt/user-data/uploads/Ranga/Other_projects/Poldrack_fMRI_studies/Kirby_data/_FINAL/ROI time series data/ts_cc200_all.mat')['ts_cc200_all']
iu2=np.triu_indices(190,1)
mcc=np.array([np.arctanh(np.clip(np.corrcoef(ts_cc[:,:,k].T)[iu2],-.999,.999)).mean() for k in range(156)])
ma=np.array([np.arctanh(np.clip(np.corrcoef(TS[d].T)[np.triu_indices(424,1)],-.999,.999)).mean() for d in R.date])
print('per-session mean FC: A424(dwufunc) vs CC200(shared) Spearman rho=%.3f p=%.2g'%stats.spearmanr(ma,mcc))
R.to_csv(S+'/qc/kirby_dwufunc_qc_table.csv',index=False)
EOF
python3 -I $S/qc_agg.py
'''

# %% [Bash] Estimate inter-session misalignment of mean images
r'''
S=/tmp/claude-0/-home-claude/c440600a-b326-55e1-b576-52a0682283df/scratchpad; python3 -I - <<'EOF'
import numpy as np, pandas as pd
from scipy import ndimage, stats
S='/tmp/claude-0/-home-claude/c440600a-b326-55e1-b576-52a0682283df/scratchpad'
R=pd.read_csv(S+'/qc/kirby_dwufunc_qc_table.csv',dtype={'date':str})
sig=np.load(S+'/qc/means/sig_20091207.npy')
def prep(m):
    m=m/np.median(m[sig]); m=np.where(sig,m,0)
    hp=m-ndimage.gaussian_filter(m,4)   # remove smooth bias field
    return hp
imgs=[prep(np.load(S+f'/qc/means/mean_{d}.npy')) for d in R.date]
G=np.mean(imgs,0)
def shift(a,b):
    # phase correlation with sub-voxel refinement (parabolic)
    F=np.fft.fftn(a)*np.conj(np.fft.fftn(b)); F/=np.abs(F)+1e-9; c=np.real(np.fft.ifftn(F))
    p=np.array(np.unravel_index(np.argmax(c),c.shape)); sh=[]
    for ax in range(3):
        n=c.shape[ax]; i=p[ax]; idx=lambda k: tuple(((p[j] if j!=ax else (k%n)) for j in range(3)))
        y0,y1,y2=c[idx(i-1)],c[idx(i)],c[idx(i+1)]; d=0.5*(y0-y2)/(y0-2*y1+y2+1e-12)
        s=i+d; s=s-n if s>n/2 else s; sh.append(s)
    return np.array(sh)*2.0  # mm
sh=np.array([shift(im,G) for im in imgs]); mag=np.linalg.norm(sh,axis=1)
r_hp=[np.corrcoef(im[sig],G[sig])[0,1] for im in imgs]
R['shift_mm']=mag; R['hp_r']=r_hp
print('translation vs mean (mm): median %.2f  95th %.2f  max %.2f; n>1mm %d'%(np.median(mag),np.percentile(mag,95),mag.max(),(mag>1).sum()))
print('edge (high-pass) image r: min %.3f median %.3f'%(np.min(r_hp),np.median(r_hp)))
print(R.loc[R.meanimg_outlier, ['date','meanimg_r','hp_r','shift_mm']].round(3).to_string(index=False))
print('worst 5 by hp_r'); print(R.nsmallest(5,'hp_r')[['date','meanimg_r','hp_r','shift_mm']].round(3).to_string(index=False))
R.to_csv(S+'/qc/kirby_dwufunc_qc_table.csv',index=False)
EOF
'''

# %% [Bash] Test seasonal structure in parcel intensity and amplitude
r'''
S=/tmp/claude-0/-home-claude/c440600a-b326-55e1-b576-52a0682283df/scratchpad; python3 -I - <<'EOF'
import numpy as np, pandas as pd
from scipy import stats
S='/tmp/claude-0/-home-claude/c440600a-b326-55e1-b576-52a0682283df/scratchpad'
R=pd.read_csv(S+'/qc/kirby_dwufunc_qc_table.csv',dtype={'date':str})
TS={d:np.load(S+f'/qc/ts/A424_gm10000_{d}.npy') for d in R.date}
lev=np.log(np.stack([TS[d].mean(0) for d in R.date]))     # parcel intensity level (log) after grand-mean scaling
amp=np.log(np.stack([TS[d].std(0) for d in R.date]))      # parcel BOLD amplitude
co=pd.read_csv(S+'/blm/BrainLM/toolkit/atlases/A424_Coordinates.dat',sep=r'\s+',header=None,names=['i','x','y','z'])
D=pd.to_datetime(R.date); doy=D.dt.dayofyear.values; t=((D-D.min()).dt.days/365.25).values
c=np.cos(2*np.pi*doy/365.25); s=np.sin(2*np.pi*doy/365.25)
def seasF(y):
    X=np.column_stack([np.ones(len(y)),t,c,s]); X0=X[:,:2]
    rss=((y-X@np.linalg.lstsq(X,y,rcond=None)[0])**2).sum(); rss0=((y-X0@np.linalg.lstsq(X0,y,rcond=None)[0])**2).sum()
    F=((rss0-rss)/2)/(rss/(len(y)-4)); return F,1-stats.f.cdf(F,2,len(y)-4)
print('parcel level: median across-session SD of log level %.3f (i.e. ~%.1f%%)'%(np.median(lev.std(0)),100*np.median(lev.std(0))))
for name,Mx in [('level',lev),('amplitude',amp)]:
    Z=Mx-Mx.mean(0); U,Sv,Vt=np.linalg.svd(Z,full_matrices=False); ve=Sv**2/np.sum(Sv**2)
    print(f'--- {name}: PC variance explained', np.round(ve[:4],3))
    for k in range(3):
        sc=U[:,k]*Sv[k]; F,p=seasF(sc); ry=stats.pearsonr(Vt[k],co.y)[0]; rz=stats.pearsonr(Vt[k],co.z)[0]; rx=stats.pearsonr(Vt[k],np.abs(co.x))[0]
        print(f'  PC{k+1}: annual F={F:5.2f} p={p:.3f} | trend r={stats.pearsonr(sc,t)[0]:+.2f} | loading vs y r={ry:+.2f}, z r={rz:+.2f}, |x| r={rx:+.2f}')
    # mass-univariate: fraction of parcels with seasonal p<0.05
    ps=np.array([seasF(Mx[:,j])[1] for j in range(424)]); print(f'  parcels with annual p<0.05: {np.mean(ps<0.05):.2f} (chance 0.05); p<0.001: {np.mean(ps<0.001):.3f}')
EOF
'''

# %% [Bash] Find parcels with non-positive mean level
r'''
S=/tmp/claude-0/-home-claude/c440600a-b326-55e1-b576-52a0682283df/scratchpad; python3 -I - <<'EOF'
import numpy as np, pandas as pd
S='/tmp/claude-0/-home-claude/c440600a-b326-55e1-b576-52a0682283df/scratchpad'
R=pd.read_csv(S+'/qc/kirby_dwufunc_qc_table.csv',dtype={'date':str})
lev=np.stack([np.load(S+f'/qc/ts/A424_gm10000_{d}.npy').mean(0) for d in R.date])
bad=np.argwhere(lev<=0); print(len(bad)); print(np.unique(bad[:,1]+1, return_counts=True))
print('min level per parcel (lowest 8):', np.sort(lev.min(0))[:8].round(1), 'median parcel level', np.median(lev).round(0))
EOF
'''

# %% [Bash] Inspect parcel 405 and negative-mean voxels
r'''
S=/tmp/claude-0/-home-claude/c440600a-b326-55e1-b576-52a0682283df/scratchpad; python3 -I - <<'EOF'
import numpy as np, pandas as pd, nibabel as nib
S='/tmp/claude-0/-home-claude/c440600a-b326-55e1-b576-52a0682283df/scratchpad'
R=pd.read_csv(S+'/qc/kirby_dwufunc_qc_table.csv',dtype={'date':str})
atl=np.asarray(nib.load(S+'/blm/BrainLM/toolkit/atlases/A424+2mm.nii.gz').dataobj).astype(int)
co=pd.read_csv(S+'/blm/BrainLM/toolkit/atlases/A424_Coordinates.dat',sep=r'\s+',header=None,names=['i','x','y','z'])
for L in [405,93]:
    v=np.argwhere(atl==L); print(L,'nvox',len(v),'coord',co.loc[L-1,['x','y','z']].values, 'vox z-range',v[:,2].min(),v[:,2].max())
lev=np.stack([np.load(S+f'/qc/ts/A424_gm10000_{d}.npy').mean(0) for d in R.date])
x=lev[:,404]; print('405 level: min %.0f p5 %.0f median %.0f max %.0f; sessions <1000:'%(x.min(),np.percentile(x,5),np.median(x),x.max()), list(R.date[x<1000]))
x=lev[:,92]; print('93 level: min %.0f median %.0f'%(x.min(),np.median(x)))
# voxel-level: in session with negative, how many voxels negative mean
d=R.date[np.argmin(lev[:,404])]; m=np.load(S+f'/qc/means/mean_{d}.npy'); sig=np.load(S+'/qc/means/sig_20091207.npy')
print(d,'voxels with negative mean in signal mask:',int(((m<0)&sig).sum()),' in parcel 405:',int(((m<0)&(atl==405)).sum()),'/',int((atl==405).sum()))
allneg=sum(int(((np.load(S+f'/qc/means/mean_{dd}.npy')<0)&sig).sum()) for dd in R.date); print('total negative-mean voxel-sessions',allneg)
EOF
'''

# %% [Bash] Locate negative-mean voxels relative to atlas
r'''
S=/tmp/claude-0/-home-claude/c440600a-b326-55e1-b576-52a0682283df/scratchpad; python3 -I - <<'EOF'
import numpy as np, pandas as pd, nibabel as nib
S='/tmp/claude-0/-home-claude/c440600a-b326-55e1-b576-52a0682283df/scratchpad'
R=pd.read_csv(S+'/qc/kirby_dwufunc_qc_table.csv',dtype={'date':str})
atl=np.asarray(nib.load(S+'/blm/BrainLM/toolkit/atlases/A424+2mm.nii.gz').dataobj).astype(int)
bm=np.asarray(nib.load('/mnt/user-data/uploads/Ranga/Other_projects/Poldrack_fMRI_studies/Kirby_data/_FINAL/BrainMask_05_91x109x91.nii').dataobj)>0.5
inA=atl>0; tot=0; totA=0; totB=0
for d in R.date:
    m=np.load(S+f'/qc/means/mean_{d}.npy'); n=m<0; tot+=n.sum(); totA+=(n&inA).sum(); totB+=(n&bm).sum()
print('neg-mean voxels per session avg: all %.0f, inside A424 %.1f, inside brain mask %.0f'%(tot/156,totA/156,totB/156))
print('A424 voxels',inA.sum())
EOF
'''

# %% [Bash] Test seasonal structure in parcel level and amplitude
r'''
S=/tmp/claude-0/-home-claude/c440600a-b326-55e1-b576-52a0682283df/scratchpad; python3 -I - <<'EOF'
import numpy as np, pandas as pd
from scipy import stats
S='/tmp/claude-0/-home-claude/c440600a-b326-55e1-b576-52a0682283df/scratchpad'
R=pd.read_csv(S+'/qc/kirby_dwufunc_qc_table.csv',dtype={'date':str})
TS={d:np.load(S+f'/qc/ts/A424_gm10000_{d}.npy') for d in R.date}
keep=np.ones(424,bool); keep[404]=False
lev=np.stack([TS[d].mean(0) for d in R.date])[:,keep]; lev=lev/np.median(lev,1,keepdims=True)
amp=np.log(np.stack([TS[d].std(0) for d in R.date]))[:,keep]
co=pd.read_csv(S+'/blm/BrainLM/toolkit/atlases/A424_Coordinates.dat',sep=r'\s+',header=None,names=['i','x','y','z'])[keep]
D=pd.to_datetime(R.date); doy=D.dt.dayofyear.values; t=((D-D.min()).dt.days/365.25).values
c=np.cos(2*np.pi*doy/365.25); s=np.sin(2*np.pi*doy/365.25)
def seasF(y):
    X=np.column_stack([np.ones(len(y)),t,c,s]); X0=X[:,:2]
    rss=((y-X@np.linalg.lstsq(X,y,rcond=None)[0])**2).sum(); rss0=((y-X0@np.linalg.lstsq(X0,y,rcond=None)[0])**2).sum()
    F=((rss0-rss)/2)/(rss/(len(y)-4)); return F,1-stats.f.cdf(F,2,len(y)-4)
print('parcel relative level: median across-session CV %.3f'%np.median(lev.std(0)/lev.mean(0)))
for name,Mx in [('relative level',lev),('log amplitude',amp)]:
    Z=Mx-Mx.mean(0); U,Sv,Vt=np.linalg.svd(Z,full_matrices=False); ve=Sv**2/np.sum(Sv**2)
    print(f'--- {name}: PC var expl', np.round(ve[:4],3))
    for k in range(3):
        sc=U[:,k]*Sv[k]; F,p=seasF(sc)
        print(f'  PC{k+1}: annual F={F:5.2f} p={p:.3f} | trend r={stats.pearsonr(sc,t)[0]:+.2f} | loading~y r={stats.pearsonr(Vt[k],co.y)[0]:+.2f} z r={stats.pearsonr(Vt[k],co.z)[0]:+.2f}')
    ps=np.array([seasF(Mx[:,j])[1] for j in range(Mx.shape[1])]); print(f'  parcels annual p<0.05: {np.mean(ps<0.05):.2f} (chance .05); p<0.001: {np.mean(ps<0.001):.3f}')
EOF
'''

# %% [Bash] Inspect ART regressor columns
r'''
python3 -I -c "
import scipy.io as sio, numpy as np
R=sio.loadmat('/mnt/user-data/uploads/Ranga/Other_projects/Poldrack_fMRI_studies/Kirby_data/func/art_regression_outliers_and_movement_ufunc_20101216.mat')['R']
np.set_printoptions(precision=4,suppress=True); print(R[:4]); print(R.std(0)); print(np.unique(R[:,0])[:5])
"
'''

# %% [Bash] Build ART file path batches
r'''
S=/tmp/claude-0/-home-claude/c440600a-b326-55e1-b576-52a0682283df/scratchpad; python3 -I -c "
import json
d=[l.strip() for l in open('$S/dwufunc_list.txt') if l.strip() and l.strip()!='20101216']
p=['Z:\\\\Ranga\\\\Other_projects\\\\Poldrack_fMRI_studies\\\\Kirby_data\\\\func\\\\art_regression_outliers_and_movement_ufunc_%s.mat'%x for x in d]
for i in range(0,len(p),50): print(json.dumps(p[i:i+50]))
" > $S/artbatches.txt; wc -l $S/artbatches.txt; head -c 300 $S/artbatches.txt
'''

# %% [Bash] Compute per-session FD from ART motion files
r'''
sleep 3; S=/tmp/claude-0/-home-claude/c440600a-b326-55e1-b576-52a0682283df/scratchpad; python3 -I - <<'EOF'
import numpy as np, pandas as pd, scipy.io as sio
from scipy import stats
S='/tmp/claude-0/-home-claude/c440600a-b326-55e1-b576-52a0682283df/scratchpad'
F='/mnt/user-data/uploads/Ranga/Other_projects/Poldrack_fMRI_studies/Kirby_data/func/art_regression_outliers_and_movement_ufunc_%s.mat'
R=pd.read_csv(S+'/qc/kirby_dwufunc_qc_table.csv',dtype={'date':str})
nc=[];fd=[];c7=[]
for d in R.date:
    X=sio.loadmat(F%d)['R']; nc.append(X.shape[1])
    mp=X[:,-7:-1] if X.shape[1]>7 else X[:,:6]
    df=np.abs(np.diff(mp,axis=0)); fd.append((df[:,:3].sum(1)+50*df[:,3:].sum(1)).mean()); c7.append(X[:,-1].mean())
print('ncols',pd.Series(nc).value_counts().to_dict())
for i,d in enumerate(R.date):
    if nc[i]!=7: print(d,nc[i])
R['FD_art']=fd; R['col7_mean']=c7
print('corr FD vs col7 mean', stats.pearsonr(fd,c7))
print('FD flagged sessions', R.loc[R.date.isin(['20120823','20130510']),['date','FD_art']].to_string(index=False))
print('top FD', R.nlargest(4,'FD_art')[['date','FD_art']].to_string(index=False))
R.to_csv(S+'/qc/kirby_dwufunc_qc_table.csv',index=False)
EOF
'''

# %% [Bash] Check whether amplitude seasonality is explained by motion
r'''
S=/tmp/claude-0/-home-claude/c440600a-b326-55e1-b576-52a0682283df/scratchpad; python3 -I - <<'EOF'
import numpy as np, pandas as pd
from scipy import stats
S='/tmp/claude-0/-home-claude/c440600a-b326-55e1-b576-52a0682283df/scratchpad'
R=pd.read_csv(S+'/qc/kirby_dwufunc_qc_table.csv',dtype={'date':str})
TS={d:np.load(S+f'/qc/ts/A424_gm10000_{d}.npy') for d in R.date}
keep=np.ones(424,bool); keep[404]=False
amp=np.log(np.stack([TS[d].std(0) for d in R.date]))[:,keep]
gamp=amp.mean(1)  # global log amplitude
D=pd.to_datetime(R.date); doy=D.dt.dayofyear.values; t=((D-D.min()).dt.days/365.25).values
c=np.cos(2*np.pi*doy/365.25); s=np.sin(2*np.pi*doy/365.25); fd=R.FD_art.values
def seasF(y,cov=[]):
    X0=np.column_stack([np.ones(len(y)),t]+cov); X=np.column_stack([X0,c,s])
    rss=((y-X@np.linalg.lstsq(X,y,rcond=None)[0])**2).sum(); rss0=((y-X0@np.linalg.lstsq(X0,y,rcond=None)[0])**2).sum()
    df2=len(y)-X.shape[1]; Fv=((rss0-rss)/2)/(rss/df2); return round(Fv,2), round(1-stats.f.cdf(Fv,2,df2),4)
print('FD annual (trend-adjusted):',seasF(fd),' r(FD,t)=%.2f'%stats.pearsonr(fd,t)[0])
print('global amplitude annual:',seasF(gamp),' | with FD covariate:',seasF(gamp,[fd]),' r(gamp,FD)=%.2f'%stats.pearsonr(gamp,fd)[0])
print('IQR annual with FD covariate:',seasF(R.A424_median_IQR_gm10000.values,[fd]), ' r(IQR,FD)=%.2f'%stats.pearsonr(R.A424_median_IQR_gm10000,fd)[0])
print('tSNR annual with FD covariate:',seasF(R.tsnr_median.values,[fd]), ' r(tSNR,FD)=%.2f'%stats.pearsonr(R.tsnr_median,fd)[0])
# amplitude after removing global component: regional pattern seasonality
reg=amp-amp.mean(1,keepdims=True); Z=reg-reg.mean(0); U,Sv,Vt=np.linalg.svd(Z,full_matrices=False)
for k in range(2): print(f'regional amplitude PC{k+1} ({(Sv[k]**2/np.sum(Sv**2)):.2f} var): annual',seasF(U[:,k]*Sv[k]),' with FD',seasF(U[:,k]*Sv[k],[fd]))
# phase of global amplitude cycle
X=np.column_stack([np.ones(len(t)),t,fd,c,s]); b=np.linalg.lstsq(X,gamp,rcond=None)[0]; ph=np.degrees(np.arctan2(b[4],b[3]))%360; print('global amplitude peak day-of-year ~ %.0f, amplitude %.3f log units (%.1f%%)'%(ph/360*365.25, np.hypot(b[3],b[4]), 100*np.hypot(b[3],b[4])))
EOF
'''

# %% [Bash] Check if regional amplitude seasonality tracks intensity pattern
r'''
S=/tmp/claude-0/-home-claude/c440600a-b326-55e1-b576-52a0682283df/scratchpad; python3 -I - <<'EOF'
import numpy as np, pandas as pd
from scipy import stats
S='/tmp/claude-0/-home-claude/c440600a-b326-55e1-b576-52a0682283df/scratchpad'
R=pd.read_csv(S+'/qc/kirby_dwufunc_qc_table.csv',dtype={'date':str})
TS={d:np.load(S+f'/qc/ts/A424_gm10000_{d}.npy') for d in R.date}
keep=np.ones(424,bool); keep[404]=False
amp=np.log(np.stack([TS[d].std(0) for d in R.date]))[:,keep]; reg=amp-amp.mean(1,keepdims=True)
lev=np.stack([TS[d].mean(0) for d in R.date])[:,keep]; lev=np.log(np.clip(lev/np.median(lev,1,keepdims=True),0.05,None))
co=pd.read_csv(S+'/blm/BrainLM/toolkit/atlases/A424_Coordinates.dat',sep=r'\s+',header=None,names=['i','x','y','z'])[keep]
D=pd.to_datetime(R.date); doy=D.dt.dayofyear.values; t=((D-D.min()).dt.days/365.25).values
c=np.cos(2*np.pi*doy/365.25); s=np.sin(2*np.pi*doy/365.25); fd=R.FD_art.values
def seasF(y,cov=[]):
    X0=np.column_stack([np.ones(len(y)),t]+cov); X=np.column_stack([X0,c,s])
    rss=((y-X@np.linalg.lstsq(X,y,rcond=None)[0])**2).sum(); rss0=((y-X0@np.linalg.lstsq(X0,y,rcond=None)[0])**2).sum()
    df2=len(y)-X.shape[1]; Fv=((rss0-rss)/2)/(rss/df2); return round(Fv,2), round(1-stats.f.cdf(Fv,2,df2),4)
Za=reg-reg.mean(0); Ua,Sa,Va=np.linalg.svd(Za,full_matrices=False); pa=Ua[:,0]*Sa[0]
Zl=lev-lev.mean(0); Ul,Sl,Vl=np.linalg.svd(Zl,full_matrices=False)
for k in range(3): print('level PC%d score vs regional-amp PC1 score r=%.2f ; loading r=%.2f'%(k+1,stats.pearsonr(Ul[:,k],pa)[0],stats.pearsonr(Vl[k],Va[0])[0]))
# per-parcel: does amplitude track level across sessions (within parcel)?
rr=np.array([stats.pearsonr(lev[:,j]-lev[:,j].mean(),reg[:,j])[0] for j in range(lev.shape[1])]); print('median within-parcel r(level, regional amplitude) = %.2f'%np.median(rr))
# regress out level per parcel then test regional amplitude PC1 seasonality
res=np.column_stack([reg[:,j]-np.polyval(np.polyfit(lev[:,j],reg[:,j],1),lev[:,j]) for j in range(reg.shape[1])])
Zr=res-res.mean(0); Ur,Sr,Vr=np.linalg.svd(Zr,full_matrices=False)
print('after removing per-parcel level: PC1 annual',seasF(Ur[:,0]*Sr[0]),'with FD',seasF(Ur[:,0]*Sr[0],[fd]))
print('regional amp PC1 loading vs y r=%.2f z r=%.2f |x| r=%.2f'%(stats.pearsonr(Va[0],co.y)[0],stats.pearsonr(Va[0],co.z)[0],stats.pearsonr(Va[0],np.abs(co.x))[0]))
X=np.column_stack([np.ones(len(t)),t,fd,c,s]); b=np.linalg.lstsq(X,pa,rcond=None)[0]; print('regional amp PC1 peak doy ~%.0f'%((np.degrees(np.arctan2(b[4],b[3]))%360)/360*365.25))
EOF
'''

# %% [Bash] Write README, QC table and A424 series to outputs
r'''
S=/tmp/claude-0/-home-claude/c440600a-b326-55e1-b576-52a0682283df/scratchpad; O=/mnt/user-data/outputs/Kirby_MNI_denoised_4D; python3 -I - <<'EOF'
import numpy as np, pandas as pd
S='/tmp/claude-0/-home-claude/c440600a-b326-55e1-b576-52a0682283df/scratchpad'; O='/mnt/user-data/outputs/Kirby_MNI_denoised_4D'
R=pd.read_csv(S+'/qc/kirby_dwufunc_qc_table.csv',dtype={'date':str})
R['date']=pd.to_datetime(R.date).dt.strftime('%Y-%m-%d')
Q=R[['date','doy','FD_art','grand_mean','tsnr_median','meanimg_r','shift_mm','A424_median_IQR_gm10000','pow_lt_001','pow_gt_01']].rename(columns={
 'doy':'day_of_year','FD_art':'mean_FD_mm_ART','grand_mean':'grand_mean_in_mask','tsnr_median':'median_voxel_tSNR',
 'meanimg_r':'mean_image_r_vs_group_mean','shift_mm':'residual_translation_mm','A424_median_IQR_gm10000':'A424_median_parcel_IQR_gm10000',
 'pow_lt_001':'median_power_fraction_below_0.01Hz','pow_gt_01':'median_power_fraction_above_0.1Hz'}).round(5)
Q.to_csv(O+'/kirby_dwufunc_qc_table.csv',index=False)
ts=np.stack([np.load(S+f'/qc/ts/A424_gm10000_{d}.npy') for d in pd.to_datetime(R.date).dt.strftime('%Y%m%d')]).astype(np.float32)
np.savez_compressed(O+'/Kirby_A424_timeseries_gm10000.npz', dates=np.array(R.date), timeseries=ts, labels=np.arange(1,425))
print(ts.shape, Q.shape)
EOF
cat > $O/README.txt <<'EOF'
Kirby weekly resting-state fMRI: preprocessed 4D data (MNI space)
=================================================================

Files
-----
dwufunc_YYYYMMDD.nii.gz          One file per session, 156 sessions (2009-12-07 to 2013-06-20).
kirby_dwufunc_qc_table.csv       Per-session quality-control values (columns described below).
Kirby_A424_timeseries_gm10000.npz  A424 parcel time series extracted from the files above.

Format
------
- NIfTI, float32, 91 x 109 x 91 voxels x 200 volumes, 2 mm MNI152 grid.
  The grid and affine are identical to BrainLM's A424+2mm.nii.gz; the atlas applies without resampling.
- TR = 2 s. The header TR field is 0; set TR = 2 s in code.
- 3,800 voxels outside the brain are NaN in every file; treat them as outside the mask.
- The same analysis mask (242,526 non-zero voxels) is used in every session.

Preprocessing (CONN 19.c, SPM12, MATLAB R2018b)
-----------------------------------------------
1. Realignment and unwarping (all sessions registered to one reference).
2. Centring to (0,0,0).
3. ART outlier detection (motion threshold 0.9 mm, global-signal threshold z = 5).
4. Direct functional segmentation and normalisation to MNI, written at 2 mm.
   No slice-timing correction. No spatial smoothing.
5. Denoising by linear regression:
   - white matter aCompCor, 10 components plus first derivatives
   - CSF aCompCor, 10 components plus first derivatives
   - 12 realignment parameters (6 plus first derivatives)
   - one scrubbing regressor per outlier volume
   - rest-condition effect plus first derivative
   - linear detrending
   Regression is followed by a 0.01 Hz high-pass filter. No low-pass filter. No despiking.
   Voxel mean intensities are retained.

Relation to the CC200 data used for Aims 1-2
--------------------------------------------
These files are the input to the CC200 time series and connectivity matrices already provided.
The CC200 series were further processed: voxel-wise HRF blind deconvolution, FIR band-pass
0.01-0.1 Hz (filter order 15, zero-phase), z-scoring of each voxel, and the first eigenvariate of each ROI.
The 4D files here are not deconvolved and not low-pass filtered.

Sessions flagged by the exclusion rule (mean FD > 0.5 mm)
---------------------------------------------------------
2012-08-23 and 2013-05-10. Both files are included; exclude them at the analysis stage.

Quality control (all 156 sessions)
----------------------------------
- Grid, dimensions and affine match the A424 atlas in every file.
- No residual drift: median power below 0.01 Hz <= 0.02% of total in every session.
- Inter-session alignment: residual translation of each session's mean image against the
  group mean <= 0.03 mm.
- A424 coverage: all 424 parcels have signal in every session. Parcel 405 is a single voxel
  in A424+2mm. Parcel 93 has mean signal below half the median parcel in every session
  (susceptibility dropout).
- Atlas check: median homotopic correlation 0.31 against 0.004 for all parcel pairs.
- Mean FD (ART realignment parameters, Power definition, 50 mm radius) correlates with
  global BOLD amplitude across sessions (r = 0.76). Enter motion as a covariate in every model.

QC table columns
----------------
date, day_of_year
mean_FD_mm_ART                      mean framewise displacement from the realignment parameters
grand_mean_in_mask                  mean intensity within the analysis mask
median_voxel_tSNR                   median of voxel mean / voxel SD
mean_image_r_vs_group_mean          spatial correlation of the session mean image with the group mean
residual_translation_mm             translation of the session mean image against the group mean
A424_median_parcel_IQR_gm10000      median parcel IQR after scaling to grand mean 10,000 and demeaning
median_power_fraction_below_0.01Hz  voxel spectra, fraction of power below 0.01 Hz
median_power_fraction_above_0.1Hz   voxel spectra, fraction of power above 0.1 Hz

A424 time series file
---------------------
dates (156), timeseries (156 sessions x 200 volumes x 424 parcels), labels (1-424).
Each 4D file was scaled to a grand mean of 10,000 within the analysis mask; each parcel value
is the mean of its in-mask voxels. Columns are in label order (1-424), not Y-sorted.
Not demeaned and not robust-scaled.
EOF
ls -la $O | head -5; ls $O | wc -l; du -sh $O
'''

# %% [Bash] Split A424 series into files under the size limit
r'''
O=/mnt/user-data/outputs/Kirby_MNI_denoised_4D; rm -rf /mnt/user-data/outputs/_t; python3 -I - <<'EOF'
import numpy as np, os
O='/mnt/user-data/outputs/Kirby_MNI_denoised_4D'
z=np.load(O+'/Kirby_A424_timeseries_gm10000.npz'); d,ts=z['dates'],z['timeseries']
yrs=np.array([x[:4] for x in d])
groups=[('2009-2010',np.isin(yrs,['2009','2010'])),('2011',yrs=='2011'),('2012',yrs=='2012'),('2013',yrs=='2013')]
for name,m in groups:
    p=O+f'/Kirby_A424_timeseries_gm10000_{name}.npz'; np.savez_compressed(p,dates=d[m],timeseries=ts[m],labels=z['labels']); print(name,m.sum(),os.path.getsize(p)/1e6)
os.remove(O+'/Kirby_A424_timeseries_gm10000.npz')
EOF
sed -i 's|Kirby_A424_timeseries_gm10000.npz  A424 parcel time series extracted from the files above.|Kirby_A424_timeseries_gm10000_*.npz  A424 parcel time series extracted from the files above (4 files by year).|; s|^A424 time series file$|A424 time series files|; s|^dates (156), timeseries (156 sessions x 200 volumes x 424 parcels), labels (1-424).|Each file: dates, timeseries (sessions x 200 volumes x 424 parcels), labels (1-424).|' $O/README.txt; grep -n "npz\|Each file\|time series files" $O/README.txt
'''

# %% [Bash] Rebuild A424 series files with plain string dates
r'''
S=/tmp/claude-0/-home-claude/c440600a-b326-55e1-b576-52a0682283df/scratchpad; python3 -I - <<'EOF'
import numpy as np, os, pandas as pd
S='/tmp/claude-0/-home-claude/c440600a-b326-55e1-b576-52a0682283df/scratchpad'; O='/mnt/user-data/outputs/Kirby_MNI_denoised_4D'
R=pd.read_csv(S+'/qc/kirby_dwufunc_qc_table.csv',dtype={'date':str})
d=np.array([f'{x[:4]}-{x[4:6]}-{x[6:]}' for x in R.date],dtype='U10')
ts=np.stack([np.load(S+f'/qc/ts/A424_gm10000_{x}.npy') for x in R.date]).astype(np.float32)
yrs=np.array([x[:4] for x in d])
for name,m in [('2009-2010',np.isin(yrs,['2009','2010'])),('2011',yrs=='2011'),('2012',yrs=='2012'),('2013',yrs=='2013')]:
    p=O+f'/Kirby_A424_timeseries_gm10000_{name}.npz'; np.savez_compressed(p,dates=d[m],timeseries=ts[m],labels=np.arange(1,425))
    z=np.load(p); assert z['timeseries'].shape[0]==m.sum(); print(name,m.sum(),round(os.path.getsize(p)/1e6,1),'MB')
if os.path.exists(O+'/Kirby_A424_timeseries_gm10000.npz'): os.remove(O+'/Kirby_A424_timeseries_gm10000.npz')
EOF
ls /mnt/user-data/outputs/Kirby_MNI_denoised_4D | grep -v dwufunc
'''

# %% [Bash] List functional file types including deconvolved
r'''
F=/root/.claude/projects/-home-claude/c440600a-b326-55e1-b576-52a0682283df/tool-results/mcp-remote-devices-device_list_dir-1793977224822.txt; python3 -I - "$F" <<'EOF'
import json,sys,re,collections
e=json.load(open(sys.argv[1]))['entries']
pat=collections.defaultdict(lambda:[0,0,None])
for x in e:
    if x['type']=='file' and re.match(r'func[\\/]',x['name']):
        n=re.split(r'[\\/]',x['name'])[-1]; k=re.sub(r'\d{8}','DATE',n); pat[k][0]+=1; pat[k][1]+=x.get('size',0); pat[k][2]=n
for k,v in sorted(pat.items()): print(f"{k:55s} n={v[0]:4d} avg={v[1]/max(v[0],1)/1e6:8.1f} MB")
EOF
'''

# %% [Bash] Inspect deconvolved unfiltered data and HRF maps
r'''
sleep 6; D=/mnt/user-data/uploads/Ranga/Other_projects/Poldrack_fMRI_studies/Kirby_data; cat $D/scripts/do_deconvolution.m | head -80; python3 -I - <<'EOF'
import nibabel as nib, numpy as np
D='/mnt/user-data/uploads/Ranga/Other_projects/Poldrack_fMRI_studies/Kirby_data/func/'
S='/tmp/claude-0/-home-claude/c440600a-b326-55e1-b576-52a0682283df/scratchpad'
sig=np.load(S+'/qc/means/sig_20091207.npy')
x=np.asarray(nib.load(D+'dwufunc_20101216_deconv_unfilt.nii.gz').dataobj,dtype=np.float32); print('unfilt',x.shape)
v=np.nan_to_num(x[sig]); print('voxel mean median',np.median(v.mean(1)),'voxel sd median',np.median(v.std(1)),'n zero-sd',(v.std(1)==0).sum())
f=np.fft.rfftfreq(x.shape[3],2.0); V=v[::25]-v[::25].mean(1,keepdims=True); P=np.abs(np.fft.rfft(V,axis=1))**2; t=P.sum(1)+1e-12
print('pow<0.01',np.median(P[:,(f>0)&(f<0.01)].sum(1)/t),'>0.1',np.median(P[:,f>0.1].sum(1)/t))
# lag-1 autocorrelation vs original
o=np.asarray(nib.load('/mnt/user-data/outputs/Kirby_MNI_denoised_4D/dwufunc_20101216.nii.gz').dataobj,dtype=np.float32)[sig][::25]; o=o-o.mean(1,keepdims=True)
ac=lambda a: np.median((a[:,1:]*a[:,:-1]).sum(1)/((a**2).sum(1)+1e-12))
print('lag-1 autocorr: BOLD %.2f deconv %.2f'%(ac(o),ac(V)))
for n in ['HRF_dwufunc_20101216.nii.gz','FWHM_dwufunc_20101216.nii.gz']:
    h=nib.load(D+n); print(n,h.shape,h.header.get_zooms())
EOF
'''

# %% [Bash] Check deconvolved coverage and HRF maps
r'''
python3 -I - <<'EOF'
import nibabel as nib, numpy as np
D='/mnt/user-data/uploads/Ranga/Other_projects/Poldrack_fMRI_studies/Kirby_data/func/'
S='/tmp/claude-0/-home-claude/c440600a-b326-55e1-b576-52a0682283df/scratchpad'
atl=np.asarray(nib.load(S+'/blm/BrainLM/toolkit/atlases/A424+2mm.nii.gz').dataobj).astype(int)
x=np.nan_to_num(np.asarray(nib.load(D+'dwufunc_20101216_deconv_unfilt.nii.gz').dataobj,dtype=np.float32))
sd=x.std(3); z=(sd==0)&(atl>0); print('A424 voxels with zero deconv signal',z.sum(),'of',(atl>0).sum())
cov=np.array([1-z[atl==l].mean() for l in range(1,425)]); print('parcels <80% coverage',(cov<0.8).sum(),'min',cov.min().round(3), 'labels', list(np.flatnonzero(cov<0.8)+1)[:20])
h=np.asarray(nib.load(D+'FWHM_dwufunc_20101216.nii.gz').dataobj); m=atl>0; print('FWHM in A424: median %.2f, p5 %.2f p95 %.2f, zeros %d'%(np.median(h[m]),np.percentile(h[m],5),np.percentile(h[m],95),(h[m]==0).sum()))
EOF
'''

# %% [Bash] Write deconvolved-file QC script and run on pilot
r'''
S=/tmp/claude-0/-home-claude/c440600a-b326-55e1-b576-52a0682283df/scratchpad; mkdir -p $S/qcd/ts; rm -f /mnt/user-data/uploads/Ranga/Other_projects/Poldrack_fMRI_studies/Kirby_data/func/HRF_* /mnt/user-data/uploads/Ranga/Other_projects/Poldrack_fMRI_studies/Kirby_data/func/FWHM_*; cat > $S/qc_deconv.py <<'EOF'
import os, glob, json, time, numpy as np, nibabel as nib
S='/tmp/claude-0/-home-claude/c440600a-b326-55e1-b576-52a0682283df/scratchpad'
SRC='/mnt/user-data/uploads/Ranga/Other_projects/Poldrack_fMRI_studies/Kirby_data/func'
A=nib.load(S+'/blm/BrainLM/toolkit/atlases/A424+2mm.nii.gz'); atl=np.asarray(A.dataobj).astype(int).ravel()
lab_idx=[np.flatnonzero(atl==l) for l in range(1,425)]
sig0=np.load(S+'/qc/means/sig_20091207.npy').ravel()
f=np.fft.rfftfreq(200,2.0)
rows=S+'/qcd/rows.jsonl'
done=set(json.loads(l)['date'] for l in open(rows)) if os.path.exists(rows) else set()
for p in sorted(glob.glob(SRC+'/dwufunc_*_deconv_unfilt.nii.gz')):
    date=os.path.basename(p)[8:16]
    if date in done: os.remove(p); continue
    s0=os.path.getsize(p); time.sleep(0.5)
    if os.path.getsize(p)!=s0: print('arriving',date); continue
    try: im=nib.load(p); x=np.asarray(im.dataobj,dtype=np.float32)
    except Exception as ex: print('readfail',date,ex); continue
    r={'date':date,'shape':list(x.shape),'affine_ok':bool(np.allclose(im.affine,A.affine,atol=1e-3)),'n_nan':int(np.isnan(x).sum())}
    X=np.nan_to_num(x).reshape(-1,x.shape[3]); sd=X.std(1); mu=X.mean(1); sig=sd>0
    r['n_signal_vox']=int(sig.sum()); r['n_sig_outside_bold_mask']=int((sig&~sig0).sum()); r['n_bold_mask_vox_without_signal']=int((sig0&~sig).sum())
    r['abs_mean_over_sd_median']=float(np.median(np.abs(mu[sig])/sd[sig]))
    V=X[np.flatnonzero(sig)[::25]]; V=V-V.mean(1,keepdims=True); P=np.abs(np.fft.rfft(V,axis=1))**2; tot=P.sum(1)+1e-12
    r['pow_lt_001']=float(np.median(P[:,(f>0)&(f<0.01)].sum(1)/tot)); r['pow_gt_01']=float(np.median(P[:,f>0.1].sum(1)/tot))
    r['lag1_ac']=float(np.median((V[:,1:]*V[:,:-1]).sum(1)/((V**2).sum(1)+1e-12)))
    ts=np.zeros((200,424),np.float32); cov=np.zeros(424)
    for i,idx in enumerate(lab_idx):
        ok=idx[sig[idx]]; cov[i]=len(ok)/len(idx)
        if len(ok): ts[:,i]=X[ok].mean(0)
    d=ts-ts.mean(0); iqr=np.percentile(d,75,0)-np.percentile(d,25,0)
    r['cov_min']=float(cov.min()); r['n_cov_lt80']=int((cov<0.8).sum()); r['n_cov0']=int((cov==0).sum()); r['median_parcel_IQR_raw']=float(np.median(iqr[cov>0]))
    r['scale_to_ref']=46.21158/r['median_parcel_IQR_raw']
    np.save(S+f'/qcd/ts/A424_deconv_{date}.npy',ts); np.save(S+f'/qcd/cov_{date}.npy',cov); np.save(S+f'/qcd/sig_{date}.npy',sig.reshape(x.shape[:3]))
    open(rows,'a').write(json.dumps(r)+'\n'); os.remove(p)
    print(date,r['shape'],r['affine_ok'],r['n_nan'],r['n_signal_vox'],r['n_bold_mask_vox_without_signal'],round(r['pow_gt_01'],3),round(r['lag1_ac'],2),r['n_cov_lt80'],round(r['cov_min'],3),round(r['median_parcel_IQR_raw'],3))
EOF
cd $S && python3 -I qc_deconv.py; python3 -I -c "
d=[l.strip() for l in open('$S/dwufunc_list.txt') if l.strip()]; print(len(d))"
'''

# %% [Bash] Compare BOLD file affine and header codes
r'''
cd /tmp && python3 -I -c "
import nibabel as nib, numpy as np
a=nib.load('/mnt/user-data/outputs/Kirby_MNI_denoised_4D/dwufunc_20101216.nii.gz'); print(np.round(a.affine,3)); print(a.header['sform_code'],a.header['qform_code'])
"; ls /mnt/user-data/uploads/Ranga/Other_projects/Poldrack_fMRI_studies/Kirby_data/func/
'''

# %% [Bash] Add header and orientation checks to QC script
r'''
S=/tmp/claude-0/-home-claude/c440600a-b326-55e1-b576-52a0682283df/scratchpad; python3 - <<'EOF'
p='/tmp/claude-0/-home-claude/c440600a-b326-55e1-b576-52a0682283df/scratchpad/qc_deconv.py'
s=open(p).read()
s=s.replace("'n_nan':int(np.isnan(x).sum())}","'n_nan':int(np.isnan(x).sum()),'affine':np.round(im.affine,3).tolist(),'sform':int(im.header['sform_code']),'qform':int(im.header['qform_code'])}")
s=s.replace("    np.save(S+f'/qcd/ts/A424_deconv_{date}.npy',ts)","""    B='/mnt/user-data/outputs/Kirby_MNI_denoised_4D/dwufunc_%s.nii.gz'%date
    if os.path.exists(B):
        b=np.nan_to_num(np.asarray(nib.load(B).dataobj,dtype=np.float32)); bm=b[::-1]
        idx=np.flatnonzero(sig&(np.abs(np.arange(91)[:,None,None]-45)>8).repeat(109,1).repeat(91,2).ravel())[::60]
        Xd=X[idx]; Bo=b.reshape(-1,200)[idx]; Bm=bm.reshape(-1,200)[idx]
        def mc(Y):
            out=[]
            for L in range(0,4):
                a=Xd[:,:200-L]; c=Y[:,L:]; a=a-a.mean(1,keepdims=True); c=c-c.mean(1,keepdims=True)
                out.append(np.median((a*c).sum(1)/np.sqrt((a*a).sum(1)*(c*c).sum(1)+1e-12)))
            return max(out)
        r['r_deconv_bold_same']=float(mc(Bo)); r['r_deconv_bold_mirror']=float(mc(Bm))
    np.save(S+f'/qcd/ts/A424_deconv_{date}.npy',ts)""")
s=s.replace("round(r['median_parcel_IQR_raw'],3))","round(r['median_parcel_IQR_raw'],3), r['sform'],r['qform'], round(r.get('r_deconv_bold_same',-9),3), round(r.get('r_deconv_bold_mirror',-9),3))")
open(p,'w').write(s)
EOF
rm -f $S/qcd/rows.jsonl; grep -n "mirror\|sform" $S/qc_deconv.py | head
'''

# %% [Bash] Run deconvolved QC on two sessions with orientation test
r'''
sleep 8; S=/tmp/claude-0/-home-claude/c440600a-b326-55e1-b576-52a0682283df/scratchpad; cd $S && python3 -I qc_deconv.py; python3 -I -c "
import json; r=[json.loads(l) for l in open('$S/qcd/rows.jsonl')]; print(r[0]['affine'])"
'''

# %% [Bash] Check atlas and mask orientations
r'''
cd /tmp && ls /mnt/user-data/uploads/Ranga/Other_projects/Poldrack_fMRI_studies/Kirby_data/scripts/timeseries_extract/cc200_atlas/ /mnt/user-data/uploads/Ranga/Other_projects/Poldrack_fMRI_studies/Kirby_data/_FINAL/; python3 -I -c "
import nibabel as nib, numpy as np
for p in ['/mnt/user-data/uploads/Ranga/Other_projects/Poldrack_fMRI_studies/Kirby_data/scripts/timeseries_extract/cc200_atlas/cc200_all_ROIs_combined_2mm.nii','/mnt/user-data/uploads/Ranga/Other_projects/Poldrack_fMRI_studies/Kirby_data/_FINAL/BrainMask_05_91x109x91.nii','/tmp/claude-0/-home-claude/c440600a-b326-55e1-b576-52a0682283df/scratchpad/blm/BrainLM/toolkit/atlases/A424+2mm.nii.gz']:
    try:
        i=nib.load(p); print(p.split('/')[-1], np.round(i.affine,2).tolist(), i.header['sform_code'], i.header['qform_code'])
    except Exception as e: print(p, e)
"
'''

# %% [Bash] Fix orientation handling in deconvolved QC
r'''
S=/tmp/claude-0/-home-claude/c440600a-b326-55e1-b576-52a0682283df/scratchpad; python3 - <<'EOF'
p='/tmp/claude-0/-home-claude/c440600a-b326-55e1-b576-52a0682283df/scratchpad/qc_deconv.py'
s=open(p).read()
s=s.replace("    X=np.nan_to_num(x).reshape(-1,x.shape[3])","    r['flipped_to_LAS']=bool(im.affine[0,0]>0)\n    if im.affine[0,0]>0: x=x[::-1]   # stored RAS (+x); convert to the LAS layout of the BOLD files and A424 atlas\n    X=np.nan_to_num(x).reshape(-1,x.shape[3])")
s=s.replace("""        def mc(Y):
            out=[]""","""        def mc(Y):
            out=[]
            """.rstrip()+"\n")
s=s.replace("            return max(out)","            return out")
s=s.replace("r['r_deconv_bold_same']=float(mc(Bo)); r['r_deconv_bold_mirror']=float(mc(Bm))","r['r_deconv_bold_same_lag0to3']=[float(v) for v in mc(Bo)]; r['r_deconv_bold_mirror_lag0to3']=[float(v) for v in mc(Bm)]")
s=s.replace("round(r.get('r_deconv_bold_same',-9),3), round(r.get('r_deconv_bold_mirror',-9),3))","np.round(r.get('r_deconv_bold_same_lag0to3',[]),3), np.round(r.get('r_deconv_bold_mirror_lag0to3',[]),3))")
open(p,'w').write(s)
EOF
sed -n 18,50p $S/qc_deconv.py; rm -f $S/qcd/rows.jsonl $S/qcd/ts/*
'''

# %% [Bash] Rerun deconvolved QC with orientation fix
r'''
sleep 8; S=/tmp/claude-0/-home-claude/c440600a-b326-55e1-b576-52a0682283df/scratchpad; cd $S && python3 -I qc_deconv.py
'''

# %% [Bash] List remaining deconvolved date pairs
r'''
S=/tmp/claude-0/-home-claude/c440600a-b326-55e1-b576-52a0682283df/scratchpad; python3 -I -c "
import json
d=[l.strip() for l in open('$S/dwufunc_list.txt') if l.strip() and l.strip() not in ('20091207','20101216')]
pairs=[d[i:i+2] for i in range(0,len(d),2)]
for p in pairs: print(' '.join(p))
" | tr '\n' ';'
'''

# %% [Bash] Run deconvolved QC batch 1
r'''
sleep 8; S=/tmp/claude-0/-home-claude/c440600a-b326-55e1-b576-52a0682283df/scratchpad; cd $S && python3 -I qc_deconv.py 2>&1 | cut -c1-200
'''

# %% [Bash] Run deconvolved QC batch 2
r'''
sleep 8; S=/tmp/claude-0/-home-claude/c440600a-b326-55e1-b576-52a0682283df/scratchpad; cd $S && python3 -I qc_deconv.py 2>&1 | cut -c1-120 | awk '{print $1,$3,$5,$6,$9,$10,$11}'; wc -l $S/qcd/rows.jsonl
'''

# %% [Bash] Run deconvolved QC batch 3
r'''
sleep 8; S=/tmp/claude-0/-home-claude/c440600a-b326-55e1-b576-52a0682283df/scratchpad; cd $S && python3 -I qc_deconv.py 2>&1 | awk '{print $1,$3,$7,$8,$9,$10,$11,$12,$13}' | cut -c1-110; wc -l $S/qcd/rows.jsonl
'''

# %% [Bash] Run deconvolved QC batch 4
r'''
sleep 8; S=/tmp/claude-0/-home-claude/c440600a-b326-55e1-b576-52a0682283df/scratchpad; cd $S && python3 -I qc_deconv.py 2>&1 | awk '{print $1,$3,$7,$8,$9,$10,$11,$12,$13}' | cut -c1-110; wc -l $S/qcd/rows.jsonl
'''

# %% [Bash] Run deconvolved QC final batch
r'''
sleep 8; S=/tmp/claude-0/-home-claude/c440600a-b326-55e1-b576-52a0682283df/scratchpad; cd $S && python3 -I qc_deconv.py 2>&1 | awk '{print $1,$3,$7,$8,$9,$10,$11,$12,$13}' | cut -c1-110; wc -l $S/qcd/rows.jsonl; ls /mnt/user-data/uploads/Ranga/Other_projects/Poldrack_fMRI_studies/Kirby_data/func/ | grep -c nii
'''

# %% [Bash] Aggregate deconvolved QC across 156 sessions
r'''
S=/tmp/claude-0/-home-claude/c440600a-b326-55e1-b576-52a0682283df/scratchpad; cd $S && python3 -I - <<'EOF'
import json, numpy as np, pandas as pd
from scipy import stats
S='/tmp/claude-0/-home-claude/c440600a-b326-55e1-b576-52a0682283df/scratchpad'
R=pd.DataFrame([json.loads(l) for l in open(S+'/qcd/rows.jsonl')]).sort_values('date').reset_index(drop=True)
print('n',len(R),'unique',R.date.nunique())
print('shapes ok',all(s==[91,109,91,200] for s in R['shape']),'affines identical',len(set(json.dumps(a) for a in R.affine)),R.affine[0])
print('flipped all',R.flipped_to_LAS.all(),'sform/qform',R.sform.unique(),R.qform.unique(),'nan',R.n_nan.unique())
print('signal vox range',R.n_signal_vox.min(),R.n_signal_vox.max(),' BOLD-mask voxels w/o signal',R.n_bold_mask_vox_without_signal.min(),R.n_bold_mask_vox_without_signal.max(),' signal outside BOLD mask',R.n_sig_outside_bold_mask.max())
same=np.array(R.r_deconv_bold_same_lag0to3.tolist()); mir=np.array(R.r_deconv_bold_mirror_lag0to3.tolist())
print('best lag counts',pd.Series(same.argmax(1)).value_counts().to_dict(),' r at lag2: min %.3f median %.3f'%(same[:,2].min(),np.median(same[:,2])),' mirror max %.3f'%mir.max())
print('coverage min %.3f, n<80 max %d, n zero %d'%(R.cov_min.min(),R.n_cov_lt80.max(),R.n_cov0.max()))
print('pow>0.1 %.3f-%.3f, pow<0.01 max %.5f, lag1 ac %.2f..%.2f'%(R.pow_gt_01.min(),R.pow_gt_01.max(),R.pow_lt_001.max(),R.lag1_ac.min(),R.lag1_ac.max()))
print('raw median parcel IQR %.3f-%.3f (median %.3f); scale_to_ref median %.1f range %.1f-%.1f'%(R.median_parcel_IQR_raw.min(),R.median_parcel_IQR_raw.max(),R.median_parcel_IQR_raw.median(),R.scale_to_ref.median(),R.scale_to_ref.min(),R.scale_to_ref.max()))
# low-coverage parcels
cov=np.stack([np.load(S+f'/qcd/cov_{d}.npy') for d in R.date]); print('parcels with min coverage<0.95:',list(np.flatnonzero(cov.min(0)<0.95)+1), 'min per those', np.round(cov.min(0)[cov.min(0)<0.95],3))
# seasonality / FD of IQR
B=pd.read_csv(S+'/qc/kirby_dwufunc_qc_table.csv',dtype={'date':str})
m=B.merge(R[['date','median_parcel_IQR_raw']],on='date')
D=pd.to_datetime(m.date); doy=D.dt.dayofyear.values; t=((D-D.min()).dt.days/365.25).values; c=np.cos(2*np.pi*doy/365.25); s=np.sin(2*np.pi*doy/365.25); fd=m.FD_art.values
def seasF(y,cov=[]):
    X0=np.column_stack([np.ones(len(y)),t]+cov); X=np.column_stack([X0,c,s])
    rss=((y-X@np.linalg.lstsq(X,y,rcond=None)[0])**2).sum(); rss0=((y-X0@np.linalg.lstsq(X0,y,rcond=None)[0])**2).sum()
    df2=len(y)-X.shape[1]; Fv=((rss0-rss)/2)/(rss/df2); return round(Fv,2), round(1-stats.f.cdf(Fv,2,df2),4)
y=np.log(m.median_parcel_IQR_raw.values); print('deconv IQR: r with FD %.2f; annual %s; with FD %s'%(stats.pearsonr(y,fd)[0],seasF(y),seasF(y,[fd])))
# deconv vs BOLD parcel ts similarity per session (A424, lag 2)
r=[]
for d in R.date:
    a=np.load(S+f'/qcd/ts/A424_deconv_{d}.npy'); b=np.load(S+f'/qc/ts/A424_gm10000_{d}.npy'); a=a[:-2]-a[:-2].mean(0); bb=b[2:]-b[2:].mean(0)
    r.append(np.median((a*bb).sum(0)/np.sqrt((a*a).sum(0)*(bb*bb).sum(0)+1e-12)))
print('parcel-level deconv vs BOLD (lag 2 TR) median r per session: min %.3f median %.3f'%(np.min(r),np.median(r)))
R.to_csv(S+'/qcd/deconv_qc.csv',index=False)
EOF
'''

# %% [Bash] Aggregate deconvolved QC with missing-value handling
r'''
S=/tmp/claude-0/-home-claude/c440600a-b326-55e1-b576-52a0682283df/scratchpad; cd $S && python3 -I - <<'EOF'
import json, numpy as np, pandas as pd
from scipy import stats
S='/tmp/claude-0/-home-claude/c440600a-b326-55e1-b576-52a0682283df/scratchpad'
R=pd.DataFrame([json.loads(l) for l in open(S+'/qcd/rows.jsonl')]).sort_values('date').reset_index(drop=True)
ok=R.r_deconv_bold_same_lag0to3.apply(lambda v: isinstance(v,list)); print('sessions with BOLD comparison',ok.sum(), 'missing:',list(R.date[~ok]))
same=np.array(R.r_deconv_bold_same_lag0to3[ok].tolist()); mir=np.array(R.r_deconv_bold_mirror_lag0to3[ok].tolist())
print('best lag counts',pd.Series(same.argmax(1)).value_counts().to_dict(),' r at lag2: min %.3f median %.3f'%(same[:,2].min(),np.median(same[:,2])),' mirror max %.3f'%mir.max())
print('coverage min %.3f, n<80 max %d, n zero %d'%(R.cov_min.min(),R.n_cov_lt80.max(),R.n_cov0.max()))
print('pow>0.1 %.3f-%.3f, pow<0.01 max %.5f, lag1 ac %.2f..%.2f'%(R.pow_gt_01.min(),R.pow_gt_01.max(),R.pow_lt_001.max(),R.lag1_ac.min(),R.lag1_ac.max()))
print('raw median parcel IQR %.3f-%.3f (median %.3f); scale_to_ref median %.1f range %.1f-%.1f'%(R.median_parcel_IQR_raw.min(),R.median_parcel_IQR_raw.max(),R.median_parcel_IQR_raw.median(),R.scale_to_ref.median(),R.scale_to_ref.min(),R.scale_to_ref.max()))
cov=np.stack([np.load(S+f'/qcd/cov_{d}.npy') for d in R.date]); lo=cov.min(0)<0.95; print('parcels min coverage<0.95:',list(np.flatnonzero(lo)+1), np.round(cov.min(0)[lo],3))
B=pd.read_csv(S+'/qc/kirby_dwufunc_qc_table.csv',dtype={'date':str}); m=B.merge(R[['date','median_parcel_IQR_raw']],on='date')
D=pd.to_datetime(m.date); doy=D.dt.dayofyear.values; t=((D-D.min()).dt.days/365.25).values; c=np.cos(2*np.pi*doy/365.25); s=np.sin(2*np.pi*doy/365.25); fd=m.FD_art.values
def seasF(y,cv=[]):
    X0=np.column_stack([np.ones(len(y)),t]+cv); X=np.column_stack([X0,c,s])
    rss=((y-X@np.linalg.lstsq(X,y,rcond=None)[0])**2).sum(); rss0=((y-X0@np.linalg.lstsq(X0,y,rcond=None)[0])**2).sum()
    df2=len(y)-X.shape[1]; Fv=((rss0-rss)/2)/(rss/df2); return round(Fv,2), round(1-stats.f.cdf(Fv,2,df2),4)
y=np.log(m.median_parcel_IQR_raw.values); print('deconv IQR: r with FD %.2f; annual %s; with FD %s'%(stats.pearsonr(y,fd)[0],seasF(y),seasF(y,[fd])))
r=[]
for d in R.date:
    a=np.load(S+f'/qcd/ts/A424_deconv_{d}.npy'); b=np.load(S+f'/qc/ts/A424_gm10000_{d}.npy'); a=a[:-2]-a[:-2].mean(0); bb=b[2:]-b[2:].mean(0)
    r.append(np.median((a*bb).sum(0)/np.sqrt((a*a).sum(0)*(bb*bb).sum(0)+1e-12)))
print('parcel-level deconv vs BOLD (lag 2 TR) median r: min %.3f median %.3f'%(np.min(r),np.median(r)))
R.to_csv(S+'/qcd/deconv_qc.csv',index=False)
EOF
'''

# %% [Bash] Find extra file and check missing session
r'''
ls /mnt/user-data/outputs/Kirby_MNI_denoised_4D/ | grep dwufunc | grep -v -E '^dwufunc_[0-9]{8}\.nii\.gz$'; S=/tmp/claude-0/-home-claude/c440600a-b326-55e1-b576-52a0682283df/scratchpad; python3 -I -c "
import numpy as np
a=np.load('$S/qcd/ts/A424_deconv_20120412.npy'); b=np.load('$S/qc/ts/A424_gm10000_20120412.npy'); a=a[:-2]-a[:-2].mean(0); bb=b[2:]-b[2:].mean(0)
print(np.median((a*bb).sum(0)/np.sqrt((a*a).sum(0)*(bb*bb).sum(0))))"
'''

# %% [Bash] Build deconvolved QC table and A424 series files
r'''
S=/tmp/claude-0/-home-claude/c440600a-b326-55e1-b576-52a0682283df/scratchpad; O=/mnt/user-data/outputs/Kirby_MNI_denoised_4D; rm -f $O/dwufunc_*.nii.gz; python3 -I - <<'EOF'
import json, numpy as np, pandas as pd, os
S='/tmp/claude-0/-home-claude/c440600a-b326-55e1-b576-52a0682283df/scratchpad'; O='/mnt/user-data/outputs/Kirby_MNI_denoised_4D'
R=pd.read_csv(S+'/qcd/deconv_qc.csv',dtype={'date':str})
B=pd.read_csv(S+'/qc/kirby_dwufunc_qc_table.csv',dtype={'date':str})[['date','FD_art']]
R=R.merge(B,on='date')
lag2=R.r_deconv_bold_same_lag0to3.apply(lambda v: json.loads(v.replace("'",'"'))[2] if isinstance(v,str) else np.nan)
pr=[]
for d in R.date:
    a=np.load(S+f'/qcd/ts/A424_deconv_{d}.npy'); b=np.load(S+f'/qc/ts/A424_gm10000_{d}.npy'); a=a[:-2]-a[:-2].mean(0); bb=b[2:]-b[2:].mean(0)
    pr.append(float(np.median((a*bb).sum(0)/np.sqrt((a*a).sum(0)*(bb*bb).sum(0)))))
Q=pd.DataFrame({'date':pd.to_datetime(R.date).dt.strftime('%Y-%m-%d'),'mean_FD_mm_ART':R.FD_art.round(5),
 'n_signal_voxels':R.n_signal_vox,'A424_min_parcel_coverage':R.cov_min.round(4),
 'A424_median_parcel_IQR_raw_units':R.median_parcel_IQR_raw.round(5),'scale_factor_to_reference_IQR':R.scale_to_ref.round(3),
 'median_power_fraction_above_0.1Hz':R.pow_gt_01.round(4),'median_lag1_autocorrelation':R.lag1_ac.round(4),
 'voxel_r_with_BOLD_at_lag_2TR':lag2.round(4),'parcel_r_with_BOLD_at_lag_2TR':np.round(pr,4)})
Q.to_csv(O+'/kirby_deconv_unfilt_qc_table.csv',index=False)
d=np.array(Q.date,dtype='U10'); yrs=np.array([x[:4] for x in d])
ts=np.stack([np.load(S+f'/qcd/ts/A424_deconv_{x}.npy') for x in R.date]).astype(np.float32)
for name,m in [('2009-2010',np.isin(yrs,['2009','2010'])),('2011',yrs=='2011'),('2012',yrs=='2012'),('2013',yrs=='2013')]:
    p=O+f'/Kirby_A424_timeseries_deconv_{name}.npz'; np.savez_compressed(p,dates=d[m],timeseries=ts[m],labels=np.arange(1,425)); print(name,m.sum(),round(os.path.getsize(p)/1e6,1))
print(Q.describe().T[['min','50%','max']].round(3))
EOF
ls -la $O
'''

# %% [Bash] Inspect CC200 time series mat file
r'''
cd /tmp && python3 - <<'EOF'
import scipy.io as sio, numpy as np
p='/mnt/user-data/uploads/Ranga/Other_projects/Poldrack_fMRI_studies/Kirby_data/_FINAL/ROI time series data/ts_cc200_all.mat'
try:
    m=sio.loadmat(p); 
    for k,v in m.items():
        if not k.startswith('__'): print(k,type(v),getattr(v,'shape',None),getattr(v,'dtype',None))
except Exception as e:
    print('err',e)
    import h5py; f=h5py.File(p); 
    def pr(n,o): print(n,getattr(o,'shape',None),getattr(o,'dtype',None))
    f.visititems(pr)
EOF
'''

