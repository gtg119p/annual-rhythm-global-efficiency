# Original analysis cells, copied verbatim from the analysis notebook, in the order they were run.
# They ran in one persistent Python session: later cells use variables set by earlier cells,
# and paths are those of the original analysis machine. "[Bash]" cells were shell commands.

# %% [Python] Inspect SIMON files to rebuild the replication script
import os, glob, numpy as np, pandas as pd, scipy.io as sio
S='/mnt/user-data/uploads/Ranga/Other_projects/Poldrack_fMRI_studies/SIMON_data'
for r,d,f in os.walk(S):
    if r.count('/')-S.count('/')<=2 and 'data/ses' not in r: print(r, d[:5], [x for x in f][:12])
ph=pd.read_excel(S+'/SIMON_pheno_final_oct2020.xlsx'); print(ph.columns.tolist()); print(ph.head(3).T)
for fn in glob.glob(S+'/**/ts_*study1*.mat',recursive=True):
    M=sio.loadmat(fn); k=[x for x in M if not x.startswith('__')]; print(fn,k,[M[x].shape for x in k])
print(sorted(os.listdir(S+'/data'))[:60], len(os.listdir(S+'/data')))
c=glob.glob(S+'/data/ses-005/*confounds.tsv')[0]; print(pd.read_csv(c,sep='\t').columns.tolist()[:20])

# %% [Python] 
pd.set_option('display.width',250); pd.set_option('display.max_rows',80)
print(ph[['Run','Acq_date','Session','TR','manufacturer','man_model_name','No. of timepoints','Notes']].to_string())
M=sio.loadmat(S+'/_FINAL/ROI time series data/ts_cc200_all_study1.mat')['ts_cc200_all_study1']
print([M[i,0].shape for i in range(5)])
x=M[0,0]; print(np.isnan(x).sum(), (np.abs(x).sum(0)==0).sum())

# %% [Python] Run the global-efficiency script and check it reproduces the earlier numbers
import shutil, runpy, sys, os
G='/tmp/claude-0/-home-claude/c440600a-b326-55e1-b576-52a0682283df/scratchpad/ge'
shutil.copy('/tmp/claude-0/-home-claude/c440600a-b326-55e1-b576-52a0682283df/scratchpad/mail/motion.csv', G+'/motion.csv')
os.chdir(G)
ns=runpy.run_path(G+'/ge_annual_rhythm.py',run_name='__main__')
os.chdir(os.environ['CS_WORKDIR']+'/results')
C=np.load(os.environ['CS_WORKDIR']+'/.cache/kirby_ge.npz',allow_pickle=True)
kt=pd.read_csv(G+'/ge_per_session_kirby.csv')
print('match cached CC200:',np.corrcoef(kt.GE_CC200,C['ge_cc'])[0,1], np.abs(kt.GE_CC200-C['ge_cc']).max())
print('match cached PP272:',np.corrcoef(kt.GE_Power272,C['ge_pp'])[0,1], np.abs(kt.GE_Power272-C['ge_pp']).max())

# %% [Python] Rerun the global-efficiency script with per-year blocks and the empty-region check
os.chdir(G); ns=runpy.run_path(G+'/ge_annual_rhythm.py',run_name='__main__'); os.chdir(os.environ['CS_WORKDIR']+'/results')

# %% [Python] Figure: annual rhythm of global efficiency in Kirby and SIMON after nuisance removal
import glob as _glob, os, pathlib
_plugins = os.environ.get("CS_PLUGINS") or (os.environ["CS_WORKDIR"].rpartition("/claude-science-work/")[0] if os.environ.get("CS_WORKDIR") else os.environ.get("HOME", "")) + "/.claude/plugins/synced/*"
try:
    _helper_files = [f for g in ("", "~g*") for f in _glob.glob(_plugins + "/claude-science" + g + "/skills/sci-core-figure-style/kernel.py") if os.path.isfile(f) and os.access(f, os.R_OK) and (_plugins == os.environ.get("CS_PLUGINS") or os.name == "posix" and all(not s.st_mode & (0o22 if s.st_gid else 2) and s.st_uid in (0, os.getuid()) for s in map(os.stat, [f, *list(pathlib.Path(f).parents)[:8]])))]
    exec(pathlib.Path(max(_helper_files, key=os.path.getctime) if len({f.rpartition("/claude-science")[0] for f in _helper_files}) == 1 else "/helpers-not-found").read_text(encoding="utf-8"))
except OSError:
    print("figure helpers not loaded")
    apply_figure_style = lambda **k: None
    set_frame = panel_letter = goodness_arrow = lambda *a, **k: None
    panel_crops = lambda *a, **k: {}
    render_check = lambda *a, **k: dict.fromkeys(("overlaps", "outside", "cut", "small", "on_data"), ())
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
apply_figure_style(sizes=(9,8,7))
mod=ns  # namespace of the script run
kt=pd.read_csv(G+'/ge_per_session_kirby.csv'); stb=pd.read_csv(G+'/ge_per_session_simon.csv')
# rebuild designs exactly as in the script
mot=pd.read_csv(G+'/motion.csv'); mot['date']=pd.to_datetime(mot['Date'],dayfirst=True); keep=(mot['Mean FD']<=0.5).values; m=mot[keep].reset_index(drop=True); n=len(m)
t=(m.date-m.date.min()).dt.days.values/365.25; tc=t-t.mean(); dow=m.date.dt.dayofweek.values; zf=mod['z']
NK=np.column_stack([np.ones(n),tc,tc**2-(tc**2).mean(),zf(m['Mean FD']),zf(m['Max FD']),zf(m['DVARS_BET'])]+[(dow==k).astype(float) for k in sorted(set(dow))[1:]])
dK=m.date.dt.dayofyear.values
ph=pd.read_excel(mod['SIMON_PHENO']); ph['date']=pd.to_datetime(ph['Acq_date']); tS=(ph.date-ph.date.min()).dt.days.values/365.25; dS=ph.date.dt.dayofyear.values
man=pd.get_dummies(ph['manufacturer'],drop_first=True).values.astype(float)
NS=np.column_stack([np.ones(len(ph)),tS-tS.mean(),zf(stb['mean_FD']),zf(np.log(ph['No. of timepoints'].astype(float))),man,stb['empty_CC200'].values])
def partial(y,N,doy):
    S=np.column_stack([np.sin(2*np.pi*doy/365.25),np.cos(2*np.pi*doy/365.25)]); X=np.column_stack([N,S]); b=np.linalg.lstsq(X,y,rcond=None)[0]
    adj=y-N[:,1:]@b[1:N.shape[1]]; dd=np.arange(1,366); fit=b[0]+b[-2]*np.sin(2*np.pi*dd/365.25)+b[-1]*np.cos(2*np.pi*dd/365.25); return adj,dd,fit
fig,axs=plt.subplots(1,3,figsize=(7.2,2.5),gridspec_kw=dict(wspace=0.45))
mticks=[pd.Timestamp(2011,k,1).dayofyear for k in (1,3,5,7,9,11)]; mlab=['Jan','Mar','May','Jul','Sep','Nov']
yr=m.date.dt.year.values
col={2009:'#4C72B0',2010:'#4C72B0',2011:'#55A868',2012:'#C44E52',2013:'#8172B2'}
a,dd,f=partial(kt.GE_CC200.values,NK,dK)
for y_ in (2010,2011,2012,2013):
    i=(yr==y_)|((y_==2010)&(yr==2009)); axs[0].scatter(dK[i],a[i],s=9,color=col[y_],alpha=0.75,lw=0,label=('Dec 2009–2010' if y_==2010 else str(y_)))
axs[0].plot(dd,f,color='k',lw=1.6); axs[0].set_title('Kirby: peak 7 Nov (n = 154)',loc='left')
axs[0].legend(frameon=False,fontsize=7,handletextpad=0.1,borderaxespad=0.1,loc='lower left',ncol=2,columnspacing=0.6)
a2,dd,f2=partial(stb.GE_CC200.values,NS,dS)
mc={'Siemens':'#4C72B0','Philips':'#DD8452','GE':'#937860'}
for k,c in mc.items():
    i=(ph.manufacturer==k).values; axs[1].scatter(dS[i],a2[i],s=12,color=c,lw=0,alpha=0.85,label=k)
axs[1].plot(dd,f2,color='k',lw=1.6); axs[1].set_title('SIMON: peak 21 Sep (n = 51)',loc='left'); axs[1].legend(frameon=False,fontsize=7,loc='lower left',handletextpad=0.1,borderaxespad=0.1)
# motion
Nm=np.column_stack([np.ones(n),tc,tc**2-(tc**2).mean()]+[(dow==k).astype(float) for k in sorted(set(dow))[1:]])
a3,dd,f3=partial(m['Mean FD'].values,Nm,dK)
axs[2].scatter(dK,a3,s=9,color='#7f7f7f',lw=0,alpha=0.7); axs[2].plot(dd,f3,color='k',lw=1.6); axs[2].set_title('Kirby head motion: peak 30 May',loc='left')
for ax,lab in zip(axs,['Global efficiency, CC200\n(nuisance removed)','Global efficiency, CC200\n(nuisance removed)','Mean FD (mm)\n(time, weekday removed)']):
    ax.set_xticks(mticks); ax.set_xticklabels(mlab); ax.set_xlim(-5,371); ax.set_ylabel(lab); ax.margins(y=0.06)
for ax,l in zip(axs,'abc'): panel_letter(ax,l)
fig.savefig('ge_annual_rhythm_figure.png')
# Methods:
# 1. Global efficiency per session: CC200 ROI correlations binarised at 5, 10, 15, 20 % density, mean over densities.
# 2. Kirby (154 sessions, mean FD <= 0.5 mm): nuisance = linear + quadratic time, mean FD, max FD, DVARS, weekday; SIMON (51 days): time, mean FD, log volumes, manufacturer, empty regions.
# 3. Points are global efficiency with the fitted nuisance terms subtracted; the line is the fitted annual sinusoid (cosinor).
# 4. Panel c: Kirby mean framewise displacement with time trend and weekday removed, with its fitted annual sinusoid.
final_w,min_pt=7.2,7
import pathlib as _pl
scratch=_pl.Path(os.environ['CS_WORKDIR'])/'.cache'; scratch.mkdir(exist_ok=True)
found=render_check(fig,final_width_in=final_w,min_pt=min_pt); findings={k:v for k,v in found.items() if v}
from PIL import Image
saved_dpi=round(Image.open('ge_annual_rhythm_figure.png').info.get('dpi',(0,))[0],1) or 400
print('layout:',round(Image.open('ge_annual_rhythm_figure.png').size[0]/saved_dpi,2),'in',findings or 'nothing found')
for stale in (*scratch.glob('whole.png'),*scratch.glob('crop_*.png')): stale.unlink(missing_ok=True)
im=Image.open('ge_annual_rhythm_figure.png'); w=720; im.resize((w,round(im.height*w/im.width))).save(scratch/'whole.png')
for letter,box in panel_crops(fig,dpi=saved_dpi).items(): Image.open('ge_annual_rhythm_figure.png').crop(box).save(scratch/f'crop_{letter}.png')
plt.close(fig)

# %% [Python] Redraw the global-efficiency figure with legends clear of data
apply_figure_style(sizes=(9,8,7))
fig,axs=plt.subplots(1,3,figsize=(7.2,2.9),gridspec_kw=dict(wspace=0.5))
a,dd,f=partial(kt.GE_CC200.values,NK,dK)
for y_ in (2010,2011,2012,2013):
    i=(yr==y_)|((y_==2010)&(yr==2009)); axs[0].scatter(dK[i],a[i],s=9,color=col[y_],alpha=0.75,lw=0,label=('2009–10' if y_==2010 else str(y_)))
axs[0].plot(dd,f,color='k',lw=1.6); axs[0].set_title('Kirby (n = 154)',loc='left')
axs[0].legend(frameon=False,fontsize=7,handletextpad=0.1,loc='upper left',bbox_to_anchor=(-0.05,-0.16),ncol=4,columnspacing=0.5)
a2,dd,f2=partial(stb.GE_CC200.values,NS,dS)
for k,c in mc.items():
    i=(ph.manufacturer==k).values; axs[1].scatter(dS[i],a2[i],s=12,color=c,lw=0,alpha=0.85,label=k)
axs[1].plot(dd,f2,color='k',lw=1.6); axs[1].set_title('SIMON (n = 51)',loc='left'); axs[1].legend(frameon=False,fontsize=7,loc='upper left',bbox_to_anchor=(-0.05,-0.16),ncol=3,handletextpad=0.1,columnspacing=0.6)
axs[2].scatter(dK,a3,s=9,color='#7f7f7f',lw=0,alpha=0.7); axs[2].plot(dd,f3,color='k',lw=1.6); axs[2].set_title('Kirby head motion',loc='left')
for ax,lab in zip(axs,['Global efficiency (adjusted)','Global efficiency (adjusted)','Mean FD, mm (adjusted)']):
    ax.set_xticks(mticks); ax.set_xticklabels(mlab); ax.set_xlim(-5,371); ax.set_ylabel(lab); ax.margins(y=0.06)
for ax,l in zip(axs,'abc'): panel_letter(ax,l,dx=-0.3)
fig.savefig('ge_annual_rhythm_figure.png')
# Methods:
# 1. Global efficiency per session: CC200 ROI correlations binarised at 5, 10, 15, 20 % density, mean over densities.
# 2. Kirby (sessions with mean FD <= 0.5 mm): nuisance = linear + quadratic time, mean FD, max FD, DVARS, weekday; SIMON: time, mean FD, log volumes, manufacturer, empty regions.
# 3. Points are global efficiency with the fitted nuisance terms subtracted; the line is the fitted annual sinusoid (cosinor).
# 4. Panel c: Kirby mean framewise displacement with time trend and weekday removed, with its fitted annual sinusoid.
found=render_check(fig,final_width_in=7.2,min_pt=7); findings={k:v for k,v in found.items() if v}
saved_dpi=round(Image.open('ge_annual_rhythm_figure.png').info.get('dpi',(0,))[0],1) or 400
print('layout:',round(Image.open('ge_annual_rhythm_figure.png').size[0]/saved_dpi,2),'in',findings or 'nothing found')
for stale in (*scratch.glob('whole.png'),*scratch.glob('crop_*.png')): stale.unlink(missing_ok=True)
im=Image.open('ge_annual_rhythm_figure.png'); im.resize((720,round(im.height*720/im.width))).save(scratch/'whole.png')
plt.close(fig)

# %% [Python] Redraw with SIMON scanners by marker shape
apply_figure_style(sizes=(9,8,7))
fig,axs=plt.subplots(1,3,figsize=(7.2,2.9),gridspec_kw=dict(wspace=0.5))
for y_ in (2010,2011,2012,2013):
    i=(yr==y_)|((y_==2010)&(yr==2009)); axs[0].scatter(dK[i],a[i],s=9,color=col[y_],alpha=0.75,lw=0,label=('2009–10' if y_==2010 else str(y_)))
axs[0].plot(dd,f,color='k',lw=1.6); axs[0].set_title('Kirby (n = 154)',loc='left')
axs[0].legend(frameon=False,fontsize=7,handletextpad=0.1,loc='upper left',bbox_to_anchor=(-0.05,-0.16),ncol=4,columnspacing=0.5)
for k,mk in {'Siemens':'o','Philips':'s','GE':'^'}.items():
    i=(ph.manufacturer==k).values; axs[1].scatter(dS[i],a2[i],s=14,marker=mk,facecolor='#C26A00',edgecolor='none',alpha=0.85,label=k)
axs[1].plot(dd,f2,color='k',lw=1.6); axs[1].set_title('SIMON (n = 51)',loc='left'); axs[1].legend(frameon=False,fontsize=7,loc='upper left',bbox_to_anchor=(-0.05,-0.16),ncol=3,handletextpad=0.1,columnspacing=0.6)
axs[2].scatter(dK,a3,s=9,color='#7f7f7f',lw=0,alpha=0.7); axs[2].plot(dd,f3,color='k',lw=1.6); axs[2].set_title('Kirby head motion',loc='left')
for ax,lab in zip(axs,['Global efficiency (adjusted)','Global efficiency (adjusted)','Mean FD, mm (adjusted)']):
    ax.set_xticks(mticks); ax.set_xticklabels(mlab); ax.set_xlim(-5,371); ax.set_ylabel(lab); ax.margins(y=0.06)
for ax,l in zip(axs,'abc'): panel_letter(ax,l,dx=-0.3)
fig.savefig('ge_annual_rhythm_figure.png')
# Methods:
# 1. Global efficiency per session: CC200 ROI correlations binarised at 5, 10, 15, 20 % density, mean over densities.
# 2. Kirby (sessions with mean FD <= 0.5 mm): nuisance = linear + quadratic time, mean FD, max FD, DVARS, weekday; SIMON: time, mean FD, log volumes, manufacturer, empty regions.
# 3. Points are global efficiency with the fitted nuisance terms subtracted; the line is the fitted annual sinusoid (cosinor).
# 4. Panel c: Kirby mean framewise displacement with time trend and weekday removed, with its fitted annual sinusoid.
found=render_check(fig,final_width_in=7.2,min_pt=7); print({k:v for k,v in found.items() if v} or 'nothing found')
plt.close(fig)

# %% [Python] Test the script with source files and with the CSV fallback
import subprocess, tempfile, shutil
src=open(G+'/ge_annual_rhythm.py').read()
def run_variant(root,folder):
    os.makedirs(folder,exist_ok=True); s=src.replace("ROOT = r'Z:/Ranga/Other_projects/Poldrack_fMRI_studies'",f"ROOT = r'{root}'")
    open(folder+'/ge_annual_rhythm.py','w').write(s); shutil.copy(G+'/motion.csv',folder)
    r=subprocess.run([sys.executable,'ge_annual_rhythm.py'],cwd=folder,capture_output=True,text=True); print(r.stderr[-1500:]); return pd.read_csv(folder+'/ge_annual_results.csv'), r.stdout
A,_=run_variant('/mnt/user-data/uploads/Ranga/Other_projects/Poldrack_fMRI_studies',G+'/full')
tmp=G+'/csvonly'; os.makedirs(tmp,exist_ok=True)
for f in ('ge_per_session_kirby.csv','ge_per_session_simon.csv'): shutil.copy(G+'/full/'+f,tmp)
B,out=run_variant('/nonexistent',tmp); print(out[:300])
print('identical:', np.allclose(A[['F','p']].values,B[['F','p']].values,equal_nan=True), (A.peak.fillna('')==B.peak.fillna('')).all())
print(A[['dataset','atlas','model','F','df2','p','shift_p','peak','eta2']].to_string(index=False))


# %% [Python] Figure 1 with panel d (SIMON head motion), 2 x 2 layout; redraws the manuscript version of Figure 1 (cell above) and adds panel d. Added 13 Dec 2026.
import glob as _glob, os, pathlib
_plugins = os.environ.get("CS_PLUGINS") or (os.environ["CS_WORKDIR"].rpartition("/claude-science-work/")[0] if os.environ.get("CS_WORKDIR") else os.environ.get("HOME", "")) + "/.claude/plugins/synced/*"
try:
    _helper_files = [f for g in ("", "~g*") for f in _glob.glob(_plugins + "/claude-science" + g + "/skills/sci-core-figure-style/kernel.py") if os.path.isfile(f) and os.access(f, os.R_OK) and (_plugins == os.environ.get("CS_PLUGINS") or os.name == "posix" and all(not s.st_mode & (0o22 if s.st_gid else 2) and s.st_uid in (0, os.getuid()) for s in map(os.stat, [f, *list(pathlib.Path(f).parents)[:8]])))]
    exec(pathlib.Path(max(_helper_files, key=os.path.getctime) if len({f.rpartition("/claude-science")[0] for f in _helper_files}) == 1 else "/helpers-not-found").read_text(encoding="utf-8"))
except OSError:
    print("figure helpers not loaded")
    apply_figure_style = lambda **k: None
    set_frame = panel_letter = goodness_arrow = lambda *a, **k: None
    panel_crops = lambda *a, **k: {}
    render_check = lambda *a, **k: dict.fromkeys(("overlaps", "outside", "cut", "small", "on_data"), ())
import numpy as np, pandas as pd, scipy.stats as st
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
# ---- state rebuilt exactly as in the original Figure 1 cells (t057_09 lines 16-31, 37, 43-44); data from the posted package ----
G='/home/claude/annual-rhythm-global-efficiency/ge_annual_rhythm'
SIMON_PHENO='/mnt/user-data/uploads/Ranga/Other_projects/Poldrack_fMRI_studies/SIMON_data/SIMON_pheno_final_oct2020.xlsx'
def zf(v): v = np.asarray(v, float); return (v - v.mean()) / v.std()   # z() of ge_annual_rhythm.py
kt=pd.read_csv(G+'/ge_per_session_kirby.csv'); stb=pd.read_csv(G+'/ge_per_session_simon.csv')
mot=pd.read_csv(G+'/motion.csv'); mot['date']=pd.to_datetime(mot['Date'],dayfirst=True); keep=(mot['Mean FD']<=0.5).values; m=mot[keep].reset_index(drop=True); n=len(m)
t=(m.date-m.date.min()).dt.days.values/365.25; tc=t-t.mean(); dow=m.date.dt.dayofweek.values
NK=np.column_stack([np.ones(n),tc,tc**2-(tc**2).mean(),zf(m['Mean FD']),zf(m['Max FD']),zf(m['DVARS_BET'])]+[(dow==k).astype(float) for k in sorted(set(dow))[1:]])
dK=m.date.dt.dayofyear.values
ph=pd.read_excel(SIMON_PHENO); ph['date']=pd.to_datetime(ph['Acq_date']); tS=(ph.date-ph.date.min()).dt.days.values/365.25; dS=ph.date.dt.dayofyear.values
man=pd.get_dummies(ph['manufacturer'],drop_first=True).values.astype(float)
NS=np.column_stack([np.ones(len(ph)),tS-tS.mean(),zf(stb['mean_FD']),zf(np.log(ph['No. of timepoints'].astype(float))),man,stb['empty_CC200'].values])
def partial(y,N,doy):
    S=np.column_stack([np.sin(2*np.pi*doy/365.25),np.cos(2*np.pi*doy/365.25)]); X=np.column_stack([N,S]); b=np.linalg.lstsq(X,y,rcond=None)[0]
    adj=y-N[:,1:]@b[1:N.shape[1]]; dd=np.arange(1,366); fit=b[0]+b[-2]*np.sin(2*np.pi*dd/365.25)+b[-1]*np.cos(2*np.pi*dd/365.25); return adj,dd,fit
mticks=[pd.Timestamp(2011,k,1).dayofyear for k in (1,3,5,7,9,11)]; mlab=['Jan','Mar','May','Jul','Sep','Nov']
yr=m.date.dt.year.values
col={2009:'#4C72B0',2010:'#4C72B0',2011:'#55A868',2012:'#C44E52',2013:'#8172B2'}
a,dd,f=partial(kt.GE_CC200.values,NK,dK)
a2,dd,f2=partial(stb.GE_CC200.values,NS,dS)
Nm=np.column_stack([np.ones(n),tc,tc**2-(tc**2).mean()]+[(dow==k).astype(float) for k in sorted(set(dow))[1:]])
a3,dd,f3=partial(m['Mean FD'].values,Nm,dK)
# ---- new: SIMON mean FD, nuisance as in the original SIMON motion test (t028_06/07): time, manufacturer, log volumes ----
NSm=np.column_stack([np.ones(len(ph)),tS-tS.mean(),man,zf(np.log(ph['No. of timepoints'].astype(float)))])
a4,dd,f4=partial(stb['mean_FD'].values,NSm,dS)
def ftest(y,N,doy):
    S=np.column_stack([np.sin(2*np.pi*doy/365.25),np.cos(2*np.pi*doy/365.25)]); X=np.column_stack([N,S])
    r1=y-N@np.linalg.lstsq(N,y,rcond=None)[0]; b=np.linalg.lstsq(X,y,rcond=None)[0]; r2=y-X@b; df=len(y)-X.shape[1]
    F=((r1@r1-r2@r2)/2)/(r2@r2/df); pk=(np.arctan2(b[-2],b[-1])*365.25/(2*np.pi))%365.25
    return F,df,st.f.sf(F,2,df),(pd.Timestamp('2011-01-01')+pd.Timedelta(days=pk-1)).strftime('%d %b')
print('check, SIMON mean FD (original: F(2,44)=0.25 p=0.783 peak 05 Feb): F(2,%d)=%.2f p=%.3f peak %s'%(lambda r:(r[1],r[0],r[2],r[3]))(ftest(stb['mean_FD'].values,NSm,dS)))
print('check, Kirby mean FD (manuscript: F(2,145)=11.19, peak 27 May): F(2,%d)=%.2f p=%.2g peak %s'%(lambda r:(r[1],r[0],r[2],r[3]))(ftest(m['Mean FD'].values,Nm,dK)))
# ---- drawing: t057_11 (the version in the manuscript) in a 2 x 2 layout, plus panel d ----
apply_figure_style(sizes=(9,8,7))
fig,ax2=plt.subplots(2,2,figsize=(7.2,5.9),gridspec_kw=dict(wspace=0.42,hspace=0.78)); axs=ax2.ravel()
for y_ in (2010,2011,2012,2013):
    i=(yr==y_)|((y_==2010)&(yr==2009)); axs[0].scatter(dK[i],a[i],s=9,color=col[y_],alpha=0.75,lw=0,label=('2009–10' if y_==2010 else str(y_)))
axs[0].plot(dd,f,color='k',lw=1.6); axs[0].set_title('Kirby (n = 154)',loc='left')
axs[0].legend(frameon=False,fontsize=7,handletextpad=0.1,loc='upper left',bbox_to_anchor=(-0.05,-0.16),ncol=4,columnspacing=0.5)
for k,mk in {'Siemens':'o','Philips':'s','GE':'^'}.items():
    i=(ph.manufacturer==k).values; axs[1].scatter(dS[i],a2[i],s=14,marker=mk,facecolor='#C26A00',edgecolor='none',alpha=0.85,label=k)
axs[1].plot(dd,f2,color='k',lw=1.6); axs[1].set_title('SIMON (n = 51)',loc='left'); axs[1].legend(frameon=False,fontsize=7,loc='upper left',bbox_to_anchor=(-0.05,-0.16),ncol=3,handletextpad=0.1,columnspacing=0.6)
axs[2].scatter(dK,a3,s=9,color='#7f7f7f',lw=0,alpha=0.7); axs[2].plot(dd,f3,color='k',lw=1.6); axs[2].set_title('Kirby head motion',loc='left')
for k,mk in {'Siemens':'o','Philips':'s','GE':'^'}.items():
    i=(ph.manufacturer==k).values; axs[3].scatter(dS[i],a4[i],s=14,marker=mk,facecolor='#7f7f7f',edgecolor='none',alpha=0.8)
axs[3].plot(dd,f4,color='k',lw=1.6,ls=(0,(4,2))); axs[3].set_title('SIMON head motion',loc='left')
for ax,lab in zip(axs,['Global efficiency (adjusted)','Global efficiency (adjusted)','Mean FD, mm (adjusted)','Mean FD, mm (adjusted)']):
    ax.set_xticks(mticks); ax.set_xticklabels(mlab); ax.set_xlim(-5,371); ax.set_ylabel(lab); ax.margins(y=0.06)
for ax,l in zip(axs,'abcd'): panel_letter(ax,l,dx=-0.3)
fig.savefig('ge_annual_rhythm_figure.png')
# Methods:
# 1. Global efficiency per session: CC200 ROI correlations binarised at 5, 10, 15, 20 % density, mean over densities.
# 2. Kirby (sessions with mean FD <= 0.5 mm): nuisance = linear + quadratic time, mean FD, max FD, DVARS, weekday; SIMON: time, mean FD, log volumes, manufacturer, empty regions.
# 3. Panels a, b: global efficiency with the fitted nuisance terms subtracted; the line is the fitted annual sinusoid (cosinor).
# 4. Panel c: Kirby mean framewise displacement with time trend and weekday removed, with its fitted annual sinusoid.
# 5. Panel d: SIMON mean framewise displacement (from the distributed confound files) with time trend, manufacturer and log number of volumes removed; dashed line: fitted annual sinusoid, not significant.
final_w,min_pt=7.2,7
from PIL import Image
scratch=pathlib.Path(os.environ['CS_WORKDIR'])/'.cache'; scratch.mkdir(parents=True,exist_ok=True)
found=render_check(fig,final_width_in=final_w,min_pt=min_pt); findings={k:v for k,v in found.items() if v}
saved_dpi=round(Image.open('ge_annual_rhythm_figure.png').info.get('dpi',(0,))[0],1) or 400
saved_w=round(Image.open('ge_annual_rhythm_figure.png').size[0]/saved_dpi,2)
print(f'layout check: {saved_w} in wide (target {final_w} in);', f'found {findings}' if findings else 'not checked' if () in found.values() else 'nothing found', Image.open('ge_annual_rhythm_figure.png').size)
for stale in (*scratch.glob('whole.png'),*scratch.glob('crop_*.png')): stale.unlink(missing_ok=True)
im=Image.open('ge_annual_rhythm_figure.png'); w=round(final_w*100); im.resize((w,round(im.height*w/im.width))).save(scratch/'whole.png')
for letter,box in panel_crops(fig,dpi=saved_dpi).items(): Image.open('ge_annual_rhythm_figure.png').crop(box).save(scratch/f'crop_{letter}.png')
print(sorted(p.name for p in scratch.glob('crop_*.png')))
plt.close(fig)

# %% [Python] Figure 1, 2 x 2, each panel taller than wide (box aspect 1.25); this is the version in the manuscript. Added 13 Dec 2026.
import glob as _glob, os, pathlib
_plugins = os.environ.get("CS_PLUGINS") or (os.environ["CS_WORKDIR"].rpartition("/claude-science-work/")[0] if os.environ.get("CS_WORKDIR") else os.environ.get("HOME", "")) + "/.claude/plugins/synced/*"
try:
    _helper_files = [f for g in ("", "~g*") for f in _glob.glob(_plugins + "/claude-science" + g + "/skills/sci-core-figure-style/kernel.py") if os.path.isfile(f) and os.access(f, os.R_OK) and (_plugins == os.environ.get("CS_PLUGINS") or os.name == "posix" and all(not s.st_mode & (0o22 if s.st_gid else 2) and s.st_uid in (0, os.getuid()) for s in map(os.stat, [f, *list(pathlib.Path(f).parents)[:8]])))]
    exec(pathlib.Path(max(_helper_files, key=os.path.getctime) if len({f.rpartition("/claude-science")[0] for f in _helper_files}) == 1 else "/helpers-not-found").read_text(encoding="utf-8"))
except OSError:
    print("figure helpers not loaded")
    apply_figure_style = lambda **k: None
    set_frame = panel_letter = goodness_arrow = lambda *a, **k: None
    panel_crops = lambda *a, **k: {}
    render_check = lambda *a, **k: dict.fromkeys(("overlaps", "outside", "cut", "small", "on_data"), ())
import numpy as np, pandas as pd, scipy.stats as st
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
# ---- state rebuilt exactly as in the original Figure 1 cells (t057_09 lines 16-31, 37, 43-44); data from the posted package ----
G='/home/claude/annual-rhythm-global-efficiency/ge_annual_rhythm'
SIMON_PHENO='/mnt/user-data/uploads/Ranga/Other_projects/Poldrack_fMRI_studies/SIMON_data/SIMON_pheno_final_oct2020.xlsx'
def zf(v): v = np.asarray(v, float); return (v - v.mean()) / v.std()   # z() of ge_annual_rhythm.py
kt=pd.read_csv(G+'/ge_per_session_kirby.csv'); stb=pd.read_csv(G+'/ge_per_session_simon.csv')
mot=pd.read_csv(G+'/motion.csv'); mot['date']=pd.to_datetime(mot['Date'],dayfirst=True); keep=(mot['Mean FD']<=0.5).values; m=mot[keep].reset_index(drop=True); n=len(m)
t=(m.date-m.date.min()).dt.days.values/365.25; tc=t-t.mean(); dow=m.date.dt.dayofweek.values
NK=np.column_stack([np.ones(n),tc,tc**2-(tc**2).mean(),zf(m['Mean FD']),zf(m['Max FD']),zf(m['DVARS_BET'])]+[(dow==k).astype(float) for k in sorted(set(dow))[1:]])
dK=m.date.dt.dayofyear.values
ph=pd.read_excel(SIMON_PHENO); ph['date']=pd.to_datetime(ph['Acq_date']); tS=(ph.date-ph.date.min()).dt.days.values/365.25; dS=ph.date.dt.dayofyear.values
man=pd.get_dummies(ph['manufacturer'],drop_first=True).values.astype(float)
NS=np.column_stack([np.ones(len(ph)),tS-tS.mean(),zf(stb['mean_FD']),zf(np.log(ph['No. of timepoints'].astype(float))),man,stb['empty_CC200'].values])
def partial(y,N,doy):
    S=np.column_stack([np.sin(2*np.pi*doy/365.25),np.cos(2*np.pi*doy/365.25)]); X=np.column_stack([N,S]); b=np.linalg.lstsq(X,y,rcond=None)[0]
    adj=y-N[:,1:]@b[1:N.shape[1]]; dd=np.arange(1,366); fit=b[0]+b[-2]*np.sin(2*np.pi*dd/365.25)+b[-1]*np.cos(2*np.pi*dd/365.25); return adj,dd,fit
mticks=[pd.Timestamp(2011,k,1).dayofyear for k in (1,3,5,7,9,11)]; mlab=['Jan','Mar','May','Jul','Sep','Nov']
yr=m.date.dt.year.values
col={2009:'#4C72B0',2010:'#4C72B0',2011:'#55A868',2012:'#C44E52',2013:'#8172B2'}
a,dd,f=partial(kt.GE_CC200.values,NK,dK)
a2,dd,f2=partial(stb.GE_CC200.values,NS,dS)
Nm=np.column_stack([np.ones(n),tc,tc**2-(tc**2).mean()]+[(dow==k).astype(float) for k in sorted(set(dow))[1:]])
a3,dd,f3=partial(m['Mean FD'].values,Nm,dK)
# SIMON mean FD, nuisance as in the original SIMON motion test (t028_06/07): time, manufacturer, log volumes
NSm=np.column_stack([np.ones(len(ph)),tS-tS.mean(),man,zf(np.log(ph['No. of timepoints'].astype(float)))])
a4,dd,f4=partial(stb['mean_FD'].values,NSm,dS)
# ---- drawing: as the previous cell, with each panel's plot box 1.25 times as tall as it is wide ----
apply_figure_style(sizes=(9,8,7))
fig,ax2=plt.subplots(2,2,figsize=(7.2,9.0),gridspec_kw=dict(wspace=0.42,hspace=0.42)); axs=ax2.ravel()
for ax in axs: ax.set_box_aspect(1.25)
for y_ in (2010,2011,2012,2013):
    i=(yr==y_)|((y_==2010)&(yr==2009)); axs[0].scatter(dK[i],a[i],s=9,color=col[y_],alpha=0.75,lw=0,label=('2009–10' if y_==2010 else str(y_)))
axs[0].plot(dd,f,color='k',lw=1.6); axs[0].set_title('Kirby (n = 154)',loc='left')
axs[0].legend(frameon=False,fontsize=7,handletextpad=0.1,loc='upper left',bbox_to_anchor=(-0.05,-0.09),ncol=4,columnspacing=0.5)
for k,mk in {'Siemens':'o','Philips':'s','GE':'^'}.items():
    i=(ph.manufacturer==k).values; axs[1].scatter(dS[i],a2[i],s=14,marker=mk,facecolor='#C26A00',edgecolor='none',alpha=0.85,label=k)
axs[1].plot(dd,f2,color='k',lw=1.6); axs[1].set_title('SIMON (n = 51)',loc='left'); axs[1].legend(frameon=False,fontsize=7,loc='upper left',bbox_to_anchor=(-0.05,-0.09),ncol=3,handletextpad=0.1,columnspacing=0.6)
axs[2].scatter(dK,a3,s=9,color='#7f7f7f',lw=0,alpha=0.7); axs[2].plot(dd,f3,color='k',lw=1.6); axs[2].set_title('Kirby head motion',loc='left')
for k,mk in {'Siemens':'o','Philips':'s','GE':'^'}.items():
    i=(ph.manufacturer==k).values; axs[3].scatter(dS[i],a4[i],s=14,marker=mk,facecolor='#7f7f7f',edgecolor='none',alpha=0.8)
axs[3].plot(dd,f4,color='k',lw=1.6,ls=(0,(4,2))); axs[3].set_title('SIMON head motion',loc='left')
for ax,lab in zip(axs,['Global efficiency (adjusted)','Global efficiency (adjusted)','Mean FD, mm (adjusted)','Mean FD, mm (adjusted)']):
    ax.set_xticks(mticks); ax.set_xticklabels(mlab); ax.set_xlim(-5,371); ax.set_ylabel(lab); ax.margins(y=0.06)
for ax,l in zip(axs,'abcd'): panel_letter(ax,l,dx=-0.3)
fig.savefig('ge_annual_rhythm_figure.png')
# Methods:
# 1. Global efficiency per session: CC200 ROI correlations binarised at 5, 10, 15, 20 % density, mean over densities.
# 2. Kirby (sessions with mean FD <= 0.5 mm): nuisance = linear + quadratic time, mean FD, max FD, DVARS, weekday; SIMON: time, mean FD, log volumes, manufacturer, empty regions.
# 3. Panels a, b: global efficiency with the fitted nuisance terms subtracted; the line is the fitted annual sinusoid (cosinor).
# 4. Panel c: Kirby mean framewise displacement with time trend and weekday removed, with its fitted annual sinusoid.
# 5. Panel d: SIMON mean framewise displacement (from the distributed confound files) with time trend, manufacturer and log number of volumes removed; dashed line: fitted annual sinusoid, not significant.
final_w,min_pt=7.2,7
from PIL import Image
scratch=pathlib.Path(os.environ['CS_WORKDIR'])/'.cache'; scratch.mkdir(parents=True,exist_ok=True)
found=render_check(fig,final_width_in=final_w,min_pt=min_pt); findings={k:v for k,v in found.items() if v}
saved_dpi=round(Image.open('ge_annual_rhythm_figure.png').info.get('dpi',(0,))[0],1) or 400
saved_w=round(Image.open('ge_annual_rhythm_figure.png').size[0]/saved_dpi,2)
print(f'layout check: {saved_w} in wide (target {final_w} in);', f'found {findings}' if findings else 'not checked' if () in found.values() else 'nothing found', Image.open('ge_annual_rhythm_figure.png').size)
for ax,l in zip(axs,'abcd'):
    bb=ax.get_window_extent(); print(l,'plot box w x h (in): %.2f x %.2f'%(bb.width/fig.dpi,bb.height/fig.dpi))
for stale in (*scratch.glob('whole.png'),*scratch.glob('crop_*.png')): stale.unlink(missing_ok=True)
im=Image.open('ge_annual_rhythm_figure.png'); w=round(final_w*100); im.resize((w,round(im.height*w/im.width))).save(scratch/'whole.png')
for letter,box in panel_crops(fig,dpi=saved_dpi).items(): Image.open('ge_annual_rhythm_figure.png').crop(box).save(scratch/f'crop_{letter}.png')
plt.close(fig)
