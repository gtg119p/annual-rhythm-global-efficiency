# Original analysis cells, copied verbatim from the analysis notebook, in the order they were run.
# They ran in one persistent Python session: later cells use variables set by earlier cells,
# and paths are those of the original analysis machine. "[Bash]" cells were shell commands.

# %% [Python] Look at the lab's README files, SIMON phenotype table and HRF-parameter files
import os, numpy as np, pandas as pd, scipy.io as sio
R='/mnt/user-data/uploads/Ranga/Other_projects/Poldrack_fMRI_studies/'
for f in ['Kirby_data/_FINAL/README_.txt','Kirby_data/_FINAL/QC_notes.txt','Kirby_data/_FINAL/ROI time series data/Atlases info/pp272_atlas/Readme.txt','SIMON_data/_FINAL/README_.txt','SIMON_data/README.txt','SIMON_data/README_1.txt','SIMON_data/README_2.txt','SIMON_data/info/niak_confounds.txt']:
    print('=====',f); print(open(R+f,errors='replace').read()[:2000])
def show(p):
    try:
        m=sio.loadmat(R+p)
        for k,v in m.items():
            if not k.startswith('__'): print(' ',k,getattr(v,'shape',None),getattr(v,'dtype',None))
        return m
    except Exception as e:
        import h5py; f=h5py.File(R+p,'r'); f.visititems(lambda n,o: print('  h5',n,getattr(o,'shape',None),getattr(o,'dtype',None))); return f
print('--- Kirby HRF'); kh=show('Kirby_data/_FINAL/HRF_parameters_all_pp272.mat')
print('--- SIMON HRF'); sh=show('SIMON_data/HRF_parameters_all_pp272.mat')
print('--- Kirby cov'); kc=show('Kirby_data/_FINAL/second_level_covariates_CONN.mat')
print('--- SIMON TR'); tr=show('SIMON_data/_FINAL/TR.mat')
print('--- Kirby ts pp272'); kt=show('Kirby_data/_FINAL/ROI time series data/ts_pp272_all.mat')
print('--- SIMON ts pp272'); stt=show('SIMON_data/ts_pp272_all_study1.mat')
print('--- netIDs'); nid=show('Kirby_data/_FINAL/ROI time series data/Atlases info/pp272_atlas/pp272_mni_mat_netID.mat')
ph=pd.read_excel(R+'SIMON_data/SIMON_pheno_final_oct2020.xlsx'); pd.set_option('display.width',250); pd.set_option('display.max_columns',40)
print(ph.shape); print(ph.head(8).to_string()); print(ph.columns.tolist())
p2=pd.read_csv(R+'SIMON_data/info/SIMON_pheno.csv'); print(p2.shape, p2.columns.tolist()); print(p2.head(5).to_string())

# %% [Bash] Summarise the SIMON data folder listing and find the confound files
r'''
python3 - <<'EOF'
import json,re,collections
d=json.load(open('/root/.claude/projects/-home-claude/c440600a-b326-55e1-b576-52a0682283df/tool-results/mcp-remote-devices-device_list_dir-1796429711083-ett0vn.txt'))
E=d['entries']; print(len(E), d.get('truncated'))
files=[e for e in E if e['type']=='file']
pat=collections.Counter(re.sub(r'ses-\d+[a-z]?','ses-X',re.sub(r'run-\d+','run-N',e['name'])) for e in files)
for k,v in pat.most_common(25): print(v,k)
tsv=[e for e in files if e['name'].endswith('.tsv')]; print(len(tsv), sum(e['size'] for e in tsv)/1e6,'MB'); print([e['name'] for e in tsv[:4]])
json.dump([e['name'] for e in tsv],open('/tmp/claude-0/-home-claude/c440600a-b326-55e1-b576-52a0682283df/scratchpad/simon_tsv.json','w'))
EOF
'''

# %% [Bash] Build the list of SIMON confound file paths
r'''
python3 - <<'EOF'
import json
n=json.load(open('/tmp/claude-0/-home-claude/c440600a-b326-55e1-b576-52a0682283df/scratchpad/simon_tsv.json'))
base='Z:\\Ranga\\Other_projects\\Poldrack_fMRI_studies\\SIMON_data\\data\\'
p=[base+x.replace('/','\\') for x in n]
print(json.dumps(p[:40])); print('#####'); print(json.dumps(p[40:]))
EOF
'''

# %% [Python] Annual-rhythm screen of other Kirby measures (graph, HRF, directed connectivity, amplitude) with their motion sensitivity
import numpy as np, pandas as pd, scipy.io as sio, scipy.stats as st, glob, os
from scipy.sparse.csgraph import shortest_path
R='/mnt/user-data/uploads/Ranga/Other_projects/Poldrack_fMRI_studies/'
MOT='/tmp/claude-0/-home-claude/c440600a-b326-55e1-b576-52a0682283df/scratchpad/mail/motion.csv'
mot=pd.read_csv(MOT); mot['date']=pd.to_datetime(mot['Date'],format='%d-%m-%Y'); keep=(mot['Mean FD']<=0.5).values
m=mot[keep].reset_index(drop=True); n=len(m)
t=(m.date-m.date.min()).dt.days.values/365.25; tc=t-t.mean(); doy=m.date.dt.dayofyear.values
z_=lambda v:(v-v.mean())/v.std()
dow=m.date.dt.dayofweek.values
N=np.column_stack([np.ones(n),tc,tc**2-(tc**2).mean(),z_(m['Mean FD'].values),z_(m['Max FD'].values),z_(m['DVARS_BET'].values)]+[(dow==k).astype(float) for k in sorted(set(dow))[1:]])
S=np.column_stack([np.sin(2*np.pi*doy/365.25),np.cos(2*np.pi*doy/365.25)])
Nnomot=np.delete(N,[3,4,5],axis=1)
def F2(y,Nn,Sx):
    X=np.column_stack([Nn,Sx]); r0=y-Nn@np.linalg.lstsq(Nn,y,rcond=None)[0]; b=np.linalg.lstsq(X,y,rcond=None)[0]; r1=y-X@b; df=len(y)-X.shape[1]
    return ((r0@r0-r1@r1)/Sx.shape[1])/((r1@r1)/df),df,b[-Sx.shape[1]:]
d2s=lambda pk:(pd.Timestamp("2011-01-01")+pd.Timedelta(days=float(pk)-1)).strftime("%d %b")
rows=[]
def test(name,v,family='main'):
    v=np.asarray(v,float); F,df,ab=F2(v,N,S); p=st.f.sf(F,2,df)
    Fn=np.array([F2(v,N,np.roll(S,k,axis=0))[0] for k in range(1,n)]); ps=(1+(Fn>=F).sum())/n
    pk=(np.arctan2(ab[0],ab[1])*365.25/(2*np.pi))%365.25
    Fm,dfm,_=F2(v,Nnomot,N[:,3:6]); eta_m=Fm*3/(Fm*3+dfm)     # variance explained by the three motion terms
    rows.append(dict(measure=name,family=family,r_meanFD=np.corrcoef(v,m['Mean FD'])[0,1],motion_eta2=eta_m,F=F,p=p,p_shift=ps,amp_over_sd=np.hypot(*ab)/v.std(ddof=1),peak=d2s(pk),eta2=F*2/(F*2+df)))
iu=lambda k:np.triu_indices(k,1)
# ---------- connectivity matrices
ts_cc=sio.loadmat(R+'Kirby_data/_FINAL/ROI time series data/ts_cc200_all.mat')['ts_cc200_all'][:,:,keep]
ts_pp=sio.loadmat(R+'Kirby_data/_FINAL/ROI time series data/ts_pp272_all.mat')['ts_pp272_all'][:,:,keep]
print('pp272 ts finite:',np.isfinite(ts_pp).all(),'zero-variance ROI-sessions:',(ts_pp.std(0)==0).sum())
nid=sio.loadmat(R+'Kirby_data/_FINAL/ROI time series data/Atlases info/pp272_atlas/pp272_mni_mat_netID.mat'); net=nid['pp272_netID'].ravel()
print('networks:',dict(zip(*np.unique(net,return_counts=True))))
def graph(Rm,dens):
    k=Rm.shape[0]; W=Rm.copy(); np.fill_diagonal(W,-np.inf); w=W[iu(k)]; thr=np.sort(w)[::-1][int(dens*w.size)-1]
    A=(W>=thr).astype(float); D=shortest_path(A,unweighted=True); 
    with np.errstate(divide='ignore'): inv=1/D
    inv[~np.isfinite(inv)]=0; np.fill_diagonal(inv,0); ge=inv.sum()/(k*(k-1))
    deg=A.sum(1); tri=np.einsum('ij,jk,ki->i',A,A,A); cc=np.where(deg>1,tri/np.maximum(deg*(deg-1),1),0).mean()
    return ge,cc,A
def modQ(A,c):
    kdeg=A.sum(1); m2=kdeg.sum(); same=c[:,None]==c[None,:]; return ((A-np.outer(kdeg,kdeg)/m2)*same).sum()/m2
dens=[0.05,0.10,0.15,0.20]
G={k:[] for k in ['fc_cc','ge_cc','cl_cc','fc_pp','ge_pp','cl_pp','Q_pp','seg_pp']}
for s in range(n):
    Rc=np.corrcoef(ts_cc[:,:,s].T); G['fc_cc'].append(np.arctanh(Rc[iu(190)]).mean())
    g=[graph(Rc,d) for d in dens]; G['ge_cc'].append(np.mean([x[0] for x in g])); G['cl_cc'].append(np.mean([x[1] for x in g]))
    Rp=np.corrcoef(ts_pp[:,:,s].T); Zp=np.arctanh(np.clip(Rp,-0.999999,0.999999)); G['fc_pp'].append(Zp[iu(272)].mean())
    g=[graph(Rp,d) for d in dens]; G['ge_pp'].append(np.mean([x[0] for x in g])); G['cl_pp'].append(np.mean([x[1] for x in g])); G['Q_pp'].append(np.mean([modQ(x[2],net) for x in g]))
    Zpos=np.where(Zp>0,Zp,0); same=(net[:,None]==net[None,:]); off=~np.eye(272,dtype=bool); w=Zpos[same&off].mean(); b=Zpos[~same].mean(); G['seg_pp'].append((w-b)/w)
test('Mean FC, CC200 (reference)',G['fc_cc']); test('Mean FC, Power 272',G['fc_pp'])
test('Global efficiency, CC200',G['ge_cc']); test('Clustering coefficient, CC200',G['cl_cc'])
test('Global efficiency, Power 272',G['ge_pp']); test('Clustering coefficient, Power 272',G['cl_pp'])
test('Modularity (Power networks)',G['Q_pp']); test('System segregation (Power networks)',G['seg_pp'])
# ---------- HRF parameters
H=sio.loadmat(R+'Kirby_data/_FINAL/HRF_parameters_all_pp272.mat')
for k,lab in [('RH_pp272','HRF response height'),('TTP_pp272','HRF time to peak'),('FWHM_pp272','HRF width (FWHM)')]:
    a=H[k].astype(float)[:,keep]; print(k,'range %.3f-%.3f'%(np.nanmin(a),np.nanmax(a)),'nan',np.isnan(a).sum(),'zeros',(a==0).sum(),'session-mean range %.3f-%.3f'%(np.nanmean(a,0).min(),np.nanmean(a,0).max()))
    test(lab,np.nanmean(a,0))
# ---------- directed connectivity: network-level VAR(1) Granger causality
nets=np.unique(net); gcm=[]; GCall=[]
for s in range(n):
    X=np.column_stack([ts_pp[:,net==k,s].mean(1) for k in nets]); X=(X-X.mean(0))/X.std(0); Y=X[1:]; Zl=np.column_stack([np.ones(len(Y)),X[:-1]])
    vf=((Y-Zl@np.linalg.lstsq(Zl,Y,rcond=None)[0])**2).mean(0); gc=np.zeros((len(nets),len(nets)))
    for j in range(len(nets)):
        Zr=np.delete(Zl,j+1,axis=1); vr=((Y-Zr@np.linalg.lstsq(Zr,Y,rcond=None)[0])**2).mean(0); gc[j]=np.log(vr/vf)
    off=~np.eye(len(nets),dtype=bool); gcm.append(gc[off].mean()); GCall.append(gc[off])
test('Directed connectivity (mean network Granger causality)',gcm)
# ---------- amplitude measures from the lab A424 BOLD series
fs=sorted(glob.glob('/mnt/user-data/outputs/Kirby_MNI_denoised_4D/Kirby_A424_timeseries_gm10000_*.npz')); zz=[np.load(f) for f in fs]
dts=np.concatenate([z['dates'] for z in zz]); A=np.concatenate([z['timeseries'] for z in zz])
assert (pd.to_datetime(dts).values==mot.date.values).all(); A=A[keep]; A=A-A.mean(1,keepdims=True)
fr=np.fft.rfftfreq(200,2.0); amp=np.abs(np.fft.rfft(A,axis=1)); lo=(fr>=0.01)&(fr<=0.1); al=(fr>=0.01)
alff=amp[:,lo].mean(1); falff=amp[:,lo].sum(1)/amp[:,al].sum(1); ok=np.ones(424,bool); ok[[92,404]]=False
test('BOLD fluctuation amplitude (ALFF), A424 mean',alff[:,ok].mean(1)); test('fALFF, A424 mean',falff[:,ok].mean(1))
rel=np.log(alff[:,ok]/np.median(alff[:,ok],1,keepdims=True)); relz=(rel-rel.mean(0))/rel.std(0); U,sv,Vt=np.linalg.svd(relz,full_matrices=False)
print('regional amplitude pattern PCA variance explained (first 3):',np.round(sv[:3]**2/(sv**2).sum(),3))
for i in range(3): test(f'Regional ALFF pattern, PC{i+1}',U[:,i]*sv[i],'pattern')
frz=(falff[:,ok]-falff[:,ok].mean(0))/falff[:,ok].std(0); U2,sv2,_=np.linalg.svd(frz-frz.mean(1,keepdims=True),full_matrices=False)
for i in range(2): test(f'Regional fALFF pattern, PC{i+1}',U2[:,i]*sv2[i],'pattern')
T=pd.DataFrame(rows)
def bh(p):
    p=np.asarray(p); o=np.argsort(p); q=np.empty_like(p); q[o]=np.minimum.accumulate((p[o]*len(p)/np.arange(1,len(p)+1))[::-1])[::-1]; return q
T['q_param']=bh(T.p.values); T['q_shift']=bh(T.p_shift.values)
pd.set_option('display.width',260); pd.set_option('display.max_columns',20); pd.set_option('display.float_format',lambda x:'%.3f'%x)
print(T.to_string(index=False)); T.to_csv('kirby_other_measures_annual_screen.csv',index=False)
np.save(os.environ['CS_WORKDIR']+'/.cache/kirby_measures.npy',np.array([G['fc_cc'],G['fc_pp']])) if os.path.isdir(os.environ.get('CS_WORKDIR','')+'/.cache') else None

# %% [Python] Inspect the SIMON session table, time-series cells and confound files before testing replication
ph=pd.read_excel(R+'SIMON_data/SIMON_pheno_final_oct2020.xlsx'); ph['Acq_date']=pd.to_datetime(ph['Acq_date'])
print(ph[['Run','Acq_date','Session','TR','manufacturer','man_model_name','Location (Canada and abroad)','No. of timepoints','Notes']].to_string())
st1=sio.loadmat(R+'SIMON_data/ts_pp272_all_study1.mat')['ts_pp272_all_study1']; print([st1[i,0].shape for i in range(51)][:12])
print('n timepoints match pheno:', all(st1[i,0].shape[0]==ph['No. of timepoints'].iloc[i] for i in range(51)))
folders=sorted(os.listdir(R+'SIMON_data/data')); print(len(folders),folders)
c=pd.read_csv(glob.glob(R+'SIMON_data/data/ses-013/*.tsv')[0],sep='\t'); print(c.shape,c.columns.tolist()[:20]); print(c['FD'].describe())
print(ph.manufacturer.value_counts().to_dict(), ph['man_model_name'].value_counts().to_dict()); print(ph.Acq_date.dt.month.value_counts().sort_index().to_dict()); print(ph.Acq_date.min(),ph.Acq_date.max())

# %% [Python] SIMON replication test of mean connectivity, global efficiency and HRF parameters
import re
Hs=sio.loadmat(R+'SIMON_data/HRF_parameters_all_pp272.mat'); assert Hs['TTP_pp272'].shape[1]==len(folders)
rowsS=[]; fd=[]; hrf={k:[] for k in ['RH_pp272','TTP_pp272','FWHM_pp272']}; nrun=[]
for s in ph['Session']:
    ids=re.findall(r'\d{3}',s); fl=[f for f in folders if f[4:7] in ids]; nrun.append(len(fl))
    fr_=[pd.read_csv(glob.glob(R+f'SIMON_data/data/{f}/*.tsv')[0],sep='\t')['FD'].values[:-1] for f in fl]; fd.append(np.concatenate(fr_).mean())
    ix=[folders.index(f) for f in fl]
    for k in hrf: hrf[k].append(np.nanmean(Hs[k][:,ix]))
fd=np.array(fd); ns=len(ph); print('runs per day',np.bincount(nrun),' mean FD range %.3f-%.3f'%(fd.min(),fd.max()))
tS=(ph.Acq_date-ph.Acq_date.min()).dt.days.values/365.25; doyS=ph.Acq_date.dt.dayofyear.values
man=ph.manufacturer.values; T_=ph['No. of timepoints'].values.astype(float); TRs=ph['TR'].values/1000.
NS=np.column_stack([np.ones(ns),tS-tS.mean(),z_(fd),(man=='Philips').astype(float),(man=='GE').astype(float),z_(np.log(T_))])
SS=np.column_stack([np.sin(2*np.pi*doyS/365.25),np.cos(2*np.pi*doyS/365.25)])
print('design rank',np.linalg.matrix_rank(np.column_stack([NS,SS])),'of',NS.shape[1]+2,'; variance of sin/cos explained by covariates: %.2f, %.2f'%tuple(1-((SS-NS@np.linalg.lstsq(NS,SS,rcond=None)[0])**2).sum(0)/((SS-SS.mean(0))**2).sum(0)))
fcS=[];geS=[];clS=[]
for i in range(ns):
    X=st1[i,0]; Rp=np.corrcoef(X.T); fcS.append(np.arctanh(np.clip(Rp,-0.999999,0.999999))[iu(272)].mean()); g=[graph(Rp,d) for d in dens]; geS.append(np.mean([x[0] for x in g])); clS.append(np.mean([x[1] for x in g]))
def testS(name,v):
    v=np.asarray(v,float); F,df,ab=F2(v,NS,SS); p=st.f.sf(F,2,df); Fn=np.array([F2(v,NS,np.roll(SS,k,axis=0))[0] for k in range(1,ns)])
    pk=(np.arctan2(ab[0],ab[1])*365.25/(2*np.pi))%365.25
    rowsS.append(dict(measure=name,r_meanFD=np.corrcoef(v,fd)[0,1],F=F,df=df,p=p,p_shift=(1+(Fn>=F).sum())/ns,amp_over_sd=np.hypot(*ab)/v.std(ddof=1),peak=d2s(pk),eta2=F*2/(F*2+df)))
testS('Mean FC, Power 272',fcS); testS('Global efficiency, Power 272',geS); testS('Clustering coefficient, Power 272',clS)
testS('HRF time to peak',hrf['TTP_pp272']); testS('HRF response height',hrf['RH_pp272']); testS('HRF width (FWHM)',hrf['FWHM_pp272']); testS('Mean FD (motion)',fd) if False else None
# motion rhythm in SIMON (covariates without FD)
Fm,dfm,abm=F2(fd,np.delete(NS,2,axis=1),SS); print('SIMON mean FD annual: F(2,%d)=%.2f p=%.3f peak %s'%(dfm,Fm,st.f.sf(Fm,2,dfm),d2s((np.arctan2(abm[0],abm[1])*365.25/(2*np.pi))%365.25)))
TS_=pd.DataFrame(rowsS); print(TS_.to_string(index=False)); TS_.to_csv('simon_replication_screen.csv',index=False)
# power of this replication for an effect the size seen in Kirby global efficiency (eta2 about 0.05-0.10)
for e in [0.023,0.05,0.098]:
    df=ns-NS.shape[1]-2; lam=e/(1-e)*(df+2+1); print('power at eta2=%.3f: %.2f'%(e,st.ncf.sf(st.f.isf(0.05,2,df),2,df,lam)))

# %% [Python] SIMON replication test, handling regions with no signal in some sessions
rowsS=[]; fcS=[];geS=[];clS=[];nbad=[]
for i in range(ns):
    X=st1[i,0]; good=np.isfinite(X).all(0)&(X.std(0)>0); nbad.append((~good).sum()); Rp=np.zeros((272,272)); Rp[np.ix_(good,good)]=np.corrcoef(X[:,good].T)
    zz_=np.arctanh(np.clip(Rp[np.ix_(good,good)],-0.999999,0.999999)); fcS.append(zz_[np.triu_indices(good.sum(),1)].mean()); g=[graph(Rp,d) for d in dens]; geS.append(np.mean([x[0] for x in g])); clS.append(np.mean([x[1] for x in g]))
nbad=np.array(nbad); print('sessions with empty regions:',(nbad>0).sum(),'max empty regions',nbad.max(), 'by manufacturer', pd.Series(nbad).groupby(man).mean().round(1).to_dict())
for k in hrf: print(k,'nan',np.isnan(hrf[k]).sum(),'range %.3f-%.3f'%(np.nanmin(hrf[k]),np.nanmax(hrf[k])))
NS2=np.column_stack([NS,z_(nbad.astype(float))]) if nbad.std()>0 else NS
def testS(name,v,Nn=NS2):
    v=np.asarray(v,float); F,df,ab=F2(v,Nn,SS); p=st.f.sf(F,2,df); Fn=np.array([F2(v,Nn,np.roll(SS,k,axis=0))[0] for k in range(1,ns)])
    pk=(np.arctan2(ab[0],ab[1])*365.25/(2*np.pi))%365.25
    rowsS.append(dict(measure=name,r_meanFD=np.corrcoef(v,fd)[0,1],F=F,df=df,p=p,p_shift=(1+(Fn>=F).sum())/ns,amp_over_sd=np.hypot(*ab)/v.std(ddof=1),peak=d2s(pk),eta2=F*2/(F*2+df)))
testS('Mean FC, Power 272',fcS); testS('Global efficiency, Power 272',geS); testS('Clustering coefficient, Power 272',clS)
testS('HRF time to peak',hrf['TTP_pp272']); testS('HRF response height',hrf['RH_pp272']); testS('HRF width (FWHM)',hrf['FWHM_pp272'])
Fm,dfm,abm=F2(fd,np.delete(NS,2,axis=1),SS); print('SIMON mean FD annual: F(2,%d)=%.2f p=%.3f peak %s'%(dfm,Fm,st.f.sf(Fm,2,dfm),d2s((np.arctan2(abm[0],abm[1])*365.25/(2*np.pi))%365.25)))
TS_=pd.DataFrame(rowsS); print(TS_.to_string(index=False)); TS_.to_csv('simon_replication_screen.csv',index=False)
df=ns-NS2.shape[1]-2
for e in [0.023,0.05,0.098]:
    lam=e/(1-e)*(df+3); print('power at eta2=%.3f: %.2f'%(e,st.ncf.sf(st.f.isf(0.05,2,df),2,df,lam)))
# HRF TTP depends on TR/scanner? variance explained by manufacturer
for nm,v in [('TTP',hrf['TTP_pp272']),('GE',geS),('FC',fcS)]:
    v=np.asarray(v); print(nm,'by manufacturer',pd.Series(v).groupby(man).mean().round(4).to_dict(),' r with TR %.2f'%np.corrcoef(v,TRs)[0,1])

# %% [Python] Per-year consistency of the two candidate measures, and remaining DOI checks
import time
yr=m.date.dt.year.values; Hk=sio.loadmat(R+'Kirby_data/_FINAL/HRF_parameters_all_pp272.mat'); ttp=np.nanmean(Hk['TTP_pp272'].astype(float)[:,keep],0)
for nm,v in [('Global efficiency CC200',np.array(G['ge_cc'])),('Global efficiency Power272',np.array(G['ge_pp'])),('HRF time to peak',ttp)]:
    out=[]
    for y in [2010,2011,2012]:
        ix=yr==y; Ny=np.column_stack([np.ones(ix.sum()),N[ix][:,3],N[ix][:,5]]); F,df,ab=F2(v[ix],Ny,S[ix]); out.append('%d: F(2,%d)=%.2f p=%.3f peak %s'%(y,df,F,st.f.sf(F,2,df),d2s((np.arctan2(ab[0],ab[1])*365.25/(2*np.pi))%365.25)))
    F0,df0,ab0=F2(v,Nnomot,S); print(nm,'|',' ; '.join(out),'| without motion covariates: F=%.2f p=%.4f'%(F0,st.f.sf(F0,2,df0)))
# density-specific global efficiency, CC200
for d in dens:
    ge=np.array([graph(np.corrcoef(ts_cc[:,:,s].T),d)[0] for s in range(n)]); F,df,ab=F2(ge,N,S); print('GE CC200 density %.2f: F=%.2f p=%.4f peak %s r_FD=%.2f'%(d,F,st.f.sf(F,2,df),d2s((np.arctan2(ab[0],ab[1])*365.25/(2*np.pi))%365.25),np.corrcoef(ge,m['Mean FD'])[0,1]))
time.sleep(20); f2={}
for k in ['Yan2013a','Yan2013b','Satterthwaite2012']:
    try:
        r=crossref_lookup(refs[k]); f2[k]=r; print(k,'|',r and (r['doi'],r['title'][:90],r['authors'],r['year'],round(r['score'],1)))
    except Exception as e: print(k,'ERR',str(e)[:120])
    time.sleep(3)
if f2:
    V2=verify_dois([r['doi'] for r in f2.values() if r])
    for k,v in V2.items(): print(k,v.get('ok'),v.get('year'),(v.get('title') or '')[:70],'| retracted',v.get('retracted'),'| notices',v.get('other_notices'),'|',v.get('error'))

# %% [Bash] Compare the published acquisition dates with the released session dates
r'''
python3 - <<'EOF'
import re,datetime,csv
t=open('/tmp/claude-0/-home-claude/c440600a-b326-55e1-b576-52a0682283df/scratchpad/lit/6e09d88d-S1_Table.txt').read()
year=None; un=[]; mk=[]
for line in t.splitlines():
    m=re.match(r'\s*(20\d\d)\s*$',line)
    if m: year=int(m.group(1)); continue
    for mon,d,flag in re.findall(r'([A-Z][a-z]{2})\s*-\s*(\d{1,2})(\^\(¶\))?',line):
        dt=datetime.datetime.strptime(f'{year} {mon} {d}','%Y %b %d').date()
        (mk if flag else un).append(dt)
print(len(un),'scan dates,',len(mk),'missing weeks, total',len(un)+len(mk))
rel=[datetime.datetime.strptime(r['Date'],'%d-%m-%Y').date() for r in csv.DictReader(open('/tmp/claude-0/-home-claude/c440600a-b326-55e1-b576-52a0682283df/scratchpad/mail/motion.csv'))]
print('in S1 not in release:',sorted(set(un)-set(rel))); print('in release not in S1:',sorted(set(rel)-set(un)))
EOF
'''

# %% [Python] Global efficiency: SIMON in both atlases, pooled Kirby+SIMON test, scanner-baseline covariates, and state-by-season check
import numpy as np, pandas as pd, scipy.io as sio, scipy.stats as st, glob, os, re
from scipy.sparse.csgraph import shortest_path
R='/mnt/user-data/uploads/Ranga/Other_projects/Poldrack_fMRI_studies/'
CACHE=os.environ['CS_WORKDIR']+'/.cache/'; os.makedirs(CACHE,exist_ok=True)
z_=lambda v:(v-v.mean())/v.std()
d2s=lambda pk:(pd.Timestamp("2011-01-01")+pd.Timedelta(days=float(pk)-1)).strftime("%d %b")
iu=lambda k:np.triu_indices(k,1)
def F2(y,Nn,Sx):
    X=np.column_stack([Nn,Sx]); r0=y-Nn@np.linalg.lstsq(Nn,y,rcond=None)[0]; b=np.linalg.lstsq(X,y,rcond=None)[0]; r1=y-X@b; df=len(y)-np.linalg.matrix_rank(X)
    return ((r0@r0-r1@r1)/Sx.shape[1])/((r1@r1)/df),df,b[-Sx.shape[1]:]
def GE(Rm,dens=(0.05,0.10,0.15,0.20)):
    k=Rm.shape[0]; W=Rm.copy(); np.fill_diagonal(W,-np.inf); w=np.sort(W[iu(k)])[::-1]; out=[]
    for d in dens:
        A=(W>=w[int(d*w.size)-1]).astype(float); D=shortest_path(A,unweighted=True)
        with np.errstate(divide='ignore'): inv=1/D
        inv[~np.isfinite(inv)]=0; np.fill_diagonal(inv,0); out.append(inv.sum()/(k*(k-1)))
    return np.mean(out)
def rep(name,v,Nn,Sx,nshift=True):
    v=np.asarray(v,float); F,df,ab=F2(v,Nn,Sx); p=st.f.sf(F,2,df); n_=len(v)
    ps=(1+sum(F2(v,Nn,np.roll(Sx,k,axis=0))[0]>=F for k in range(1,n_)))/n_ if nshift else np.nan
    pk=(np.arctan2(ab[0],ab[1])*365.25/(2*np.pi))%365.25
    print(f'{name}: F(2,{df})={F:.2f} p={p:.4f} shift p={ps:.3f} peak {d2s(pk)} eta2={F*2/(F*2+df):.3f}'); return F,df,p
# ================= KIRBY
mot=pd.read_csv('/tmp/claude-0/-home-claude/c440600a-b326-55e1-b576-52a0682283df/scratchpad/mail/motion.csv'); mot['date']=pd.to_datetime(mot['Date'],format='%d-%m-%Y'); keep=(mot['Mean FD']<=0.5).values
m=mot[keep].reset_index(drop=True); n=len(m); t=(m.date-m.date.min()).dt.days.values/365.25; tc=t-t.mean(); doy=m.date.dt.dayofyear.values; dow=m.date.dt.dayofweek.values
N=np.column_stack([np.ones(n),tc,tc**2-(tc**2).mean(),z_(m['Mean FD'].values),z_(m['Max FD'].values),z_(m['DVARS_BET'].values)]+[(dow==k).astype(float) for k in sorted(set(dow))[1:]])
S=np.column_stack([np.sin(2*np.pi*doy/365.25),np.cos(2*np.pi*doy/365.25)])
ts_cc=sio.loadmat(R+'Kirby_data/_FINAL/ROI time series data/ts_cc200_all.mat')['ts_cc200_all'][:,:,keep]
ts_pp=sio.loadmat(R+'Kirby_data/_FINAL/ROI time series data/ts_pp272_all.mat')['ts_pp272_all'][:,:,keep]
Rc=[np.corrcoef(ts_cc[:,:,s].T) for s in range(n)]; Rp=[np.corrcoef(ts_pp[:,:,s].T) for s in range(n)]
ge_cc=np.array([GE(r) for r in Rc]); ge_pp=np.array([GE(r) for r in Rp]); fc_cc=np.array([np.arctanh(r[iu(190)]).mean() for r in Rc])
print('--- Kirby reference'); rep('GE CC200',ge_cc,N,S); rep('GE Power272',ge_pp,N,S)
# check 1: scanner/signal-quality covariates
q=pd.read_csv('/mnt/user-data/outputs/Kirby_MNI_denoised_4D/kirby_dwufunc_qc_table.csv'); q['date']=pd.to_datetime(q['date'].astype(str)); q=q.set_index('date').loc[m.date]
tsnr=q['median_voxel_tSNR'].values; gm=q['grand_mean_in_mask'].values; iqr=q['A424_median_parcel_IQR_gm10000'].values
for nm,v in [('tSNR',tsnr),('grand mean intensity',gm)]:
    F,df,ab=F2(v,N[:,:3],S); print(f'annual rhythm of {nm}: F(2,{df})={F:.2f} p={st.f.sf(F,2,df):.4f} peak {d2s((np.arctan2(ab[0],ab[1])*365.25/(2*np.pi))%365.25)}; r with GE CC200 {np.corrcoef(v,ge_cc)[0,1]:.2f}, with time {np.corrcoef(v,tc)[0,1]:.2f}')
print('--- check 1: add tSNR, grand-mean intensity and signal amplitude as covariates')
N1=np.column_stack([N,z_(tsnr),z_(gm),z_(iqr)]); rep('GE CC200 + scanner covariates',ge_cc,N1,S); rep('GE Power272 + scanner covariates',ge_pp,N1,S)
N2=np.column_stack([N1,z_(fc_cc)]); rep('GE CC200 + scanner covariates + mean FC',ge_cc,N2,S)
# check 2: two connectivity states (as in Shine 2016, by similarity of session connectivity matrices)
V=np.array([np.arctanh(r[iu(190)]) for r in Rc]); Sim=np.corrcoef(V)
try:
    from sklearn.cluster import AffinityPropagation, KMeans
    ap=AffinityPropagation(affinity='precomputed',random_state=0).fit(Sim); print('affinity propagation clusters:',len(set(ap.labels_)),np.bincount(ap.labels_))
    lab=KMeans(2,n_init=20,random_state=0).fit(V-V.mean(0)).labels_; how='k-means, 2 clusters'
except Exception as e:
    w,U=np.linalg.eigh(Sim-Sim.mean(0)-Sim.mean(1)[:,None]+Sim.mean()); lab=(U[:,-1]>0).astype(int); how='sign of first eigenvector of session similarity ('+type(e).__name__+')'
if ge_cc[lab==1].mean()<ge_cc[lab==0].mean(): lab=1-lab
print('--- check 2: states by',how,'sizes',np.bincount(lab),'| GE in state 0 / 1: %.4f / %.4f, t-test p=%.4f'%(ge_cc[lab==0].mean(),ge_cc[lab==1].mean(),st.ttest_ind(ge_cc[lab==0],ge_cc[lab==1]).pvalue),'| mean FD %.3f / %.3f'%(m['Mean FD'][lab==0].mean(),m['Mean FD'][lab==1].mean()))
mon=m.date.dt.month.values; print('share of sessions in the high-efficiency state by month:',{int(k):round(float(lab[mon==k].mean()),2) for k in range(1,13)})
rep('state membership (0/1) annual rhythm',lab.astype(float),N,S)
half=np.isin(mon,[8,9,10,11,12,1]); tab=pd.crosstab(half,lab); print('Aug-Jan vs Feb-Jul by state:',tab.values.tolist(),'chi2 p=%.4f'%st.chi2_contingency(tab)[1])
np.savez(CACHE+'kirby_ge.npz',ge_cc=ge_cc,ge_pp=ge_pp,fc_cc=fc_cc,lab=lab)
# ================= SIMON
ph=pd.read_excel(R+'SIMON_data/SIMON_pheno_final_oct2020.xlsx'); ph['Acq_date']=pd.to_datetime(ph['Acq_date']); ns=len(ph); folders=sorted(os.listdir(R+'SIMON_data/data'))
fd=np.array([np.concatenate([pd.read_csv(glob.glob(R+f'SIMON_data/data/{f}/*.tsv')[0],sep='\t')['FD'].values[:-1] for f in folders if f[4:7] in re.findall(r'\d{3}',s)]).mean() for s in ph['Session']])
def simon_ge(path,key,k):
    C=sio.loadmat(path)[key]; assert C.shape[0]==ns; g=[];bad=[]
    for i in range(ns):
        X=C[i,0]; good=np.isfinite(X).all(0)&(X.std(0)>0); Rm=np.zeros((k,k)); Rm[np.ix_(good,good)]=np.corrcoef(X[:,good].T); g.append(GE(Rm)); bad.append((~good).sum())
    return np.array(g),np.array(bad,float)
gs_pp,bad_pp=simon_ge(R+'SIMON_data/ts_pp272_all_study1.mat','ts_pp272_all_study1',272)
gs_cc,bad_cc=simon_ge(R+'SIMON_data/_FINAL/ROI time series data/ts_cc200_all_study1.mat','ts_cc200_all_study1',190)
tS=(ph.Acq_date-ph.Acq_date.min()).dt.days.values/365.25; doyS=ph.Acq_date.dt.dayofyear.values; man=ph.manufacturer.values; T_=ph['No. of timepoints'].values.astype(float)
SS=np.column_stack([np.sin(2*np.pi*doyS/365.25),np.cos(2*np.pi*doyS/365.25)])
def NSf(bad): return np.column_stack([np.ones(ns),tS-tS.mean(),z_(fd),(man=='Philips').astype(float),(man=='GE').astype(float),z_(np.log(T_))]+([z_(bad)] if bad.std()>0 else []))
print('--- SIMON (51 days), vendor covariates'); rep('GE CC200',gs_cc,NSf(bad_cc),SS); rep('GE Power272',gs_pp,NSf(bad_pp),SS)
mod=ph['man_model_name'].values; multi=[k for k,c in pd.Series(mod).value_counts().items() if c>=2]; Dm=np.column_stack([(mod==k).astype(float) for k in pd.unique(mod)])
print('--- SIMON, scanner model as fixed effect (13 models; single-session models carry no information)'); Nm=np.column_stack([Dm,tS-tS.mean(),z_(fd),z_(np.log(T_))]); rep('GE CC200',gs_cc,Nm,SS,False); rep('GE Power272',gs_pp,Nm,SS,False)
# ================= pooled Kirby + SIMON, common annual term on standardised outcomes
def pooled(yk,ys,Nk,Nsim,label):
    y=np.concatenate([z_(yk),z_(ys)]); Nn=np.zeros((n+ns,Nk.shape[1]+Nsim.shape[1])); Nn[:n,:Nk.shape[1]]=Nk; Nn[n:,Nk.shape[1]:]=Nsim; Sx=np.vstack([S,SS])
    F,df,ab=F2(y,Nn,Sx); print(f'pooled {label}: F(2,{df})={F:.2f} p={st.f.sf(F,2,df):.4f} peak {d2s((np.arctan2(ab[0],ab[1])*365.25/(2*np.pi))%365.25)}')
    Sx4=np.zeros((n+ns,4)); Sx4[:n,:2]=S; Sx4[n:,2:]=SS; X0=np.column_stack([Nn,Sx]); X1=np.column_stack([Nn,Sx4]); r0=y-X0@np.linalg.lstsq(X0,y,rcond=None)[0]; r1=y-X1@np.linalg.lstsq(X1,y,rcond=None)[0]; df1=len(y)-np.linalg.matrix_rank(X1)
    Fh=((r0@r0-r1@r1)/2)/((r1@r1)/df1); print(f'   test that the two datasets differ in amplitude/phase: F(2,{df1})={Fh:.2f} p={st.f.sf(Fh,2,df1):.3f}')
print('--- pooled'); pooled(ge_cc,gs_cc,N,NSf(bad_cc),'GE CC200'); pooled(ge_pp,gs_pp,N,NSf(bad_pp),'GE Power272')

