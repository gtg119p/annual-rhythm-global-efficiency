# Original analysis cells, copied verbatim from the analysis notebook, in the order they were run.
# They ran in one persistent Python session: later cells use variables set by earlier cells,
# and paths are those of the original analysis machine. "[Bash]" cells were shell commands.

# %% [Bash] Summarise the MyConnectome folder listing
r'''
cd /root/.claude/projects/-home-claude/c440600a-b326-55e1-b576-52a0682283df/tool-results/; python3 - <<'EOF'
import json,collections
d=json.load(open('mcp-remote-devices-device_list_dir-1796772294028-lhrji2.txt'))
E=d['entries']; print(len(E), d.get('truncated'))
dirs=[e['name'] for e in E if e['type']=='dir']
print('\n'.join(dirs[:80]))
files=[e for e in E if e['type']=='file']
ext=collections.Counter(f['name'].rsplit('.',1)[-1] for f in files); print(ext.most_common(15))
for f in files:
    n=f['name']
    if '/' not in n.replace('\\','/').strip('/') or n.count('/')+n.count('\\')<=1 or n.endswith(('.mat','.csv','.xlsx','.txt')) and 'sub' not in n.lower():
        print(n, f.get('size'))
EOF
'''

# %% [Bash] List other file types in the MyConnectome folder
r'''
cd /root/.claude/projects/-home-claude/c440600a-b326-55e1-b576-52a0682283df/tool-results/; python3 - <<'EOF'
import json,collections
E=json.load(open('mcp-remote-devices-device_list_dir-1796772294028-lhrji2.txt'))['entries']
gz=[e['name'] for e in E if e['name'].endswith('.gz')]
print(collections.Counter(g.split('/')[-1].split('ses-')[0]+'*'+g.split('_',2)[-1] if 'ses-' in g else g for g in gz).most_common(10))
print(gz[:8])
print([e['name'] for e in E if e['name'].endswith(('.txt','.xlsx','.pdf','.png','.nii','.m'))])
EOF
'''

# %% [Python] Inspect MyConnectome dates, tracking data and ROI time-series files
import pandas as pd, numpy as np, scipy.io as sio, os
B='/mnt/user-data/uploads/Ranga/Other_projects/Poldrack_fMRI_studies/'
for f in ['Dates of Poldrack Scan/Dates_of_Scan.xlsx','Poldrack_MyConnectome_Data/Dates_of_Scan.xlsx','Poldrack_MyConnectome_Data/Data_Table.xlsx']:
    x=pd.read_excel(B+f,sheet_name=None,header=None)
    for k,v in x.items(): print('==',f,k,v.shape); print(v.head(6).to_string()[:1500])
for f in ['trackingdata_goodscans.txt','trackingdata.txt']:
    t=pd.read_csv(B+'Poldrack_MyConnectome_Data/'+f,sep='\t'); print('==',f,t.shape); print(t.columns.tolist()[:60]); print(t.head(3).to_string()[:800])
for f in ['ts_cc200_all.mat','ts_pp272_all.mat']:
    M=sio.loadmat(B+'01_preprocessed_data_and_ROItimeseries/scripts/timeseries_extract/'+f)
    print(f,{k:(np.shape(v),getattr(v,'dtype',None)) for k,v in M.items() if not k.startswith('__')})

# %% [Python] Match MyConnectome sessions to dates and look for motion columns
T=pd.read_csv(B+'Poldrack_MyConnectome_Data/trackingdata_goodscans.txt',sep='\t')
print(T.columns.tolist()[60:])
print(T[['subcode','date','day_of_week']].to_string())

# %% [Python] Global efficiency annual rhythm in MyConnectome, fixed-phase test from Kirby, and pooled Kirby + SIMON + MyConnectome
import numpy as np, pandas as pd, scipy.io as sio, scipy.stats as st, os
exec(open('/mnt/user-data/outputs/GE_package/ge_annual_rhythm.py').read().split("if __name__")[0])
B='/mnt/user-data/uploads/Ranga/Other_projects/Poldrack_fMRI_studies/'
T=pd.read_csv(B+'Poldrack_MyConnectome_Data/trackingdata_goodscans.txt',sep='\t')
dates=pd.to_datetime(T['date']).reset_index(drop=True); n=len(dates)
TS={a:sio.loadmat(B+'01_preprocessed_data_and_ROItimeseries/scripts/timeseries_extract/'+f)[k] for a,f,k in
    [('CC200','ts_cc200_all.mat','ts_cc200_all'),('Power272','ts_pp272_all.mat','ts_pp272_all')]}
def dvars(ts):  # ROI-based DVARS: RMS over regions of the frame-to-frame change, on z-scored regions
    ts=np.asarray(ts,float); g=np.isfinite(ts).all(0)&(ts.std(0)>0); x=(ts[:,g]-ts[:,g].mean(0))/ts[:,g].std(0)
    return float(np.sqrt((np.diff(x,axis=0)**2).mean(1)).mean())
tab=pd.DataFrame({'session':T['subcode'],'date':dates.dt.strftime('%Y-%m-%d')})
for a,X in TS.items():
    g=[global_efficiency(X[:,:,s]) for s in range(n)]
    tab['GE_'+a]=[x[0] for x in g]; tab['empty_'+a]=[x[1] for x in g]; tab['DVARS_roi_'+a]=[dvars(X[:,:,s]) for s in range(n)]
print(tab.describe().round(4).to_string())
# --- validate the ROI-DVARS motion proxy in Kirby (CC200) ---
KT='/mnt/user-data/uploads/Ranga/Other_projects/Poldrack_fMRI_studies/Kirby_data/_FINAL/ROI time series data/ts_cc200_all.mat'
mot=pd.read_csv('/mnt/user-data/outputs/GE_package/motion.csv')
Xk=sio.loadmat(KT)['ts_cc200_all']; dk_=np.array([dvars(Xk[:,:,s]) for s in range(Xk.shape[2])])
print('Kirby: ROI-DVARS vs mean FD r=%.2f, vs DVARS_BET r=%.2f'%(np.corrcoef(dk_,mot['Mean FD'])[0,1],np.corrcoef(dk_,mot['DVARS_BET'])[0,1]))
GEk=pd.read_csv('/mnt/user-data/outputs/GE_package/ge_per_session_kirby.csv')
keepk=(mot['Mean FD']<=0.5).values
print('Kirby: GE CC200 vs ROI-DVARS r=%.2f, vs mean FD r=%.2f'%(np.corrcoef(GEk.GE_CC200,dk_[keepk])[0,1],np.corrcoef(GEk.GE_CC200,mot['Mean FD'][keepk])[0,1]))
# --- MyConnectome cosinor ---
t=(dates-dates.min()).dt.days.values/365.25; tc=t-t.mean(); doy=dates.dt.dayofyear.values
dow=dates.dt.dayofweek.values; print('weekday counts',np.bincount(dow,minlength=7))
rows=[]
peakK={'CC200':pd.Timestamp('2011-11-07').dayofyear,'Power272':None}
for a in TS:
    y=tab['GE_'+a].values; dv=z(tab['DVARS_roi_'+a])
    Nfull=np.column_stack([np.ones(n),tc,dv]+[(dow==k).astype(float) for k in sorted(set(dow))[1:]])
    for lab,N in [('time + DVARS proxy + weekday',Nfull),('time + weekday (no motion proxy)',np.delete(Nfull,2,1)),('time only',Nfull[:,:2])]:
        rows.append(dict(dataset='MyConnectome',atlas=a,model=lab,n=n,**cosinor(y,N,doy,shift_null=(lab.startswith('time + DVARS')))))
    print(a,'GE vs DVARS proxy r=%.2f'%np.corrcoef(y,tab['DVARS_roi_'+a])[0,1])
tab.to_csv('ge_per_session_myconnectome.csv',index=False)
R=pd.DataFrame(rows); print(R.round(4).to_string(index=False))

# %% [Python] Fixed-phase test against Kirby's peak, outlier check, and pooled three-dataset cosinor
from scipy import stats as st
out=[]
for a in TS:
    y=tab['GE_'+a].values; dv=z(tab['DVARS_roi_'+a])
    N=np.column_stack([np.ones(n),tc]+[(dow==k).astype(float) for k in sorted(set(dow))[1:]])
    zr=np.abs(st.zscore(y)); print(a,'sessions with |z|>3:',tab.loc[zr>3,['session','date','GE_'+a]].values.tolist())
    for lab,idx in [('all',np.ones(n,bool)),('|z|<=3',zr<=3)]:
        r=y[idx]-N[idx]@np.linalg.lstsq(N[idx],y[idx],rcond=None)[0]
        for pk_lab,pk in [('Kirby peak 7 Nov',pd.Timestamp('2011-11-07').dayofyear),('pooled Kirby+SIMON peak 28 Oct',pd.Timestamp('2011-10-28').dayofyear)]:
            c=np.cos(2*np.pi*(doy[idx]-pk)/365.25); c=c-N[idx]@np.linalg.lstsq(N[idx],c,rcond=None)[0]
            rr=np.corrcoef(r,c)[0,1]
            # one-sided shift null for the fixed-phase predictor
            nn=idx.sum(); null=np.array([np.corrcoef(r,np.roll(c,k))[0,1] for k in range(1,nn)])
            out.append(dict(atlas=a,sessions=lab,n=int(nn),phase=pk_lab,r=rr,p_one_sided=st.t.sf(rr*np.sqrt((nn-N.shape[1]-1)/(1-rr**2)),nn-N.shape[1]-1),shift_p=(1+(null>=rr).sum())/nn))
        if lab=='|z|<=3':
            rows.append(dict(dataset='MyConnectome',atlas=a,model='time + weekday, |z|<=3 sessions',n=int(idx.sum()),**cosinor(y[idx],N[idx],doy[idx])))
O=pd.DataFrame(out); print(O.round(3).to_string(index=False))
# pooled: Kirby + SIMON + MyConnectome, dataset-specific nuisance, one common annual term
kt=pd.read_csv('/mnt/user-data/outputs/GE_package/ge_per_session_kirby.csv'); m_=mot[keepk].reset_index(drop=True)
md=pd.to_datetime(m_['Date'],dayfirst=True); tk=(md-md.min()).dt.days.values/365.25; tk-=tk.mean(); dw=md.dt.dayofweek.values
NK=np.column_stack([np.ones(len(m_)),tk,tk**2-(tk**2).mean(),z(m_['Mean FD']),z(m_['Max FD']),z(m_['DVARS_BET'])]+[(dw==k).astype(float) for k in sorted(set(dw))[1:]])
sm_=pd.read_csv('/mnt/user-data/outputs/GE_package/ge_per_session_simon.csv'); sd=pd.to_datetime(sm_['date']); ts_=(sd-sd.min()).dt.days.values/365.25; ts_-=ts_.mean()
man=pd.get_dummies(sm_['manufacturer'],drop_first=True).values.astype(float)
def NSf(a): return np.column_stack([np.ones(len(sm_)),ts_,z(sm_['mean_FD']),man,z(np.log(sm_['volumes'])),sm_['empty_'+a].values])
for a in TS:
    yM=tab['GE_'+a].values; NM=np.column_stack([np.ones(n),tc]+[(dow==k).astype(float) for k in sorted(set(dow))[1:]])
    blocks=[(z(kt['GE_'+a]),NK,md.dt.dayofyear.values),(z(sm_['GE_'+a]),NSf(a),sd.dt.dayofyear.values),(z(yM),NM,doy)]
    y=np.concatenate([b[0] for b in blocks]); dd=np.concatenate([b[2] for b in blocks])
    N=np.zeros((len(y),sum(b[1].shape[1] for b in blocks))); r0=c0=0
    for b in blocks: N[r0:r0+len(b[0]),c0:c0+b[1].shape[1]]=b[1]; r0+=len(b[0]); c0+=b[1].shape[1]
    rows.append(dict(dataset='Kirby + SIMON + MyConnectome',atlas=a,model='dataset-specific nuisance, common annual term',n=len(y),**cosinor(y,N,dd)))
    S=np.column_stack([np.sin(2*np.pi*dd/365.25),np.cos(2*np.pi*dd/365.25)]); isM=np.r_[np.zeros(len(y)-n),np.ones(n)][:,None]
    F,df,_=_F(y,np.column_stack([N,S]),S*isM)
    rows.append(dict(dataset='Kirby + SIMON + MyConnectome',atlas=a,model='test: MyConnectome differs in amplitude/phase',n=len(y),F=F,df1=2,df2=df,p=st.f.sf(F,2,df)))
R=pd.DataFrame(rows); print(R.round(4).to_string(index=False))
R.to_csv('ge_annual_results_myconnectome.csv',index=False); O.to_csv('ge_myconnectome_fixed_phase_test.csv',index=False)

# %% [Python] Read the MyConnectome functional QA tables
import time; time.sleep(2)
Q=pd.read_csv(B+'Poldrack mri_s2/myconnectome_func_qa_goodsubs.csv'); print(Q.shape); print(Q.columns.tolist()); print(Q.head(4).to_string())
Qa=pd.read_csv(B+'Poldrack mri_s2/myconnectome_func_qa_allsubs.csv'); print(Qa.shape)

# %% [Python] Rerun MyConnectome cosinor and fixed-phase test with real mean FD and tSNR covariates
tab['mean_FD']=Q.func_mean_fd.values; tab['perc_FD']=Q.func_perc_fd.values; tab['tSNR']=Q.func_tsnr.values
print(tab[['mean_FD','perc_FD','tSNR']].describe().round(3).to_string())
print('outlier sessions:',tab.loc[tab.session.isin(['sub023','sub026']),['session','mean_FD','perc_FD','tSNR']].to_string())
for a in TS: print(a,'GE vs meanFD r=%.2f, vs tSNR r=%.2f'%(np.corrcoef(tab['GE_'+a],tab.mean_FD)[0,1],np.corrcoef(tab['GE_'+a],tab.tSNR)[0,1]))
print('mean FD annual cosinor (time+weekday):',{k:(round(v,3) if isinstance(v,float) else v) for k,v in cosinor(tab.mean_FD.values,np.column_stack([np.ones(n),tc]+[(dow==k).astype(float) for k in sorted(set(dow))[1:]]),doy,shift_null=False).items()})
rows2=[]; out2=[]
for a in TS:
    y=tab['GE_'+a].values
    N=np.column_stack([np.ones(n),tc,z(tab.mean_FD),z(tab.perc_FD),z(tab.tSNR)]+[(dow==k).astype(float) for k in sorted(set(dow))[1:]])
    zr=np.abs(st.zscore(y))
    for lab,idx in [('all 84',np.ones(n,bool)),('|z|<=3 (82)',zr<=3),('mean FD < median',tab.mean_FD.values<np.median(tab.mean_FD))]:
        rows2.append(dict(dataset='MyConnectome',atlas=a,model='time + mean FD + % FD + tSNR + weekday; '+lab,n=int(idx.sum()),**cosinor(y[idx],N[idx],doy[idx])))
        r=y[idx]-N[idx]@np.linalg.lstsq(N[idx],y[idx],rcond=None)[0]
        c=np.cos(2*np.pi*(doy[idx]-311)/365.25); c=c-N[idx]@np.linalg.lstsq(N[idx],c,rcond=None)[0]
        rr=np.corrcoef(r,c)[0,1]; nn=idx.sum(); null=np.array([np.corrcoef(r,np.roll(c,k))[0,1] for k in range(1,nn)])
        out2.append(dict(atlas=a,sessions=lab,n=int(nn),phase='Kirby peak 7 Nov',r=rr,shift_p_one_sided=(1+(null>=rr).sum())/nn))
R2=pd.DataFrame(rows2); O2=pd.DataFrame(out2)
print(R2.round(4).to_string(index=False)); print(O2.round(3).to_string(index=False))
# pooled with real motion for MyConnectome
for a in TS:
    NM=np.column_stack([np.ones(n),tc,z(tab.mean_FD),z(tab.perc_FD),z(tab.tSNR)]+[(dow==k).astype(float) for k in sorted(set(dow))[1:]])
    blocks=[(z(kt['GE_'+a]),NK,md.dt.dayofyear.values),(z(sm_['GE_'+a]),NSf(a),sd.dt.dayofyear.values),(z(tab['GE_'+a]),NM,doy)]
    y=np.concatenate([b[0] for b in blocks]); dd=np.concatenate([b[2] for b in blocks])
    N=np.zeros((len(y),sum(b[1].shape[1] for b in blocks))); r0=c0=0
    for b in blocks: N[r0:r0+len(b[0]),c0:c0+b[1].shape[1]]=b[1]; r0+=len(b[0]); c0+=b[1].shape[1]
    res=cosinor(y,N,dd,shift_null=False)
    S=np.column_stack([np.sin(2*np.pi*dd/365.25),np.cos(2*np.pi*dd/365.25)]); isM=np.r_[np.zeros(len(y)-n),np.ones(n)][:,None]
    F,df,_=_F(y,np.column_stack([N,S]),S*isM)
    rows2.append(dict(dataset='Kirby + SIMON + MyConnectome',atlas=a,model='dataset-specific nuisance (MyConnectome: FD, % FD, tSNR), common annual term',n=len(y),**res))
    rows2.append(dict(dataset='Kirby + SIMON + MyConnectome',atlas=a,model='test: MyConnectome differs in amplitude/phase',n=len(y),F=F,df1=2,df2=df,p=st.f.sf(F,2,df)))
    print(a,'pooled:',round(res['F'],2),'p=%.4f'%res['p'],res['peak'],'| MyConnectome differs: F=%.2f p=%.4f'%(F,st.f.sf(F,2,df)))
R2=pd.DataFrame(rows2); R2.to_csv('ge_annual_results_myconnectome.csv',index=False); O2.to_csv('ge_myconnectome_fixed_phase_test.csv',index=False)
tab.to_csv('ge_per_session_myconnectome.csv',index=False)
print('session months:',dates.dt.to_period('M').value_counts().sort_index().to_dict())

