# Original analysis cells, copied verbatim from the analysis notebook, in the order they were run.
# They ran in one persistent Python session: later cells use variables set by earlier cells,
# and paths are those of the original analysis machine. "[Bash]" cells were shell commands.

# %% [Python] Extra statistics for the manuscript: effect size in SD units, bootstrap intervals for peak dates, motion rhythm, yearly GE descriptives
import os, numpy as np, pandas as pd, scipy.stats as st
exec(open(os.environ['CS_WORKDIR']+'/.cache/setup_env_analysis.py').read())
exec(open('/mnt/user-data/outputs/GE_package/ge_annual_rhythm.py').read().split("if __name__")[0])
kt=pd.read_csv('/mnt/user-data/outputs/GE_package/ge_per_session_kirby.csv')
SA=lambda d: np.column_stack([np.sin(2*np.pi*d/365.25),np.cos(2*np.pi*d/365.25)])
def peakday(y,Nn,d):
    X=np.column_stack([Nn,SA(d)]); b=np.linalg.lstsq(X,y,rcond=None)[0]; return (np.arctan2(b[-2],b[-1])*365.25/(2*np.pi))%365.25, np.hypot(b[-2],b[-1])
def boot(y,Nn,d,B=5000,seed=1):
    rng=np.random.default_rng(seed); pk0,a0=peakday(y,Nn,d); out=[]
    for _ in range(B):
        i=rng.integers(0,len(y),len(y))
        try: out.append(peakday(y[i],Nn[i],d[i])[0])
        except Exception: pass
    out=np.array(out); dlt=((out-pk0+182.625)%365.25)-182.625
    lo,hi=np.percentile(dlt,[2.5,97.5]); f=lambda x:(pd.Timestamp('2011-01-01')+pd.Timedelta(days=float((pk0+x)%365.25)-1)).strftime('%d %b')
    return f(0),f(lo),f(hi),a0
for a in ['CC200','Power272']:
    y=kt['GE_'+a].values; pk,lo,hi,amp=boot(y,N,doy)
    ry=y-N@np.linalg.lstsq(N,y,rcond=None)[0]
    print(f'Kirby {a}: mean GE {y.mean():.4f} SD {y.std(ddof=1):.4f}; residual SD {ry.std(ddof=1):.4f}; amplitude {amp:.4f} = {amp/y.std(ddof=1):.2f} SD; peak-to-trough {2*amp:.4f} ({2*amp/y.mean()*100:.1f}% of mean); peak {pk} (95% bootstrap {lo} to {hi})')
doyS_=pd.to_datetime(sm['date']).dt.dayofyear.values
for a in ['CC200','Power272']:
    man=pd.get_dummies(sm['manufacturer'],drop_first=True).values.astype(float); ts_=(pd.to_datetime(sm['date'])-pd.to_datetime(sm['date']).min()).dt.days.values/365.25; ts_-=ts_.mean()
    NSa=np.column_stack([np.ones(len(sm)),ts_,z(sm['mean_FD']),man,z(np.log(sm['volumes'])),sm['empty_'+a].values])
    y=sm['GE_'+a].values; pk,lo,hi,amp=boot(y,NSa,doyS_); print(f'SIMON {a}: mean {y.mean():.4f} SD {y.std(ddof=1):.4f}; amplitude {amp:.4f} = {amp/y.std(ddof=1):.2f} SD; peak {pk} ({lo} to {hi})')
# motion rhythm
Nm=np.column_stack([N[:,:3],N[:,6:]])
for c in ['Mean FD','Max FD','DVARS_BET']:
    r=cosinor(m[c].values.astype(float),Nm,doy); print(c,{k:(round(v,4) if isinstance(v,float) else v) for k,v in r.items()})
print('mean FD: mean %.3f SD %.3f range %.3f-%.3f'%(m['Mean FD'].mean(),m['Mean FD'].std(),m['Mean FD'].min(),m['Mean FD'].max()))
print('r(GE CC200, mean FD)=%.2f; r(GE CC200, GE Power)=%.2f'%(np.corrcoef(kt.GE_CC200,m['Mean FD'])[0,1],np.corrcoef(kt.GE_CC200,kt.GE_Power272)[0,1]))
print('sessions by block',np.bincount(blk),'| dates',m.date.min().date(),m.date.max().date(),'| weekday counts',np.bincount(m.date.dt.dayofweek))
print('SIMON dates',sm.date.min(),sm.date.max(),'manufacturers',sm.manufacturer.value_counts().to_dict(),'models',sm.model.nunique(),'months',np.bincount(pd.to_datetime(sm.date).dt.month,minlength=13)[1:])
# trough
pk,_=peakday(kt.GE_CC200.values,N,doy); print('trough CC200',(pd.Timestamp('2011-01-01')+pd.Timedelta(days=float((pk+182.625)%365.25)-1)).strftime('%d %b'))
# per-density
import glob
print(open('/mnt/user-data/outputs/GE_package/ge_annual_results.csv').read().count('\n'))

# %% [Python] Sampling intervals and scan lengths in SIMON and Kirby
import pandas as pd, numpy as np
P=pd.read_excel('/mnt/user-data/uploads/Ranga/Other_projects/Poldrack_fMRI_studies/SIMON_data/SIMON_pheno_final_oct2020.xlsx')
d=pd.to_datetime(P['Acq_date']).sort_values(); g=d.diff().dt.days.dropna()
print('SIMON: n',len(d),d.min().date(),d.max().date(),'span days',(d.max()-d.min()).days,'gap median %.0f mean %.1f min %d max %d'%(g.median(),g.mean(),g.min(),g.max()))
print('per year',d.dt.year.value_counts().sort_index().to_dict()); print('timepoints',P['No. of timepoints'].describe().round(0).to_dict()); print('TR',P['TR'].value_counts().to_dict())
k=pd.read_csv('/mnt/user-data/outputs/GE_package/ge_per_session_kirby.csv'); dk=pd.to_datetime(k.date).sort_values(); gk=dk.diff().dt.days.dropna()
print('Kirby: n',len(dk),'span days',(dk.max()-dk.min()).days,'gap median %.0f mean %.1f max %d'%(gk.median(),gk.mean(),gk.max()),'per year',dk.dt.year.value_counts().sort_index().to_dict())

