# Original analysis cells, copied verbatim from the analysis notebook, in the order they were run.
# They ran in one persistent Python session: later cells use variables set by earlier cells,
# and paths are those of the original analysis machine. "[Bash]" cells were shell commands.

# %% [Python] Describe the paper's daily-mean gravity series by site
import pandas as pd, numpy as np
G=pd.read_csv('/tmp/claude-0/-home-claude/c440600a-b326-55e1-b576-52a0682283df/scratchpad/lunarrepo/Lunar-gravity-sleep/data/Data_S4_meanDaily_Gravitational_variation.csv')
G['date']=pd.to_datetime(G[['Year','Month','Day']])
for c,g in G.groupby('city'): print(c,g.date.min().date(),g.date.max().date(),len(g),g.mean_Total_C.describe().round(1).to_dict())
s=G[G.city==G.city.unique()[-1]].set_index('date').mean_Total_C
print(s['2024-03-01':'2024-04-15'].round(1).to_string())

# %% [Python] Implement Longman's lunisolar gravity tide and match it to the paper's Seattle daily-mean series
import numpy as np, pandas as pd, os
G=pd.read_csv('/tmp/claude-0/-home-claude/c440600a-b326-55e1-b576-52a0682283df/scratchpad/lunarrepo/Lunar-gravity-sleep/data/Data_S4_meanDaily_Gravitational_variation.csv')
G['date']=pd.to_datetime(G[['Year','Month','Day']])

def longman(times_utc, lat, lon, alt_m=0.0):
    """Longman (1959) vertical lunisolar tidal gravity, microGal (upward = negative of 'attraction'?). times_utc: DatetimeIndex (UTC)."""
    mu=6.67e-8; M=7.3537e25; S=1.993e33; e=0.05490; m=0.074804; c=3.84402e10; c1=1.495e13
    h2=0.612; k2=0.303; a=6.378270e8; i=0.08979719; omega=np.radians(23.452); L=1+h2-1.5*k2
    jd=times_utc.to_julian_date().values
    T=(jd-2415020.0)/36525.0
    t0=(times_utc.hour.values+times_utc.minute.values/60.0)
    s=4.72000889397+8399.70927456*T+3.45575191895e-05*T**2+3.49065850399e-08*T**3
    p=5.83515162814+71.0180412089*T+0.000180108282532*T**2+2.09439510239e-07*T**3
    h=4.88162798259+628.331950894*T+5.23598775598e-06*T**2
    N=4.52360161181-33.757146295*T+3.6264063347e-05*T**2+3.39369576777e-08*T**3
    p1=4.90822941839+0.0300025492114*T+7.85398163397e-06*T**2+5.3329504922e-08*T**3
    e1=0.01675104-4.18e-5*T-1.26e-7*T**2
    resd=1/c+(1/(c*(1-e**2)))*(e*np.cos(s-p)+e**2*np.cos(2*(s-p))+(15/8)*m*e*np.cos(s-2*h+p)+m**2*np.cos(2*(s-h)))
    resD=1/c1+(1/(c1*(1-e1**2)))*e1*np.cos(h-p1)
    I=np.arccos(np.cos(omega)*np.cos(i)-np.sin(omega)*np.sin(i)*np.cos(N))
    nu=np.arcsin(np.sin(i)*np.sin(N)/np.sin(I))
    t=np.radians(15.0*(t0-12)+lon)        # hour angle of mean sun, lon east-positive
    chi=t+h-nu
    cos_a=np.cos(N)*np.cos(nu)+np.sin(N)*np.sin(nu)*np.cos(omega)
    sin_a=np.sin(omega)*np.sin(N)/np.sin(I)
    alpha=2*np.arctan(sin_a/(1+cos_a)); xi=N-alpha; sigma=s-xi
    l=sigma+2*e*np.sin(s-p)+(5/4)*e**2*np.sin(2*(s-p))+(15/4)*m*e*np.sin(s-2*h+p)+(11/8)*m**2*np.sin(2*(s-h))
    chi1=t+h; l1=h+2*e1*np.sin(h-p1)
    lam=np.radians(lat)
    cth=np.sin(lam)*np.sin(I)*np.sin(l)+np.cos(lam)*(np.cos(I/2)**2*np.cos(l-chi)+np.sin(I/2)**2*np.cos(l+chi))
    cph=np.sin(lam)*np.sin(omega)*np.sin(l1)+np.cos(lam)*(np.cos(omega/2)**2*np.cos(l1-chi1)+np.sin(omega/2)**2*np.cos(l1+chi1))
    C=np.sqrt(1/(1+0.006738*np.sin(lam)**2)); r=C*a+alt_m*100
    gm=mu*M*r*resd**3*(3*cth**2-1)+1.5*mu*M*r**2*resd**4*(5*cth**3-3*cth)
    gs=mu*S*r*resD**3*(3*cph**2-1)
    return (gm+gs)*L*1e6   # gal -> microGal

def daily(lat,lon,start,end,tz_hours):
    ht=pd.date_range(pd.Timestamp(start)-pd.Timedelta(hours=tz_hours),pd.Timestamp(end)+pd.Timedelta(days=1)-pd.Timedelta(hours=tz_hours),freq='h',inclusive='left')
    g=longman(ht,lat,lon)
    loc=ht+pd.Timedelta(hours=tz_hours)
    df=pd.DataFrame({'g':g,'absg':np.abs(g),'date':loc.normalize()})
    out=df.groupby('date').agg(mean_g=('g','mean'),mean_abs=('absg','mean'),gmax=('g','max'),gmin=('g','min'))
    out['range']=out.gmax-out.gmin
    out['mean_minus_min']=out.mean_g-out.gmin
    return out
sea=G[G.city=='Seattle'].set_index('date').sort_index()
d=daily(47.6062,-122.3321,'2020-01-01','2025-12-30',-8)
j=sea[['mean_Total_C','Illu']].join(d,how='inner')
print(j.corr().loc['mean_Total_C'].round(3).to_string())
print(j[['mean_Total_C','mean_g','mean_abs','range','gmax']].describe().round(1).to_string())

# %% [Python] Explore which tide summary and alignment reproduce the paper's Seattle series
y=sea['mean_Total_C']
res=[]
for lonsign in (1,-1):
    for tz in (-8,0,8):
        d=daily(47.6062,lonsign*-122.3321,'2019-12-25','2026-01-05',tz)
        for col in ['mean_g','mean_abs','range','gmax','gmin','mean_minus_min']:
            for lag in range(-3,4):
                x=d[col].shift(lag).reindex(y.index)
                res.append((lonsign,tz,col,lag,np.corrcoef(y,x)[0,1]))
R=pd.DataFrame(res,columns=['lonsign','tz','stat','lag','r']); R['absr']=R.r.abs()
print(R.sort_values('absr',ascending=False).head(12).round(3).to_string(index=False))
# periodicity of the paper's series
from numpy.fft import rfft, rfftfreq
f=rfftfreq(len(y),1); P=np.abs(rfft(y-y.mean()))**2; top=np.argsort(P)[::-1][:8]
print('top periods (days):',np.round(1/f[top],2))

# %% [Python] Compare spectra and more summaries against the paper's series
def daily2(lat,lon,start,end,tz):
    ht=pd.date_range(pd.Timestamp(start)-pd.Timedelta(hours=tz),pd.Timestamp(end)+pd.Timedelta(days=1)-pd.Timedelta(hours=tz),freq='h',inclusive='left')
    g=longman(ht,lat,lon); loc=(ht+pd.Timedelta(hours=tz)).normalize()
    df=pd.DataFrame({'g':g,'date':loc})
    o=df.groupby('date').g.agg(mean_g='mean',rms=lambda v: np.sqrt((v**2).mean()),gmin='min',gmax='max',std='std',mean_pos=lambda v: v.clip(lower=0).mean(),mean_negabs=lambda v: (-v).clip(lower=0).mean())
    o['range']=o.gmax-o.gmin; return o
d=daily2(47.6062,-122.3321,'2020-01-01','2025-12-30',-8).reindex(y.index)
def toper(v):
    v=np.asarray(v)-np.mean(v); P=np.abs(rfft(v))**2; f=rfftfreq(len(v),1); top=np.argsort(P[1:])[::-1][:5]+1; return np.round(1/f[top],2)
print('paper:',toper(y))
for c in d.columns: print(c,'r=%.3f'%np.corrcoef(y,d[c])[0,1],toper(d[c]))
# best linear combination
X=np.column_stack([np.ones(len(d)),d[['mean_g','std','gmin','gmax']].values]); b=np.linalg.lstsq(X,y,rcond=None)[0]; print('R2 combo',1-((y-X@b)**2).sum()/((y-y.mean())**2).sum(), b.round(3))

# %% [Python] Test night-window and sign variants against the paper's series
ht=pd.date_range('2019-12-30','2026-01-03',freq='10min',tz=None)
gU=pd.Series(longman(ht,47.6062,-122.3321),index=ht)   # index = UTC
loc=gU.copy(); loc.index=ht-pd.Timedelta(hours=8)
sea2=sea.copy()
def win(start_col,end_col,f):
    out=[]
    for dt,row in sea2.iterrows():
        a=pd.to_datetime(row[start_col]); b=pd.to_datetime(row[end_col]); v=loc[a:b]; out.append(f(v))
    return np.array(out)
cands={}
cands['night mean -g (dusk-dawn)']=win('Dusk_DT','Dawn_DT',lambda v:-v.mean())
cands['night mean |g|']=win('Dusk_DT','Dawn_DT',lambda v:v.abs().mean())
cands['night max -g']=win('Dusk_DT','Dawn_DT',lambda v:(-v).max())
cands['noon-to-noon mean -g']=win('Noon_DT','Dawn_DT',lambda v:-v.mean())
for k,v in cands.items(): print(k,'r=%.3f'%np.corrcoef(y,v)[0,1],toper(v), 'mean %.1f sd %.1f'%(v.mean(),v.std()))

# %% [Python] Reload Kirby and SIMON analysis inputs and check SIMON site coordinates
import os
exec(open(os.environ['CS_WORKDIR']+'/.cache/setup_env_analysis.py').read())
print([k for k in ['m','N','blk','doy','yK_raw','yres','sm','NS','yS','ySres','FK','FS'] if k in globals()])
print(m.columns.tolist()[:20]); print(sm.columns.tolist()[:30])
print(len(yres),len(ySres))
FSc=pd.read_csv(os.environ['CS_WORKDIR']+'/.cache/env_features_simon.csv'); print(FSc.columns.tolist()[:15]); print(FSc.head(3).iloc[:,:8].to_string())

# %% [Python] Read SIMON site coordinates and match to the analysed sessions
import time; time.sleep(2)
P=pd.read_excel('/mnt/user-data/uploads/Ranga/Other_projects/Poldrack_fMRI_studies/SIMON_data/SIMON_pheno_final_oct2020.xlsx')
print(P.columns.tolist()); print(P.head(3).to_string()[:1200]); print(len(P), len(sm))

# %% [Python] Compute daily lunisolar gravity and moon illumination for each Kirby and SIMON scan, and test against global efficiency
import numpy as np, pandas as pd, scipy.stats as st
def gday(lat,lon,dates,lags=range(-7,8)):
    """per-date daily stats of Longman tide over the local solar day (UTC offset lon/15 h)."""
    tz=lon/15.0; out={}
    alld=sorted(set(pd.Timestamp(d)+pd.Timedelta(days=L) for d in dates for L in lags))
    ht=pd.DatetimeIndex([d-pd.Timedelta(hours=tz)+pd.Timedelta(minutes=10*k) for d in alld for k in range(144)])
    g=longman(ht,lat,lon).reshape(len(alld),144)
    # moon illumination at local midnight-ish (approx from mean elongation with main corrections)
    jd=pd.DatetimeIndex(alld).to_julian_date().values+0.5-tz/24; T=(jd-2415020.0)/36525
    s=4.72000889397+8399.70927456*T; h=4.88162798259+628.331950894*T; p=5.83515162814+71.0180412089*T; p1=4.90822941839+0.0300025492114*T
    lm=s+2*0.0549*np.sin(s-p)+0.0222*np.sin(2*(s-h)-(s-p)); ls=h+2*0.01675*np.sin(h-p1)   # evection term included
    illum=(1-np.cos(lm-ls))/2
    return pd.DataFrame({'peak':(-g).max(1),'range':g.max(1)-g.min(1),'mean':g.mean(1),'illum':illum},index=pd.DatetimeIndex(alld))
# Kirby
dK=pd.to_datetime(m['date']).dt.normalize().values
GK=gday(39.29,-76.61,dK)
# SIMON
Pm=P.set_index('Session').loc[sm['session']]
latlon=Pm['GPS coordinates'].str.split(',',expand=True).astype(float).values
dS=pd.to_datetime(sm['date']).dt.normalize().values
GS={}
for (la,lo),grp in pd.DataFrame({'la':latlon[:,0],'lo':latlon[:,1],'d':dS}).groupby(['la','lo']):
    GS[(la,lo)]=gday(la,lo,grp.d.values)
def getS(var,L):
    return np.array([GS[(la,lo)].loc[pd.Timestamp(d)+pd.Timedelta(days=L),var] for (la,lo),d in zip(latlon,dS)])
def getK(var,L): return GK.loc[pd.DatetimeIndex(dK)+pd.Timedelta(days=L),var].values
# sanity: Kirby series periodicity & correlation of peak with illumination
print('Kirby session-day peak gravity: mean %.1f sd %.1f uGal; r(peak, illum)=%.2f; r(peak, annual cos)=%.2f'%(getK('peak',0).mean(),getK('peak',0).std(),np.corrcoef(getK('peak',0),getK('illum',0))[0,1],np.corrcoef(getK('peak',0),np.cos(2*np.pi*doy/365.25))[0,1]))

# %% [Python] Test daily lunisolar gravity, moon illumination and lunar cycles against motion-controlled global efficiency
kt=pd.read_csv('/mnt/user-data/outputs/GE_package/ge_per_session_kirby.csv'); assert len(kt)==len(m)
print('check yK_raw is CC200:',np.allclose(yK_raw,kt.GE_CC200))
SA=lambda d: np.column_stack([np.sin(2*np.pi*d/365.25),np.cos(2*np.pi*d/365.25)])
doyS=pd.DatetimeIndex(dS).dayofyear.values
def partial_r(y,Nb,x):
    ry=y-Nb@np.linalg.lstsq(Nb,y,rcond=None)[0]; rx=x-Nb@np.linalg.lstsq(Nb,x,rcond=None)[0]; return np.corrcoef(ry,rx)[0,1],ry,rx
rows=[]; ccf=[]
sets={'Kirby':dict(Y={'CC200':kt.GE_CC200.values,'Power272':kt.GE_Power272.values},Nb=np.column_stack([N,SA(doy)]),get=getK,n=len(m)),
      'SIMON':dict(Y={'CC200':sm.GE_CC200.values,'Power272':sm.GE_Power272.values},Nb=np.column_stack([NS,SA(doyS)]),get=getS,n=len(sm))}
rng=np.random.default_rng(0)
for ds,S in sets.items():
    for a,y in S['Y'].items():
        for var in ['peak','range','mean','illum']:
            # lag scan: gravity L days relative to scan day (L<0: before scan)
            rs=[]
            for L in range(-7,8):
                r,ry,rx=partial_r(y,S['Nb'],S['get'](var,L)); rs.append(r); ccf.append(dict(dataset=ds,atlas=a,variable=var,lag=L,r=r))
            rs=np.array(rs); r0=rs[7]
            # null: circularly shift the gravity series across sessions (preserves its values, breaks date alignment)
            X=np.column_stack([S['get'](var,L) for L in range(-7,8)]); n=S['n']
            ry=y-S['Nb']@np.linalg.lstsq(S['Nb'],y,rcond=None)[0]
            def lagr(Xs):
                rx=Xs-S['Nb']@np.linalg.lstsq(S['Nb'],Xs,rcond=None)[0]; return np.array([np.corrcoef(ry,rx[:,j])[0,1] for j in range(Xs.shape[1])])
            null=np.array([lagr(np.roll(X,k,0)) for k in range(1,n)])
            p0=(1+(np.abs(null[:,7])>=abs(r0)).sum())/n
            pmax=(1+(np.abs(null).max(1)>=np.abs(rs).max()).sum())/n
            rows.append(dict(dataset=ds,atlas=a,variable=var,n=n,r_scan_day=r0,p_scan_day=p0,best_lag=int(np.arange(-7,8)[np.abs(rs).argmax()]),r_best_lag=rs[np.abs(rs).argmax()],p_best_lag_corrected=pmax))
R=pd.DataFrame(rows); print(R.round(3).to_string(index=False))
# lunar-period cosinors (synodic 29.53, semilunar 14.77, anomalistic 27.55) on top of nuisance + annual
lc=[]
for ds,S in sets.items():
    dd=pd.DatetimeIndex(dK if ds=='Kirby' else dS); tday=(dd-pd.Timestamp('2000-01-06 18:14')).days.values+0.0  # ref new moon 6 Jan 2000
    for a,y in S['Y'].items():
        for per in (29.530589,14.765294,27.554550):
            Sx=np.column_stack([np.sin(2*np.pi*tday/per),np.cos(2*np.pi*tday/per)])
            Nb=S['Nb']; X=np.column_stack([Nb,Sx]); r0=y-Nb@np.linalg.lstsq(Nb,y,rcond=None)[0]; b=np.linalg.lstsq(X,y,rcond=None)[0]; r1=y-X@b
            df=len(y)-X.shape[1]; F=((r0@r0-r1@r1)/2)/((r1@r1)/df)
            Fn=[]
            for k in range(1,len(y)):
                Xs=np.column_stack([Nb,np.roll(Sx,k,0)]); r1s=y-Xs@np.linalg.lstsq(Xs,y,rcond=None)[0]; Fn.append(((r0@r0-r1s@r1s)/2)/((r1s@r1s)/df))
            lc.append(dict(dataset=ds,atlas=a,period_days=per,F=F,p=st.f.sf(F,2,df),shift_p=(1+(np.array(Fn)>=F).sum())/len(y),eta2=2*F/(2*F+df)))
LC=pd.DataFrame(lc); print(LC.round(3).to_string(index=False))
R.to_csv('ge_lunar_gravity_tests.csv',index=False); pd.DataFrame(ccf).to_csv('ge_lunar_gravity_lag_correlations.csv',index=False); LC.to_csv('ge_lunar_cycle_cosinor.csv',index=False)
print('illum range check',getK('illum',0).min().round(2),getK('illum',0).max().round(2),'| r(peak, spring-neap index)=%.2f'%np.corrcoef(getK('peak',0),np.abs(2*getK('illum',0)-1))[0,1])

# %% [Python] Screen 21 Kirby brain metrics against lunar gravity and moonlight (scan day and lags, shift null, FDR)
MET=pd.read_csv('kirby_brain_metrics_per_session.csv')
assert len(MET)==len(m) and (pd.to_datetime(MET.date).values==pd.to_datetime(m['date']).dt.normalize().values).all()
names=[c for c in MET.columns if c!='date']
Nb=np.column_stack([N,SA(doy)]); n=len(m); lags=np.arange(-7,8)
Xv={v:np.column_stack([getK(v,L) for L in lags]) for v in ['peak','range','mean','illum']}
RX={v:X-Nb@np.linalg.lstsq(Nb,X,rcond=None)[0] for v,X in Xv.items()}
def cor_cols(ry,RXm):
    a=(ry-ry.mean())/ry.std(); B=(RXm-RXm.mean(0))/RXm.std(0); return (a[:,None]*B).mean(0)
rows=[]
for nm in names:
    y=MET[nm].values.astype(float); ok=np.isfinite(y)
    if ok.sum()<n: y=np.where(ok,y,np.nanmean(y))
    ry=y-Nb@np.linalg.lstsq(Nb,y,rcond=None)[0]
    for v in Xv:
        rs=cor_cols(ry,RX[v]); null=np.array([cor_cols(ry,np.roll(RX[v],k,0)) for k in range(1,n)])
        p0=(1+(np.abs(null[:,7])>=abs(rs[7])).sum())/n
        j=np.abs(rs).argmax(); pmax=(1+(np.abs(null).max(1)>=abs(rs[j])).sum())/n
        rows.append(dict(metric=nm,variable=v,r_scan_day=rs[7],p_scan_day=p0,best_lag=int(lags[j]),r_best_lag=rs[j],p_best_lag_corrected=pmax))
R=pd.DataFrame(rows)
from scipy.stats import false_discovery_control as fdc
R['q_scan_day']=fdc(R.p_scan_day); R['q_best_lag']=fdc(R.p_best_lag_corrected)
print('tests:',len(R),'| scan-day p<0.05:',(R.p_scan_day<0.05).sum(),'| best-lag corrected p<0.05:',(R.p_best_lag_corrected<0.05).sum(),'| min q:',R.q_scan_day.min().round(3),R.q_best_lag.min().round(3))
print(R[(R.p_scan_day<0.05)|(R.p_best_lag_corrected<0.05)].round(3).to_string(index=False))
R.to_csv('metrics_vs_lunar_gravity_kirby.csv',index=False)

