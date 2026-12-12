"""Environmental variables: astronomical day length and NASA POWER daily temperature and irradiance.

NASA POWER (https://power.larc.nasa.gov) daily point data: T2M (2-m air temperature, deg C),
ALLSKY_SFC_SW_DWN (all-sky surface shortwave irradiance, 'sunlight'), CLRSKY_SFC_SW_DWN (clear-sky);
cloudiness = 1 - all-sky / clear-sky. Downloads are cached in data/cache/.
"""
import json
import os
import urllib.request

import numpy as np
import pandas as pd

import config as C

PARAMS = 'T2M,ALLSKY_SFC_SW_DWN,CLRSKY_SFC_SW_DWN'
WINDOWS = [(0, 0), (1, 7), (8, 28), (29, 56), (57, 84), (85, 112), (113, 140)]   # days before the scan


def day_length(dates, lat):
    """Hours from sunrise to sunset (sun's upper limb at -0.833 deg; NOAA solar-position equations)."""
    dates = pd.DatetimeIndex(pd.to_datetime(dates))
    doy = dates.dayofyear.values.astype(float)
    year_days = np.where(dates.is_leap_year, 366.0, 365.0)
    g = 2 * np.pi / year_days * (doy - 1)
    decl = (0.006918 - 0.399912 * np.cos(g) + 0.070257 * np.sin(g) - 0.006758 * np.cos(2 * g)
            + 0.000907 * np.sin(2 * g) - 0.002697 * np.cos(3 * g) + 0.00148 * np.sin(3 * g))
    phi = np.radians(lat)
    cosH = (np.sin(np.radians(-0.833)) - np.sin(phi) * np.sin(decl)) / (np.cos(phi) * np.cos(decl))
    return 2 * np.degrees(np.arccos(np.clip(cosH, -1, 1))) / 15.0


def power_daily(lat, lon, start='1991-01-01', end='2020-12-31', name='site'):
    os.makedirs(C.CACHE, exist_ok=True)
    fn = os.path.join(C.CACHE, f'nasa_power_{name}_{start[:4]}_{end[:4]}.csv')
    if os.path.exists(fn):
        return pd.read_csv(fn, parse_dates=['date']).set_index('date')
    url = ('https://power.larc.nasa.gov/api/temporal/daily/point?parameters=%s&community=RE&longitude=%.4f'
           '&latitude=%.4f&start=%s&end=%s&format=JSON' % (PARAMS, lon, lat, start.replace('-', ''), end.replace('-', '')))
    with urllib.request.urlopen(url, timeout=300) as r:
        js = json.load(r)
    p = js['properties']['parameter']
    df = pd.DataFrame({k: pd.Series(v) for k, v in p.items()})
    df.index = pd.to_datetime(df.index, format='%Y%m%d')
    df = df.replace(-999.0, np.nan).interpolate(limit=5)
    df.index.name = 'date'
    df.to_csv(fn)
    return df


def site_daily(site):
    lat, lon = C.BALTIMORE if site == 'baltimore' else C.MONTREAL
    df = power_daily(lat, lon, name=site)
    df['daylength'] = day_length(df.index, lat)
    df['cloud'] = 1 - df['ALLSKY_SFC_SW_DWN'] / df['CLRSKY_SFC_SW_DWN']
    return df


def lagged_mean(series, dates, lag, width=30):
    """Mean of a daily series over the `width` days ending `lag` days before each date."""
    s = series
    out = []
    for d in pd.to_datetime(dates):
        end = d - pd.Timedelta(days=lag)
        out.append(s.loc[end - pd.Timedelta(days=width - 1):end].mean())
    return np.array(out)


def lagged_value(series, dates, lag):
    return series.reindex(pd.to_datetime(dates) - pd.Timedelta(days=lag)).values


def window_mean(series, dates, a, b):
    out = []
    for d in pd.to_datetime(dates):
        out.append(series.loc[d - pd.Timedelta(days=b):d - pd.Timedelta(days=a)].mean())
    return np.array(out)


def latent_block(df, dates):
    """23 environmental variables: day length, its weekly change, and temperature, sunlight and
    cloudiness averaged over seven windows from the scan day to 113-140 days before."""
    cols = {'daylength': lagged_value(df['daylength'], dates, 0),
            'daylength_weekly_change': lagged_value(df['daylength'], dates, 0) - lagged_value(df['daylength'], dates, 7)}
    for v, lab in (('T2M', 'temp'), ('ALLSKY_SFC_SW_DWN', 'sun'), ('cloud', 'cloud')):
        for a, b in WINDOWS:
            cols[f'{lab}_{a}_{b}'] = window_mean(df[v], dates, a, b)
    return pd.DataFrame(cols)


def anomalies(df, dates, var, a=0, b=56):
    """Mean departure from the 1991-2020 daily climatology over days a..b before each date."""
    clim = df[var].loc['1991':'2020']
    clim = clim.groupby(clim.index.dayofyear).mean()
    clim = clim.rolling(31, center=True, min_periods=1).mean()
    anom = df[var] - clim.reindex(df.index.dayofyear).values
    return window_mean(anom, dates, a, b)
