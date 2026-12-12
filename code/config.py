"""Paths. Set DATA_ROOT to the folder that holds Kirby_data/ and SIMON_data/ (the in-house
preprocessed ROI time series), and QC_ROOT to the folder with the Kirby signal-quality table and
the non-deconvolved A424 series. Defaults point to ../data inside this repository."""
import os

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
DATA_ROOT = os.environ.get('DATA_ROOT', os.path.join(REPO, 'data', 'Poldrack_fMRI_studies'))
QC_ROOT = os.environ.get('QC_ROOT', os.path.join(REPO, 'data', 'PES_Kirby_preprocessed_4D'))
RESULTS = os.environ.get('RESULTS', os.path.join(REPO, 'results'))
CACHE = os.path.join(REPO, 'data', 'cache')

KIRBY_DIR = os.path.join(DATA_ROOT, 'Kirby_data', '_FINAL', 'ROI time series data')
KIRBY_TS = {'CC200': (os.path.join(KIRBY_DIR, 'ts_cc200_all.mat'), 'ts_cc200_all'),
            'Power272': (os.path.join(KIRBY_DIR, 'ts_pp272_all.mat'), 'ts_pp272_all')}
PP272_NETWORKS = os.path.join(KIRBY_DIR, 'Atlases info', 'pp272_atlas', 'pp272_mni_mat_netID.mat')

# per-session motion of Kirby (FSL MCFLIRT; Power FD, 50 mm), same session order as the .mat files
KIRBY_MOTION = os.path.join(REPO, 'data', 'kirby_motion.csv')
# per-session signal quality of Kirby (tSNR, grand mean, parcel IQR) from the preprocessed 4D files
KIRBY_QC = os.path.join(QC_ROOT, 'kirby_dwufunc_qc_table.csv')
KIRBY_A424 = [os.path.join(QC_ROOT, f'Kirby_A424_timeseries_gm10000_{y}.npz')
              for y in ('2009-2010', '2011', '2012', '2013')]

SIMON_DIR = os.path.join(DATA_ROOT, 'SIMON_data')
SIMON_TS = {'CC200': (os.path.join(SIMON_DIR, '_FINAL', 'ROI time series data', 'ts_cc200_all_study1.mat'),
                      'ts_cc200_all_study1'),
            'Power272': (os.path.join(SIMON_DIR, 'ts_pp272_all_study1.mat'), 'ts_pp272_all_study1')}
SIMON_PHENO = os.path.join(SIMON_DIR, 'SIMON_pheno_final_oct2020.xlsx')
SIMON_CONF = os.path.join(SIMON_DIR, 'data')      # ses-*/*confounds.tsv (NIAK), FD column

# scanner and comparison locations
BALTIMORE = (39.2976, -76.5929)                   # F.M. Kirby Research Center, Kennedy Krieger Institute
MONTREAL = (45.50, -73.57)                        # most frequent SIMON scan site (pheno file)
