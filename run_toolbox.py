# -*- coding: utf-8 -*-
"""
@author: Natalie Reeves: nmr211@student.bham.ac.uk
"""

# ==== USER SETTINGS: edit these ====
SAMPLES = 10000      # Set the number of samples needed

VARIABLES = [
    "bx",            # Comment out the variables that are not needed
    "by", 
    "bz",
    "swvel", 
    "swden",
    "al", 
    "un",       
    "f107"
]

OUTPUT_FILE = "lhs_samples.nc"
# ===================================

AVAILABLE = ["bx", "by", "bz", "swvel", "swden", "f107"]
unknown = [v for v in VARIABLES if v not in AVAILABLE]
if unknown or not VARIABLES:
    raise ValueError(f"Not available: {unknown}. Choose at least one from {AVAILABLE}")

import numpy as np
import h5py
import xarray as xr
from scipy.optimize import curve_fit
from scipy.stats import skewnorm, qmc, johnsonsu, t, gamma

# ---- Settings ----
n_samples = SAMPLES
seed = 42

# ---- File directory ----
GPI_file = 'geo500101g.002.hdf5'
IMF_file = 'imf631127g.002.hdf5'
output_file = OUTPUT_FILE

# ---- Define functions ----
def bimodal_johnsonsu_pdf(x, w, a1, b1, loc1, scale1, a2, b2, loc2, scale2):
    return (w * johnsonsu.pdf(x, a1, b1, loc1, scale1)
            + (1 - w) * johnsonsu.pdf(x, a2, b2, loc2, scale2))

def bimodal_johnsonsu_cdf(x, w, a1, b1, loc1, scale1, a2, b2, loc2, scale2):
    return (w * johnsonsu.cdf(x, a1, b1, loc1, scale1)
            + (1 - w) * johnsonsu.cdf(x, a2, b2, loc2, scale2))

def bimodal_johnsonsu_ppf(q, w, a1, b1, loc1, scale1, a2, b2, loc2, scale2, n_iter=100):
    """Invert the mixture CDF by bisection."""
    q = np.asarray(q, dtype=float)
    params = (w, a1, b1, loc1, scale1, a2, b2, loc2, scale2)

    x1 = johnsonsu.ppf(q, a1, b1, loc1, scale1)
    x2 = johnsonsu.ppf(q, a2, b2, loc2, scale2)
    lo = np.minimum(x1, x2)
    hi = np.maximum(x1, x2)

    for _ in range(n_iter):
        mid = 0.5 * (lo + hi)
        below = bimodal_johnsonsu_cdf(mid, *params) < q
        lo = np.where(below, mid, lo)
        hi = np.where(below, hi, mid)

    return 0.5 * (lo + hi)

def bimodal_gamma_pdf(x, w, a1, scale1, a2, scale2, loc):
    return (w * gamma.pdf(x, a1, loc=loc, scale=scale1)
            + (1 - w) * gamma.pdf(x, a2, loc=loc, scale=scale2))

def bimodal_gamma_cdf(x, w, a1, scale1, a2, scale2, loc):
    return (w * gamma.cdf(x, a1, loc=loc, scale=scale1)
            + (1 - w) * gamma.cdf(x, a2, loc=loc, scale=scale2))

def gamma_guess(x, loc):
    m, v = np.mean(x) - loc, np.var(x)
    return max(m**2 / v, 1.5), v / m


# ---- Load data ----
with h5py.File(GPI_file, 'r') as f:
    f107 = f['Data']['Table Layout']['f10.7'][:] * 1e22     # Convert to sfu

with h5py.File(IMF_file, 'r') as f:
    imf_table = f['Data']['Table Layout']
    swvel = imf_table['swspd'][:]                           # km/s
    swden = imf_table['swden'][:]                           # cm^-3
    bximf = imf_table['bxgsm'][:] * 1e9                     # Convert to nT
    byimf = imf_table['bygsm'][:] * 1e9
    bzimf = imf_table['bzgsm'][:] * 1e9

swvel = swvel[np.isfinite(swvel)]
swden = swden[np.isfinite(swden)]
bximf = bximf[np.isfinite(bximf)]
byimf = byimf[np.isfinite(byimf)]
bzimf = bzimf[np.isfinite(bzimf)]
f107 = f107[np.isfinite(f107)]

# ---- Fit selected PDFs to observational data ----
# Solar wind speed
counts_swvel, edges_swvel = np.histogram(swvel, bins='auto', density=True)
centres_swvel = 0.5 * (edges_swvel[:-1] + edges_swvel[1:])
p0_swvel = [4, np.percentile(swvel, 10), 1.5 * np.std(swvel)]
popt_swvel, pcov_swvel = curve_fit(skewnorm.pdf, centres_swvel, counts_swvel, p0=p0_swvel, x_scale='jac', method='trf')

# Solar wind density
counts_swden, edges_swden = np.histogram(swden, bins='auto', density=True)
centres_swden = 0.5 * (edges_swden[:-1] + edges_swden[1:])
p0_swden = [-1, 1.5, np.percentile(swden, 25), np.std(swden)]
bounds_swden = ([-np.inf, 1e-6, -np.inf, 1e-6], np.inf)
popt_swden, pcov_swden = curve_fit(johnsonsu.pdf, centres_swden, counts_swden, p0=p0_swden, bounds=bounds_swden, x_scale='jac', method='trf', max_nfev=5000)

# IMF Bx
counts_bx, edges_bx = np.histogram(bximf, bins='auto', density=True)
centres_bx = 0.5 * (edges_bx[:-1] + edges_bx[1:])
p0_bx = [0.5, 0, 1.5, np.percentile(bximf, 25), 0.6 * np.std(bximf), 0, 1.5, np.percentile(bximf, 75), 0.6 * np.std(bximf)]
bounds_bx = ([0, -np.inf, 1e-6, -np.inf, 1e-15, -np.inf, 1e-6, -np.inf, 1e-15], [1, np.inf, np.inf, np.inf, np.inf, np.inf, np.inf, np.inf, np.inf])
popt_bx, pcov_bx = curve_fit(bimodal_johnsonsu_pdf, centres_bx, counts_bx, p0=p0_bx, bounds=bounds_bx, x_scale='jac', method='trf', max_nfev=5000)

# IMF By
counts_by, edges_by = np.histogram(byimf, bins='auto', density=True)
centres_by = 0.5 * (edges_by[:-1] + edges_by[1:])
p0_by = [0.5, 0, 1.5, np.percentile(byimf, 25), 0.6 * np.std(byimf), 0, 1.5, np.percentile(byimf, 75), 0.6 * np.std(byimf)]
bounds_by = ([0, -np.inf, 1e-6, -np.inf, 1e-15, -np.inf, 1e-6, -np.inf, 1e-15], [1, np.inf, np.inf, np.inf, np.inf, np.inf, np.inf, np.inf, np.inf])
popt_by, pcov_by = curve_fit(bimodal_johnsonsu_pdf, centres_by, counts_by, p0=p0_by, bounds=bounds_by, x_scale='jac', method='trf', max_nfev=5000)

# IMF Bz
counts_bz, edges_bz = np.histogram(bzimf, bins='auto', density=True)
centres_bz = 0.5 * (edges_bz[:-1] + edges_bz[1:])
p0_bz = [4, 0.1 * np.std(bzimf), 0.6 * np.std(bzimf)]       # df, loc, scale
bounds_bz = ([1e-6, -np.inf, 1e-15], np.inf)
popt_bz, pcov_bz = curve_fit(t.pdf, centres_bz, counts_bz, p0=p0_bz, bounds=bounds_bz, x_scale='jac', method='trf', max_nfev=5000, diff_step=1e-6)

# F10.7
counts_f107, edges_f107 = np.histogram(f107, bins='auto', density=True)
centres_f107 = 0.5 * (edges_f107[:-1] + edges_f107[1:])
loc0 = f107.min() - 0.05 * np.std(f107)
a1_0, s1_0 = gamma_guess(f107[f107 <= np.median(f107)], loc0)
a2_0, s2_0 = gamma_guess(f107[f107 > np.median(f107)], loc0)
p0_f107 = [0.5, a1_0, s1_0, a2_0, s2_0, loc0]               # w, a1, scale1, a2, scale2, loc
bounds_f107 = ([0, 1, 1e-3, 1, 1e-3, 0], [1, np.inf, np.inf, np.inf, np.inf, f107.min()])
popt_f107, pcov_f107 = curve_fit(bimodal_gamma_pdf, centres_f107, counts_f107, p0=p0_f107, bounds=bounds_f107, x_scale='jac', method='trf', max_nfev=5000, diff_step=1e-6)


# ---- Generate LHS values (one column per input) ----
sampler = qmc.LatinHypercube(d=6, seed=seed)
u = sampler.random(n=n_samples)

# ---- Map LHS values to physical values using inverse CDFs ----
# Solar wind speed: column 0
c_lo_swvel, c_hi_swvel = skewnorm.cdf([swvel.min(), swvel.max()], *popt_swvel)
swvel_samples = skewnorm.ppf(c_lo_swvel + u[:, 0] * (c_hi_swvel - c_lo_swvel), *popt_swvel)

# Solar wind density: column 1
c_lo_swden, c_hi_swden = johnsonsu.cdf([swden.min(), swden.max()], *popt_swden)
swden_samples = johnsonsu.ppf(c_lo_swden + u[:, 1] * (c_hi_swden - c_lo_swden), *popt_swden)

# IMF Bx: column 2
c_lo_bx, c_hi_bx = bimodal_johnsonsu_cdf([bximf.min(), bximf.max()], *popt_bx)
bx_samples = bimodal_johnsonsu_ppf(c_lo_bx + u[:, 2] * (c_hi_bx - c_lo_bx), *popt_bx)

# IMF By: column 3
c_lo_by, c_hi_by = bimodal_johnsonsu_cdf([byimf.min(), byimf.max()], *popt_by)
by_samples = bimodal_johnsonsu_ppf(c_lo_by + u[:, 3] * (c_hi_by - c_lo_by), *popt_by)

# IMF Bz: column 4
c_lo_bz, c_hi_bz = t.cdf([bzimf.min(), bzimf.max()], *popt_bz)
bz_samples = t.ppf(c_lo_bz + u[:, 4] * (c_hi_bz - c_lo_bz), *popt_bz)

# F10.7: column 5
x_f107 = np.linspace(f107.min(), f107.max(), 20001)
cdf_f107 = bimodal_gamma_cdf(x_f107, *popt_f107)
c_lo_f107, c_hi_f107 = cdf_f107[0], cdf_f107[-1]
f107_samples = np.interp(c_lo_f107 + u[:, 5] * (c_hi_f107 - c_lo_f107), cdf_f107, x_f107)

# ---- Save to NetCDF ----
variables = {
    'swvel': (swvel_samples, 'km/s',  'Solar wind speed'),
    'swden': (swden_samples, 'cm^-3', 'Solar wind density'),
    'bx':    (bx_samples,    'nT',    'IMF Bx (GSM)'),
    'by':    (by_samples,    'nT',    'IMF By (GSM)'),
    'bz':    (bz_samples,    'nT',    'IMF Bz (GSM)'),
    'f107':  (f107_samples,  'sfu',   'F10.7 solar radio flux'),
}

ds = xr.Dataset(
    {name: ('sample', values, {'units': units, 'long_name': long_name})
     for name, (values, units, long_name) in ((v, variables[v]) for v in VARIABLES)},
    attrs={'description': 'Latin hypercube samples of forcing parameters',
           'n_samples': n_samples, 'seed': seed})

ds.to_netcdf(output_file)
