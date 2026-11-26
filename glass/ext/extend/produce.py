import sys
import os
import argparse

# Parse arguments first (RUN_ID seeds numpy below)
parser = argparse.ArgumentParser()
parser.add_argument('--run-id', type=int, default=0)
parser.add_argument('--k-corr', type=int, default=10)
parser.add_argument('--delta-chi', type=float, default=400.0,
                    help='Conditioning window in Mpc/h (default 400). K is computed dynamically per shell '
                         'and --k-corr is ignored. Set to 0 to use a fixed K (--k-corr) instead.')
parser.add_argument('--num-shells', type=int, default=100)
parser.add_argument('--z-max-base', type=float, default=2.0,
                    help='Redshift boundary between the base-simulation shells and '
                         'the generated ladder. The default 2.0 is the boundary '
                         'used in the paper and gives maps bit-identical to it. '
                         'Agora shells reach z~8.6, so higher boundaries (e.g. '
                         'z=3/4/5) are possible there. The number of ladder shells '
                         '(--num-shells) is not changed by this flag, so a higher '
                         'boundary makes each ladder shell thinner (the remaining '
                         'scale-factor range is spread over the same shell count).')
parser.add_argument('--shift', type=float, default=1.0)
parser.add_argument('--nside', type=int, default=2048)
parser.add_argument('--sim-dir', type=str, default=None,
                    help='Full path to the base-simulation directory (overrides --serial), '
                         'e.g. data_gower/sim00230 or a Gower Street runsX/runNNN directory')
parser.add_argument('--suite', type=str, default='gowerstreet',
                    choices=['gowerstreet', 'gowerstreet2', 'cosmogrid', 'agora'],
                    help='Base-simulation suite. Selects the per-suite loader; the core is '
                         'suite-agnostic. cosmogrid requires --sim-dir (a run_NNNN dir). '
                         'gowerstreet2 (Gower Street 2) requires --sim-dir (a run dir). '
                         'agora is a single fixed cosmology (MDPL2/Omori+24): --sim-dir '
                         'optional, defaults to local data_agora/ (mirrors gowerstreet\'s '
                         'data_gower/ convention, see agora.resolve).')
parser.add_argument('--ladder-theory', type=str, default='nonlinear',
                    choices=['linear', 'nonlinear'],
                    help='Theory for the ladder recipe table. nonlinear (default) = keep '
                         'set_for_lmax\'s nonlinear (halofit) spectra; linear = the halofit '
                         'boost switched on by set_for_lmax is forced off.')
parser.add_argument('--ladder-pixwin', action=argparse.BooleanOptionalAction, default=True,
                    help='Imprint the HEALPix pixel window on the ladder recipe cls before '
                         'the lognormal solve (glass discretized_cls convention): ladder '
                         'shells then mimic pixelised data like the base N-body shells. '
                         'On by default; --no-ladder-pixwin switches it off.')
parser.add_argument('--ladder-window-points', type=int, default=1001,
                    help='Largest number of redshift points in a generated shell window '
                         '(default 1001, as in the paper). 0 keeps the GLASS sampling '
                         'dz = 0.001; the last shell reaches z = 1100 and then has several '
                         'hundred thousand points, which makes the CAMB step slow and heavy '
                         'in memory. A tophat window is the same function at any sampling.')
parser.add_argument('--matter-cls-biaskz', action=argparse.BooleanOptionalAction, default=None,
                    help='Total-matter shell spectra (the default): pass a 2D bias table '
                         'b(k,z)=sqrt(P_tot/P_cdm) to every SplinedSourceWindow, so '
                         'CAMB evolves a total-matter counts source per mode (no '
                         'effective-redshift approximation). This is the form of '
                         'glass.ext.camb pull request 23. It is used for every call of '
                         'matter_cls in the run (calibration, ladder recipe, K=0 path). '
                         '--no-matter-cls-biaskz gives cold-dark-matter-only spectra.')
parser.add_argument('--matter-cls-total', action=argparse.BooleanOptionalAction, default=None,
                    help='Second total-matter route, kept for comparison: scale every '
                         'returned pair C^ij by sqrt(R_i R_j), with R_i(l) = P_tot/P_cdm '
                         'evaluated at k=(l+0.5)/chi(zeff_i), z=zeff_i (per-window Limber '
                         'point approximation, accurate to 0.1%% for l in [200,1500]). '
                         'Replaces the default --matter-cls-biaskz. --no-matter-cls-total '
                         'on its own gives cold-dark-matter-only spectra.')
parser.add_argument('--save-shells', action='store_true',
                    help='Debug output: dump the recipe '
                         'table (cls + gls + zeffs) and every generated ladder shell '
                         '(gaussian g and lognormal delta) to <out>/debug_shells/, '
                         'plus four overdensity maps near z = 0.5, 2, 5 and 7 '
                         '(<out>/lognorm_delta_z*.fits). ~2.5 GB at Nside 512 with '
                         '100 shells. The kappa map is the same with or without it.')
parser.add_argument('--serial', type=int, default=None,
                    help='Gower Street at NERSC only: serial number in the suite\'s mapping CSV '
                         '(auto-set from SLURM_ARRAY_TASK_ID if not given). Elsewhere use --sim-dir.')
parser.add_argument('--out', type=str, default=None,
                    help='Output directory (default: auto-derived production_runs/grid_... name)')
parser.add_argument('--tag', type=str, default='',
                    help='Optional suffix appended to output directory name (e.g. test, v2)')
parser.add_argument('--autocal', action=argparse.BooleanOptionalAction, default=False,
                    help='Auto-calibrate A_s with an empirical tuning loop that matches the mean '
                         'amplitude of the last base shells. Off by default: the run uses the '
                         'simulation\'s stated A_s (mapping file dNormalization) with the full '
                         'cosmology, since the tuning loop can absorb a cosmology mismatch (e.g. '
                         'in w) differently per simulation.')
args = parser.parse_args()

if args.matter_cls_total and args.matter_cls_biaskz:
    raise SystemExit(
        "--matter-cls-total and --matter-cls-biaskz are mutually exclusive: both give "
        "total-matter shell spectra and combining them would apply the P_tot/P_cdm "
        "ratio twice. Pick one.")
# b(k,z) unless --matter-cls-total, --no-matter-cls-total or --no-matter-cls-biaskz
# was given; the last two give cold-dark-matter-only spectra
if args.matter_cls_biaskz is None:
    args.matter_cls_biaskz = args.matter_cls_total is None
args.matter_cls_total = bool(args.matter_cls_total)

RUN_ID = args.run_id
if args.run_id == 0:
    RUN_ID = int(os.environ.get('SLURM_ARRAY_TASK_ID', 0))

# Resolve serial: explicit arg > SLURM_ARRAY_TASK_ID > None
_SERIAL = args.serial if args.serial is not None else int(os.environ.get('SLURM_ARRAY_TASK_ID', 0)) or None

# Set seed before numpy
import numpy as np
np.random.seed(42 + RUN_ID)

from glass.ext.extend.loaders.gowerstreet import (
    load_gowerstreet_cosmology, load_simulation_robust, resolve_serial)
from glass.ext.extend.theory import setup_camb_from_cosmology

# Now other imports
import healpy as hp
import camb
import glass.ext.camb
import glass.ext.pkdgrav
import glass.fields
import glass.lensing
import cosmology.compat.camb
import collections
from glass.ext.extend.sampler import (generate_next_shell_conditional, gaussian_from_shell,
                              get_gl_index, scale_factor_grid, shell_alm)
from transformcl import cltovar
import gc
import time
import logging

# ==============================================================================
# 0. CONFIGURATION (from args)
# ==============================================================================
N_REALIZATIONS = 1
NSIDE = args.nside
NUM_NEW_SHELLS = args.num_shells
K_CORRELATION_LENGTH = args.k_corr
DELTA_CHI_MPC = args.delta_chi if args.delta_chi and args.delta_chi > 0 else None  # None → fixed K mode
DELTA_CHI_MODE = DELTA_CHI_MPC is not None
SHIFT_VAL = args.shift
LADDER_THEORY = args.ladder_theory
LADDER_PIXWIN = args.ladder_pixwin
LADDER_WINDOW_POINTS = args.ladder_window_points
SAVE_SHELLS = args.save_shells
MATTER_CLS_TOTAL = args.matter_cls_total
MATTER_CLS_BIASKZ = args.matter_cls_biaskz

# Resolve simulation directory (priority: --sim-dir > --serial/SLURM_ARRAY_TASK_ID)
SUITE = args.suite
if SUITE == 'cosmogrid':
    if args.sim_dir is None:
        raise SystemExit("--suite cosmogrid requires --sim-dir (a CosmoGrid run_NNNN dir); "
                         "serial/CSV resolution is Gower Street-only")
    from glass.ext.extend.loaders import cosmogrid as _cg
    SIM_BASE_DIR, SIM_NAME = _cg.resolve(args.sim_dir)
elif SUITE == 'gowerstreet2':
    if args.sim_dir is None:
        raise SystemExit("--suite gowerstreet2 requires --sim-dir (a Gower Street 2 run "
                         "dir); serial/CSV resolution is Gower Street-only")
    from glass.ext.extend.loaders import gowerstreet2 as _gs2
    SIM_BASE_DIR, SIM_NAME = _gs2.resolve(sim_dir=args.sim_dir)
elif SUITE == 'agora':
    # Agora is a single fixed cosmology: --sim-dir is optional (unlike cosmogrid),
    # falling back to the local data_agora/ convention (agora.resolve mirrors
    # gowerstreet's "explicit dir > local data_gower" priority).
    from glass.ext.extend.loaders import agora as _agora
    SIM_BASE_DIR, SIM_NAME = _agora.resolve(sim_dir=args.sim_dir)
elif args.sim_dir is not None:
    SIM_BASE_DIR = args.sim_dir
    SIM_NAME = os.path.basename(SIM_BASE_DIR)
elif _SERIAL is not None:
    SIM_BASE_DIR, SIM_NAME = resolve_serial(_SERIAL)
else:
    raise SystemExit("no simulation given: pass --sim-dir (or --serial for the Gower "
                     "Street mapping CSV)")
SIM_CONTROL_PATH = os.path.join(SIM_BASE_DIR, "control.par")

# Output dir encodes grid params (or --out overrides entirely).
# Naming rule: the suite name always leads, then only deviations from the
# defaults are encoded (shift appears only when != 1.0).
_mode = f"dchi{int(DELTA_CHI_MPC)}" if DELTA_CHI_MODE else f"k{K_CORRELATION_LENGTH}"
_parts = [SUITE, f"grid_{NSIDE}", _mode, f"sh{NUM_NEW_SHELLS}"]
if SHIFT_VAL != 1.0:
    _parts.append(f"shift{SHIFT_VAL}")
_parts.append(SIM_NAME)
OUTPUT_DIR = "production_runs/" + "_".join(_parts)
if args.out:
    OUTPUT_DIR = args.out
if args.tag:
    OUTPUT_DIR += f"_{args.tag}"

LMAX_CAMB = 2 * NSIDE
LMAX_MAP = 2 * NSIDE - 1
Z_MAX_BASE = args.z_max_base   # set by --z-max-base (default 2.0)
Z_MAX_LADDER = 1100.0

os.makedirs(OUTPUT_DIR, exist_ok=True)

# Logging setup
log_file = os.path.join(OUTPUT_DIR, "production_run.log")
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s: %(message)s",
    handlers=[logging.StreamHandler(), logging.FileHandler(log_file)]
)
logger = logging.getLogger(__name__)

logger.info(' '.join(sys.argv))
logger.info(f"Grid params: K={K_CORRELATION_LENGTH}, SHELLS={NUM_NEW_SHELLS}, SHIFT={SHIFT_VAL}, NSIDE={NSIDE}")

# ------------------------------------------------------------------------------
# --matter-cls-total: second route to total-matter shell spectra (the default
# is --matter-cls-biaskz, below).
# The validation benchmark is total matter (cold dark matter, baryons and
# massive neutrinos), so the shell spectra are total matter too. Every pair
# returned by matter_cls is scaled by sqrt(R_i R_j), R_i(l) = P_tot/P_cdm at
# k=(l+0.5)/chi(zeff_i), z=zeff_i. This agrees with the total-matter spectrum
# to 0.1 per cent for 200 <= l <= 1500. It is used for every call of matter_cls
# in the run. Interpolators are cached per cosmology.
# ------------------------------------------------------------------------------
if MATTER_CLS_TOTAL:
    _MCT_ORIG_MATTER_CLS = glass.ext.camb.matter_cls
    _MCT_CACHE = {}

    def _mct_machinery(pars):
        """P_tot/P_cdm interpolators + background for the cosmology in `pars`."""
        # Ratio flavour follows pars.NonLinear exactly like matter_cls does
        # (any NonLinear != none returns halofit-boosted source cls).
        nonlinear = pars.NonLinear != camb.model.NonLinear_none
        key = (float(pars.InitPower.As), float(pars.InitPower.ns),
               float(pars.ombh2), float(pars.omch2), float(pars.omnuh2),
               float(pars.H0), bool(nonlinear))
        if key not in _MCT_CACHE:
            t0 = time.perf_counter()
            kw = dict(zmin=0.0, zmax=Z_MAX_LADDER, nz_step=150, kmax=12.0,
                      nonlinear=nonlinear, hubble_units=False, k_hunit=False)
            PK_tot = camb.get_matter_power_interpolator(
                pars, var1='delta_tot', var2='delta_tot', **kw)
            PK_cdm = camb.get_matter_power_interpolator(
                pars, var1='delta_cdm', var2='delta_cdm', **kw)
            bg = camb.get_background(pars)
            logger.info(f"  [matter-cls-total] built P_tot/P_cdm interpolators "
                        f"({'nonlinear' if nonlinear else 'linear'}, "
                        f"As={key[0]:.4e}) in {time.perf_counter() - t0:.1f}s")
            _MCT_CACHE[key] = (PK_tot, PK_cdm, bg)
        return _MCT_CACHE[key]

    def _mct_matter_cls(pars, lmax, ws, **kwargs):
        """matter_cls wrapper: post-scale every pair C^ij by sqrt(R_i R_j)."""
        cls = _MCT_ORIG_MATTER_CLS(pars, lmax, ws, **kwargs)
        PK_tot, PK_cdm, bg = _mct_machinery(pars)
        ells = np.arange(lmax + 1, dtype=float)
        Rs = []
        for w in ws:
            zeff = float(w.zeff)
            if zeff <= 1e-3:
                Rs.append(np.ones(lmax + 1))
                continue
            chi = float(bg.comoving_radial_distance(zeff))
            k = np.clip((ells + 0.5) / chi, 2e-4, 11.5)
            Rs.append(PK_tot.P(zeff, k, grid=False)
                      / PK_cdm.P(zeff, k, grid=False))
        n = len(ws)
        out = []
        idx = 0
        for i in range(1, n + 1):        # mirror matter_cls output ordering:
            for j in range(i, 0, -1):    # i outer 1..n, j = i..1
                cl = np.array(cls[idx], dtype=float)
                fac = np.sqrt(Rs[i - 1] * Rs[j - 1])
                m = min(len(cl), lmax + 1)
                cl[:m] *= fac[:m]
                out.append(cl)
                idx += 1
        Rmat = np.asarray(Rs)
        # k=(l+0.5)/chi grows for low-z windows at high l; warn when it
        # approaches the interpolator kmax=12 (the clip at 11.5 then holds R
        # at its high-k plateau, which is flat there).
        chi_min = min(float(bg.comoving_radial_distance(float(w.zeff)))
                      for w in ws if float(w.zeff) > 1e-3)
        k_eval_max = (lmax + 0.5) / chi_min
        if k_eval_max > 9.6:
            logger.warning(f"  [matter-cls-total] max k evaluated "
                           f"{k_eval_max:.2f}/Mpc approaches interpolator "
                           f"kmax=12; R held at its plateau beyond clip 11.5")
        logger.info(f"  [matter-cls-total] rescaled {n} window(s), "
                    f"R range [{Rmat.min():.4f}, {Rmat.max():.4f}], "
                    f"zeff [{min(float(w.zeff) for w in ws):.2f}, "
                    f"{max(float(w.zeff) for w in ws):.2f}], "
                    f"max k evaluated {k_eval_max:.3f}/Mpc")
        return out

    glass.ext.camb.matter_cls = _mct_matter_cls
    logger.info("[matter-cls-total] total-matter shell spectra for every matter_cls "
                "call: all pairs scaled by sqrt(R_i R_j)")

# ------------------------------------------------------------------------------
# --matter-cls-biaskz (default): the form of glass.ext.camb pull request 23.
# CAMB gets a 2D bias table b(k,z) = sqrt(P_tot/P_cdm) on every
# SplinedSourceWindow: the counts source becomes clxc*b, a total-matter tracer
# evolved per mode by CAMB itself (no effective-redshift approximation). The
# function below is glass.ext.camb.matter_cls with bias_kz added, and it is
# used for every call of matter_cls in the run.
# ------------------------------------------------------------------------------
if MATTER_CLS_BIASKZ:
    import warnings as _bkz_warnings

    # The two functions below follow glass.ext.camb pull request 23 at commit
    # dcccd9b statement for statement (same wavenumber grid, same redshift
    # sampling, same evaluation of the ratio, same CAMB calls), so the shell
    # spectra are bit-identical to the pull request for the same CAMB version.
    # Keep them in step with the pull request; when it is released, call
    # glass.ext.camb directly and remove them.

    # wavenumbers of the bias tables; CAMB sets the bias to zero outside the
    # table, so the range must cover every wavenumber that CAMB requests
    _BKZ_KGRID = np.geomspace(1e-7, 1e4, 331)

    def _bkz_total_matter_bias(pars, ws):
        """Bias of total matter against cold dark matter for each window.

        The bias is a ratio of linear spectra, from a single CAMB run. CAMB
        applies the same nonlinear correction to every variable, so it would
        cancel in the ratio.
        """
        t0 = time.perf_counter()
        zmax = max(float(np.max(za)) for za, _, _ in ws)
        zs = np.exp(np.log(zmax + 1)*np.linspace(0, 1, 150)) - 1
        pars = pars.copy()
        pars.set_matter_power(redshifts=zs, kmax=12.0, silent=True)
        pars.NonLinear = camb.model.NonLinear_none
        results = camb.get_results(pars)
        kw = dict(nonlinear=False, hubble_units=False, k_hunit=False)
        pk_tot = results.get_matter_power_interpolator(
            var1='delta_tot', var2='delta_tot', **kw)
        pk_cdm = results.get_matter_power_interpolator(
            var1='delta_cdm', var2='delta_cdm', **kw)

        # constant continuation outside the range of the interpolators
        k = np.clip(_BKZ_KGRID, 2e-4, 11.5)

        biases = []
        bmin, bmax = np.inf, -np.inf
        for za, _, _ in ws:
            b = np.sqrt(pk_tot.P(za, k)/pk_cdm.P(za, k))
            bmin, bmax = min(bmin, float(b.min())), max(bmax, float(b.max()))
            biases.append(dict(k_bias=_BKZ_KGRID, bias_kz=np.ascontiguousarray(b.T)))
        logger.info(f"  [matter-cls-biaskz] linear P_tot/P_cdm bias tables for "
                    f"{len(biases)} window(s) from one CAMB run in "
                    f"{time.perf_counter() - t0:.1f}s, b range [{bmin:.4f}, {bmax:.4f}]")
        return biases

    def _bkz_matter_cls(pars, lmax, ws, *, limber=False, limber_lmin=100):
        """glass.ext.camb.matter_cls of pull request 23: bias_kz = sqrt(P_tot/P_cdm)."""
        biases = _bkz_total_matter_bias(pars, ws)

        # make a copy of input parameters so we can set the things we need
        pars = pars.copy()

        # set up parameters for angular power spectra
        pars.WantTransfer = False
        pars.WantCls = True
        pars.Want_CMB = False
        pars.min_l = 1
        pars.set_for_lmax(lmax)

        # set up parameters to only compute the intrinsic matter cls
        pars.SourceTerms.limber_windows = limber
        pars.SourceTerms.limber_phi_lmin = limber_lmin
        pars.SourceTerms.counts_density = True
        pars.SourceTerms.counts_redshift = False
        pars.SourceTerms.counts_lensing = False
        pars.SourceTerms.counts_velocity = False
        pars.SourceTerms.counts_radial = False
        pars.SourceTerms.counts_timedelay = False
        pars.SourceTerms.counts_ISW = False
        pars.SourceTerms.counts_potential = False
        pars.SourceTerms.counts_evolve = False

        sources = []
        for (za, wa, _), bias in zip(ws, biases):
            s = camb.sources.SplinedSourceWindow(z=za, W=wa, **bias)
            sources.append(s)
        pars.SourceWindows = sources

        n = len(sources)
        cls = camb.get_results(pars).get_source_cls_dict(lmax=lmax, raw_cl=True)

        for i in range(1, n + 1):
            if np.any(cls[f'W{i}xW{i}'] < 0):
                _bkz_warnings.warn(
                    f'negative auto-correlation in shell {i}; improve accuracy?')

        logger.info(f"  [matter-cls-biaskz] {n} window(s) with 2D bias table")
        return [cls[f'W{i}xW{j}'] for i in range(1, n + 1)
                for j in range(i, 0, -1)]

    glass.ext.camb.matter_cls = _bkz_matter_cls
    logger.info("[matter-cls-biaskz] total-matter shell spectra for every matter_cls "
                "call: counts source with b(k,z) = sqrt(P_tot/P_cdm) per mode")

# ==============================================================================
# AUTO-CALIBRATION (Amplitude Tuning)
# ==============================================================================
def auto_calibrate_tuning(base_shells, base_shell_windows, base_indices, pars, nside, lmax):
    """
    Iteratively tunes As to match the average amplitude of the last N shells.
    Starting from simulation A_s, fine-tunes to account for numerical differences.
    """
    logger.info("--- AUTO-CALIBRATION STARTED ---")
    
    # Select reference shells
    num_avg = 20
    safe_num = min(num_avg, len(base_shells))
    ref_relative_indices = list(range(-safe_num, 0))
    
    logger.info(f"  Averaging over last {safe_num} shells to suppress cosmic variance.")

    # Get current A_s
    current_As = pars.InitPower.As
    logger.info(f"  Starting A_s from simulation: {current_As:.6e}")
    
    # Measurement band
    band = slice(50, 500)
    cls_data_band = []
    active_windows = []
    
    for i in ref_relative_indices:
        cl_meas = hp.anafast(base_shells[i], lmax=lmax)
        cls_data_band.append(np.mean(cl_meas[band]))
        active_windows.append(base_shell_windows[base_indices[i]])
        
    mean_cl_data = np.mean(cls_data_band)
    logger.info(f"  Target Data Amplitude: {mean_cl_data:.3e}")

    # Iterative tuning
    tolerance = 0.01
    logger.info("  Calibration theory mode: linear")
    for iteration in range(4):
        # ns re-passed: set_params(As only) silently resets ns to 0.96
        pars.InitPower.set_params(As=current_As, ns=pars.InitPower.ns)
        cls_theory_band = []
        wl = hp.pixwin(nside, lmax=lmax)

        for w in active_windows:
            cl_theo = glass.ext.camb.matter_cls(pars, lmax, [w])[0]
            cl_pix = cl_theo * (wl**2)
            cls_theory_band.append(np.mean(cl_pix[band]))

        mean_cl_theory = np.mean(cls_theory_band)

        if mean_cl_theory == 0:
            logger.error("Theory calculation returned zeros. Check CAMB setup.")
            break

        ratio = mean_cl_data / mean_cl_theory
        logger.info(f"  Iter {iteration+1}: Ratio={ratio:.4f} (As={current_As:.3e})")

        if abs(ratio - 1.0) < tolerance:
            logger.info("  -> Converged.")
            break
        current_As = current_As * ratio

    return pars


# ==============================================================================
# MAIN EXECUTION
# ==============================================================================
if __name__ == "__main__":
    overall_start = time.perf_counter()
    logger.info("=" * 70)
    logger.info("glass-extend-produce: production run (full cosmology matching)")
    logger.info("=" * 70)
    logger.info(f"Simulation: {SIM_NAME}")
    logger.info(f"Output: {OUTPUT_DIR}")

    # =========================================================================
    # 1. LOAD BASE-SIMULATION COSMOLOGY
    # =========================================================================
    logger.info(f"\n[1] Loading base-simulation cosmology (suite: {SUITE})...")
    if SUITE == 'cosmogrid':
        from glass.ext.extend.loaders.cosmogrid import load_cosmogrid_cosmology
        base_cosmo = load_cosmogrid_cosmology(SIM_BASE_DIR)
    elif SUITE == 'gowerstreet2':
        from glass.ext.extend.loaders.gowerstreet2 import load_gowerstreet2_cosmology
        base_cosmo = load_gowerstreet2_cosmology(SIM_BASE_DIR)
    elif SUITE == 'agora':
        from glass.ext.extend.loaders.agora import load_agora_cosmology
        base_cosmo = load_agora_cosmology()   # single fixed cosmology, no sim_dir arg
    else:
        base_cosmo = load_gowerstreet_cosmology(SIM_BASE_DIR)
    
    logger.info("  Extracted parameters:")
    logger.info(f"    h        = {base_cosmo['h']:.6f}")
    logger.info(f"    Ω_b      = {base_cosmo['omega_b']}")
    logger.info(f"    Ω_cdm    = {base_cosmo['omega_cdm']}")
    logger.info(f"    A_s      = {base_cosmo['A_s']:.6e}")
    logger.info(f"    n_s      = {base_cosmo['n_s']:.6f}")
    logger.info(f"    σ_8      = {base_cosmo['sigma8']}" if base_cosmo['sigma8'] else "    σ_8      = (not in file)")
    logger.info(f"    N_eff    = {base_cosmo['N_eff']:.3f}")
    logger.info(f"    Σm_ν     = {base_cosmo['mnu']:.4f} eV")
    logger.info(f"    w0       = {base_cosmo['w0']:.3f}")
    logger.info(f"    Box      = {base_cosmo['box_size']} Mpc/h")
    logger.info(f"    N_grid   = {base_cosmo['n_grid']}")

    # =========================================================================
    # 2. SETUP CAMB WITH MATCHED COSMOLOGY
    # =========================================================================
    logger.info("\n[2] Setting up CAMB with matched cosmology...")
    pars = setup_camb_from_cosmology(base_cosmo, LMAX_CAMB)
    
    # Verify sigma8
    results = camb.get_results(pars)
    sigma8_computed = results.get_sigma8_0()
    logger.info(f"  CAMB computed σ_8 = {sigma8_computed:.6f}")
    if base_cosmo['sigma8']:
        diff_pct = abs(sigma8_computed - base_cosmo['sigma8']) / base_cosmo['sigma8'] * 100
        logger.info(f"  Simulation σ_8    = {base_cosmo['sigma8']:.6f}")
        logger.info(f"  Relative diff     = {diff_pct:.3f}%")

    # =========================================================================
    # 3. LOAD SIMULATION DATA
    # =========================================================================
    logger.info("\n[3] Loading simulation shells...")
    load_start = time.perf_counter()
    try:
        if SUITE == 'cosmogrid':
            from glass.ext.extend.loaders.cosmogrid import load_simulation as _load_cg
            sim, cosmo_sim, base_shell_windows, base_shells, base_indices = _load_cg(
                SIM_BASE_DIR, Z_MAX_BASE, NSIDE
            )
        elif SUITE == 'gowerstreet2':
            from glass.ext.extend.loaders.gowerstreet2 import load_simulation_robust as _load_gs2
            sim, cosmo_sim, base_shell_windows, base_shells, base_indices = _load_gs2(
                SIM_CONTROL_PATH, Z_MAX_BASE, NSIDE
            )
        elif SUITE == 'agora':
            from glass.ext.extend.loaders.agora import load_shells as _load_agora_shells
            sim, cosmo_sim, base_shell_windows, base_shells, base_indices = _load_agora_shells(
                SIM_BASE_DIR, Z_MAX_BASE, NSIDE
            )
        else:
            sim, cosmo_sim, base_shell_windows, base_shells, base_indices = load_simulation_robust(
                SIM_CONTROL_PATH, Z_MAX_BASE, NSIDE
            )
    except (ValueError, FileNotFoundError) as e:
        logger.error(f"Skipping simulation: {e}")
        sys.exit(1)  # Exit cleanly so job array continues to next sim
    # =========================================================================
    # 4. AMPLITUDE: mapping file A_s (default) or --autocal tuning loop
    # =========================================================================
    if not args.autocal:
        logger.info("\n[4] Skipping auto-calibration, using mapping file A_s directly.")
        logger.info(f"  A_s from dNormalization: {base_cosmo['A_s']:.6e}")
        pars.InitPower.set_params(As=base_cosmo['A_s'], ns=base_cosmo['n_s'])
        # A_s unchanged from step [2]: reuse sigma8 already computed there
        final_sigma8 = sigma8_computed
    else:
        logger.info("\n[4] Auto-calibrating amplitude...")
        pars = auto_calibrate_tuning(
            base_shells, base_shell_windows, base_indices, pars, NSIDE, LMAX_CAMB
        )
        final_sigma8 = camb.get_results(pars).get_sigma8_0()

    final_As = pars.InitPower.As
    logger.info(f"  -> Final A_s: {final_As:.6e}")
    logger.info(f"  -> Final σ_8: {final_sigma8:.4f}")

    # =========================================================================
    # 5. SETUP LADDER
    # =========================================================================
    logger.info("\n[5] Setting up conditional sampling ladder...")
    setup_start = time.perf_counter()
    # NUM_NEW_SHELLS (--num-shells) is not scaled with --z-max-base: raising the
    # base/ladder boundary shrinks the remaining scale-factor range the ladder has
    # to cover (Z_MAX_BASE -> Z_MAX_LADDER=1100) while the shell count stays fixed,
    # so each ladder shell gets thinner (in comoving distance) at a higher
    # boundary. Raise --num-shells separately to keep the ladder shells at
    # roughly their default thickness.
    zgrid_ladder = scale_factor_grid(Z_MAX_BASE, Z_MAX_LADDER, num=NUM_NEW_SHELLS)

    if DELTA_CHI_MODE:
        # Estimate max K from the actual shell spacing at the top of the base shells
        # Shells are uniform in scale factor so spacing in chi grows with z
        chi_base_top = np.array([
            results.comoving_radial_distance(base_shell_windows[i].zeff) * base_cosmo['h']
            for i in base_indices[-6:]
        ])
        avg_spacing_base = np.mean(np.diff(chi_base_top))
        MAX_K_DCHI = max(1, int(np.ceil(DELTA_CHI_MPC / avg_spacing_base)) + 2)
        reference_shells_idx = base_indices[-MAX_K_DCHI:]
        logger.info(f"  delta_chi mode: {DELTA_CHI_MPC} Mpc/h, avg base shell spacing at the boundary: {avg_spacing_base:.1f} Mpc/h, MAX_K={MAX_K_DCHI}")
    elif K_CORRELATION_LENGTH == 0:
        logger.info(f"  K=0 mode: Independent shell generation")
        # For K=0, we don't need full covariance - just use last base shell as anchor
        reference_shells_idx = base_indices[-1:]  # Just one shell
        logger.info(f"  Using single reference shell (index {reference_shells_idx[0]})")
    else:
        reference_shells_idx = base_indices[-K_CORRELATION_LENGTH:]
        logger.info(f"  K={K_CORRELATION_LENGTH} mode: Using {len(reference_shells_idx)} conditioning shells")

    zgrid_active = np.unique(np.concatenate([
        [base_shell_windows[i].za.min() for i in reference_shells_idx],
        zgrid_ladder
    ]))
    shells_active = glass.tophat_windows(zgrid_active)
    if LADDER_WINDOW_POINTS:
        # Same edges, same effective redshift, fewer points: CAMB builds one b(k,z) table row per point.
        _n_before = sum(len(w.za) for w in shells_active)
        shells_active = [
            w if len(w.za) <= LADDER_WINDOW_POINTS else glass.RadialWindow(
                np.linspace(w.za[0], w.za[-1], LADDER_WINDOW_POINTS),
                np.ones(LADDER_WINDOW_POINTS), w.zeff)
            for w in shells_active
        ]
        logger.info(f"  [ladder-window-points] at most {LADDER_WINDOW_POINTS} redshift points per window: "
                    f"{_n_before} -> {sum(len(w.za) for w in shells_active)} points in {len(shells_active)} windows")

    # Compute theoretical covariances via CAMB
    pars.set_for_lmax(LMAX_CAMB, lens_potential_accuracy=1.0)
    # set_for_lmax with lens_potential_accuracy>0 silently flips pars.NonLinear
    # to NonLinear_lens, so matter_cls would return halofit-boosted shell spectra
    # (z~2 shells carry x1.86 the linear power at ell in [1500,2000]). With
    # --ladder-theory linear the halofit boost is forced off; the default
    # nonlinear keeps set_for_lmax's state
    # (guarded by tests/test_regressions.py).
    if LADDER_THEORY == 'linear':
        pars.NonLinear = camb.model.NonLinear_none
    else:
        logger.info("  [ladder-theory] nonlinear ladder recipe (set_for_lmax state kept)")
    cls_lognormal = glass.ext.camb.matter_cls(pars, LMAX_CAMB, shells_active)

    if LADDER_PIXWIN:
        # glass's own discretisation step (fields.py discretized_cls): cls x W_l^2
        # before the lognormal solve, so ladder shells mimic pixelised data exactly
        # like standard glass shells (and like the base N-body maps).
        cls_lognormal = glass.fields.discretized_cls(cls_lognormal, nside=NSIDE)
        logger.info(f"  [ladder-pixwin] pw^2(NSIDE={NSIDE}) imprinted on the ladder "
                    f"recipe (glass discretized_cls convention)")
    # The sampler only ever asks for pairs of shells inside the conditioning window. The Gaussian
    # solve runs pair by pair on one core, so the pairs further apart than the window are left
    # out (glass skips an empty spectrum). The spectra that are kept are solved exactly as before.
    # With --save-shells the full table is kept, because the recipe dump needs every pair.
    if not SAVE_SHELLS:
        _ncorr = MAX_K_DCHI if DELTA_CHI_MODE else K_CORRELATION_LENGTH
        _n_act = len(shells_active)
        _kept = 0
        for _i in range(_n_act):
            for _j in range(_i + 1):
                if _i - _j > _ncorr:
                    _gi = get_gl_index(_i, _j, _n_act)
                    cls_lognormal[_gi] = cls_lognormal[_gi][:0]
                else:
                    _kept += 1
        logger.info(f"  [ladder] Gaussian solve for {_kept} of {_n_act * (_n_act + 1) // 2} shell pairs "
                    f"(pairs within {_ncorr} shells; the others are never used)")
    # Convert to Gaussian spectra for lognormal fields
    lognormal_fields = glass.fields.lognormal_fields(shells_active, shift=lambda z: SHIFT_VAL)
    gls_gaussian_tuned = glass.fields.solve_gaussian_spectra(lognormal_fields, cls_lognormal)

    if SAVE_SHELLS:
        # Dump the recipe exactly as the sampler will consume it
        _dbg = os.path.join(OUTPUT_DIR, 'debug_shells')
        os.makedirs(_dbg, exist_ok=True)
        np.savez(os.path.join(_dbg, 'recipe.npz'),
                 cls=np.vstack([np.asarray(c) for c in cls_lognormal]),
                 gls=np.vstack([np.asarray(g_) for g_ in gls_gaussian_tuned]),
                 zeffs=np.array([w.zeff for w in shells_active]),
                 n_active=len(shells_active))
        logger.info(f"  [save-shells] recipe table dumped to {_dbg}/recipe.npz")
    
    # Precompute comoving distances for all active shells (Mpc/h), used in delta_chi mode
    if DELTA_CHI_MODE:
        chi_active = np.array([
            results.comoving_radial_distance(s.zeff) * base_cosmo['h']
            for s in shells_active
        ])
        logger.info(f"  chi_active range: {chi_active[0]:.0f} – {chi_active[-1]:.0f} Mpc/h")

    logger.info(f"  -> Ladder setup in {time.perf_counter()-setup_start:.2f}s")

    # =========================================================================
    # 6. PRODUCTION LOOP
    # =========================================================================
    logger.info(f"\n[6] Starting {N_REALIZATIONS} realizations...")
    
    # Pre-calc base window in Gaussian space
    effective_k_init = MAX_K_DCHI if DELTA_CHI_MODE else K_CORRELATION_LENGTH
    base_window_gaussian = []
    for i in range(1, effective_k_init + 1):
        delta = base_shells[-i]
        g = gaussian_from_shell(delta, SHIFT_VAL)
        g = g - np.mean(g)
        base_window_gaussian.insert(0, g.astype(np.float32))

    # Build full window list
    if K_CORRELATION_LENGTH == 0 and not DELTA_CHI_MODE:
        # K=0: base shells + ladder shells (skip the reference shell in active)
        full_window_list = [base_shell_windows[i] for i in base_indices] + \
                        [shells_active[1 + i] for i in range(NUM_NEW_SHELLS)]
        logger.info(f"  Full window list: {len(base_shells)} base + {NUM_NEW_SHELLS} ladder = {len(full_window_list)} shells")
    else:
        # K>0 or delta_chi: base shells + ladder shells (offset by effective_k_init conditioning shells)
        full_window_list = [base_shell_windows[i] for i in base_indices] + \
                        [shells_active[effective_k_init + i] for i in range(NUM_NEW_SHELLS)]

    for run_id in range(N_REALIZATIONS):
        run_start = time.perf_counter()
        logger.info(f"\n--- Run {run_id + 1}/{N_REALIZATIONS} ---")
        
        # Setup Lensing
        cosmo_lens = cosmology.compat.camb.Cosmology(camb.get_background(pars))
        mpc = glass.lensing.MultiPlaneConvergence(cosmo_lens)

        # sliding_window: size = MAX_K_DCHI in delta_chi mode, K in k mode
        sliding_window_maxlen = MAX_K_DCHI if DELTA_CHI_MODE else K_CORRELATION_LENGTH

        # Add Base Shells
        add_base_start = time.perf_counter()
        # --save-shells: base shells closest to z = 0.5 and 2 are also written out
        _base_zeffs = np.array([base_shell_windows[idx].zeff for idx in base_indices])
        _lognorm_base_targets = {tz: int(np.argmin(np.abs(_base_zeffs - tz))) for tz in [0.5, 2.0]}
        _lognorm_base_save = {v: k for k, v in _lognorm_base_targets.items()}  # idx -> z_target
        for i, delta in enumerate(base_shells):
            mpc.add_window(delta, full_window_list[i])
            if SAVE_SHELLS and i in _lognorm_base_save:
                shell_z = base_shell_windows[base_indices[i]].zeff
                fname = os.path.join(OUTPUT_DIR, f'lognorm_delta_z{_lognorm_base_save[i]:.1f}.fits')
                hp.write_map(fname, delta, overwrite=True)
                logger.info(f"  Saved base shell z={shell_z:.3f} → {fname}")
        logger.info(f"  Added base shells in {time.perf_counter()-add_base_start:.2f}s")
            
        # Generate Ladder
        sliding_window = collections.deque(base_window_gaussian, maxlen=sliding_window_maxlen)
        # Harmonic coefficients of the window shells, computed once per shell and kept alongside it
        # (the same numbers as transforming every window shell again for every new shell).
        _conditional = DELTA_CHI_MODE or K_CORRELATION_LENGTH > 0
        sliding_alms = collections.deque(
            [shell_alm(_g, gls_gaussian_tuned) for _g in sliding_window] if _conditional else [],
            maxlen=sliding_window_maxlen)
        
        # Pass to conditional sampler
        for i in range(NUM_NEW_SHELLS):
            shell_start = time.perf_counter()
            
            curr_idx = effective_k_init + i
            
            if K_CORRELATION_LENGTH == 0 and not DELTA_CHI_MODE:
                # K=0: Independent generation - compute only auto-spectrum
                logger.info(f"    Shell {i+1}/{NUM_NEW_SHELLS} (K=0: independent)")

                # Get just this shell's window
                shell_window = shells_active[1 + i]  # [0] is anchor, [1+] are ladder

                # Compute only auto-spectrum (no cross-correlations)
                cl_auto = glass.ext.camb.matter_cls(pars, LMAX_CAMB, [shell_window])[0]
                if LADDER_PIXWIN:
                    cl_auto = glass.fields.discretized_cls([cl_auto], nside=NSIDE)[0]

                # Solve for Gaussian spectrum
                lognormal_field = glass.fields.lognormal_fields([shell_window], shift=lambda z: SHIFT_VAL)
                gls_gaussian = glass.fields.solve_gaussian_spectra(lognormal_field, [cl_auto])

                # Generate independent Gaussian field
                g = hp.synalm(gls_gaussian[0], lmax=LMAX_MAP, new=True)
                g = hp.alm2map(g, nside=NSIDE, lmax=LMAX_MAP).astype(np.float32)
                g = g - np.mean(g)

            elif DELTA_CHI_MODE:
                # delta_chi mode: compute K dynamically from actual comoving distances
                chi_curr = chi_active[curr_idx]
                k_dynamic = 0
                for back in range(1, curr_idx + 1):
                    if (chi_curr - chi_active[curr_idx - back]) >= DELTA_CHI_MPC:
                        break
                    k_dynamic = back
                k_dynamic = max(1, min(k_dynamic, len(sliding_window)))
                step_indices = list(range(curr_idx - k_dynamic, curr_idx + 1))
                conditioning_shells = list(sliding_window)[-k_dynamic:]
                conditioning_alms = list(sliding_alms)[-k_dynamic:]
                logger.info(f"    Shell {i+1}/{NUM_NEW_SHELLS} (delta_chi={DELTA_CHI_MPC:.0f} Mpc/h, K_dynamic={k_dynamic}, chi={chi_curr:.0f} Mpc/h)")
                g = generate_next_shell_conditional(
                    conditioning_shells, gls_gaussian_tuned, step_indices,
                    previous_alms=conditioning_alms
                ).astype(np.float32)

            else:
                # K>0: fixed-K conditional sampling
                step_indices = list(range(curr_idx - K_CORRELATION_LENGTH, curr_idx + 1))
                g = generate_next_shell_conditional(
                    list(sliding_window), gls_gaussian_tuned, step_indices,
                    previous_alms=list(sliding_alms)
                ).astype(np.float32)
            
            sliding_window.append(g)
            if _conditional:
                sliding_alms.append(shell_alm(g, gls_gaussian_tuned))
            
            # Transform to lognormal (same for both)
            gl_idx = get_gl_index(curr_idx, curr_idx, len(shells_active))
            theory_cls = gls_gaussian_tuned[gl_idx]
            var = cltovar(theory_cls)
            # Inverse of g = log(delta + SHIFT_VAL): delta = SHIFT_VAL * expm1(g - var/2).
            delta = (SHIFT_VAL * np.expm1(g - var/2)).astype(np.float32)

            if SAVE_SHELLS:
                # first ladder shells near z = 5 and 7, as full-sky maps
                ladder_shell_z = full_window_list[len(base_shells) + i].zeff
                for _tz in [5.0, 7.0]:
                    _lognorm_fname = os.path.join(OUTPUT_DIR, f'lognorm_delta_z{_tz:.1f}.fits')
                    if abs(ladder_shell_z - _tz) < 1.0 and not os.path.exists(_lognorm_fname):
                        hp.write_map(_lognorm_fname, delta, overwrite=True)
                        logger.info(f"  Saved ladder shell z={ladder_shell_z:.2f} → {_lognorm_fname}")
                _dbg = os.path.join(OUTPUT_DIR, 'debug_shells')
                np.save(os.path.join(_dbg, f'shell_{curr_idx:03d}_g.npy'),
                        g.astype(np.float32))
                np.save(os.path.join(_dbg, f'shell_{curr_idx:03d}_delta.npy'),
                        delta.astype(np.float32))

            mpc.add_window(delta, full_window_list[len(base_shells) + i])
            del delta
            
            logger.info(f"    Shell {i+1}/{NUM_NEW_SHELLS} generated in {time.perf_counter()-shell_start:.2f}s")
                
        # Save
        save_start = time.perf_counter()
        mpc.add_plane(np.zeros_like(base_shells[0]), zsrc=Z_MAX_LADDER)
        kappa = mpc.kappa.astype(np.float32)
        fmap = os.path.join(OUTPUT_DIR, f"kappa_map_{run_id:04d}.fits")
        hp.write_map(fmap, kappa, overwrite=True, dtype=np.float32)
        
        logger.info(f"  Saved map to {fmap} in {time.perf_counter()-save_start:.2f}s")
        
        del kappa, mpc, cosmo_lens
        gc.collect()
        
        logger.info(f"  Run {run_id+1} complete in {time.perf_counter()-run_start:.2f}s ({(time.perf_counter()-run_start)/60:.2f} min)")

    # =========================================================================
    # DONE
    # =========================================================================
    overall_elapsed = time.perf_counter() - overall_start
    logger.info("\n" + "=" * 70)
    logger.info("Production complete")
    logger.info("=" * 70)
    logger.info(f"Total time: {overall_elapsed:.2f}s ({overall_elapsed/60:.1f} min)")
    logger.info(f"Output directory: {OUTPUT_DIR}")
    
    # Save cosmology summary
    cosmo_summary_path = os.path.join(OUTPUT_DIR, "cosmology_used.txt")
    with open(cosmo_summary_path, 'w') as f:
        f.write(f"Simulation: {SIM_NAME}\n")
        f.write(f"Source: {SIM_BASE_DIR}\n")
        f.write("-" * 40 + "\n")
        for k, v in base_cosmo.items():
            f.write(f"{k}: {v}\n")
        f.write("-" * 40 + "\n")
        f.write(f"Final calibrated A_s: {final_As:.6e}\n")
        f.write(f"Final calibrated σ_8: {final_sigma8:.6f}\n")
        f.write(f"autocal: {args.autocal}\n")
        f.write(f"z_max_base: {Z_MAX_BASE}\n")
        f.write(f"ladder_theory: {LADDER_THEORY}\n")
        f.write(f"ladder_pixwin: {LADDER_PIXWIN}\n")
        f.write(f"ladder_window_points: {LADDER_WINDOW_POINTS}\n")
        f.write(f"matter_cls_total: {MATTER_CLS_TOTAL}\n")
        f.write(f"matter_cls_biaskz: {MATTER_CLS_BIASKZ}\n")
    logger.info(f"Cosmology summary saved to: {cosmo_summary_path}")