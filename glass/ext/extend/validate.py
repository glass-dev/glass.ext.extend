# Validation of production runs: measured kappa power spectra against a theory benchmark.
import sys
import numpy as np
import healpy as hp
import matplotlib.pyplot as plt
import camb
import os
import glob
import re
import argparse
import logging
import time
from contextlib import contextmanager
import gc
from camb import model

# ==============================================================================
# CONFIGURATION (from args)
# ==============================================================================
parser = argparse.ArgumentParser()
parser.add_argument('--input', type=str, required=True, help='Production run directory')
parser.add_argument('--theory-mode', type=str,
                    choices=['linear', 'casarini', 'mead2020', 'mead', 'takahashi', 'halomodel',
                             'class_linear', 'class_nl', 'class_hmcode'],
                    default='class_hmcode',
                    help='Nonlinear power spectrum model (default class_hmcode). '
                         'class_linear/class_nl/class_hmcode use CLASS directly.')
parser.add_argument('--ell-cutoff', type=int, default=1500,
                    help='Ell cutoff for metrics/plots (default 1500). Appends _<cutoff> to output names.')
parser.add_argument('--conditional-theory', action='store_true', default=False,
                    help='Conditional-physical benchmark: measured '
                         'base-only kappa spectrum + continuous mead2020 theory for the '
                         'ladder range (+ ladder pixwin if the run imprinted it). The base '
                         'is taken as measured; the extension is judged against independent '
                         'theory. Cross term held at 0 (boundary-strip only).')
parser.add_argument('--tag', type=str, default='',
                    help='Suffix appended to all output filenames (log + PNGs) so reruns do not '
                         'clobber existing validation outputs.')
parser.add_argument('--suite', type=str, default='gowerstreet',
                    choices=['gowerstreet', 'gowerstreet2', 'cosmogrid', 'agora'],
                    help='Base-simulation suite of the run under validation. Selects the '
                         'loader that re-reads the seeding cosmology for the theory '
                         'benchmark (its theory_inputs). For agora, use a CAMB '
                         '--theory-mode (e.g. mead2020): Agora is CAMB-seeded, so it has '
                         'no CLASS seeding parameters.')
parser.add_argument('--corrected-theory', action=argparse.BooleanOptionalAction, default=None,
                    help='Takahashi-style CORRECTED benchmark (cf. Takahashi et al. 2017 '
                         'Eq. 5): multiply the continuous theory by pixwin^2(NSIDE) and '
                         'add the Born-weighted base shot noise, so known measurement '
                         'effects live in the benchmark instead of the residual. This '
                         'corrects the physical benchmark; it never replaces it. If the '
                         'ladder was produced without --ladder-pixwin, the global pixwin '
                         'overcorrects the ladder share (about 0.3%% at l~1500). On by '
                         'default unless --conditional-theory is given; '
                         '--no-corrected-theory gives the uncorrected standard benchmark.')
args = parser.parse_args()

if args.corrected_theory is None:
    args.corrected_theory = not args.conditional_theory

if args.conditional_theory and args.corrected_theory:
    parser.error("--conditional-theory is its own validation class (measured base + "
                 "theory extension); never combine with --corrected-theory.")

PRODUCTION_DIR = args.input
THEORY_MODE = args.theory_mode
ELL_CUTOFF = args.ell_cutoff  # default 1500

# Auto-detect NSIDE from first kappa map
kappa_files = sorted(glob.glob(os.path.join(PRODUCTION_DIR, "kappa_map_*.fits")))
if not kappa_files:
    parser.error(f"no kappa_map_*.fits in {PRODUCTION_DIR}")
test_map = hp.read_map(kappa_files[0], verbose=False)
NSIDE = hp.get_nside(test_map)
del test_map

LMAX = 2 * NSIDE - 1
# Use ell-cutoff for plotting if provided, otherwise default to 4000
LMAX_PLOT = min(ELL_CUTOFF or 4000, LMAX)
# Science range for metrics: default 3000, or use cutoff if provided
ELL_MAX_SCIENCE = ELL_CUTOFF or 3000
# Suffix for output files
CUTOFF_SUFFIX = f"_{ELL_CUTOFF}" if ELL_CUTOFF else ""
if args.tag:
    CUTOFF_SUFFIX += f"_{args.tag}"
Z_SRC = 1100.0

# Logging setup
log_file = os.path.join(PRODUCTION_DIR, f"production_validation_{THEORY_MODE}{CUTOFF_SUFFIX}.log")
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s: %(message)s",
    handlers=[logging.StreamHandler(), logging.FileHandler(log_file)]
)
logger = logging.getLogger(__name__)

logger.info(' '.join(sys.argv))
logger.info(f"Validating: {PRODUCTION_DIR}")
logger.info(f"NSIDE: {NSIDE}, LMAX: {LMAX}")
logger.info(f"Theory Mode: {THEORY_MODE}")
if ELL_CUTOFF:
    logger.info(f"Ell Cutoff: {ELL_CUTOFF} (science range: 20-{ELL_MAX_SCIENCE})")

@contextmanager
def timed(name):
    start = time.perf_counter()
    logger.info(f"START: {name}")
    try:
        yield
    finally:
        elapsed = time.perf_counter() - start
        logger.info(f"END: {name} (took {elapsed:.2f}s)")

# ==============================================================================
# HELPER FUNCTIONS
# ==============================================================================
def log_bin_power_spectrum(ells, cl, bins_per_decade=4, ell_min=10, ell_max=None):
    """Logarithmic binning of power spectra."""
    if ell_max is None:
        ell_max = len(ells) - 1

    log_ell_min = np.log10(max(ell_min, 2))
    log_ell_max = np.log10(ell_max)
    n_bins = int((log_ell_max - log_ell_min) * bins_per_decade)

    bin_edges = np.logspace(log_ell_min, log_ell_max, n_bins + 1)
    bin_centers, bin_values, bin_errors = [], [], []

    for i in range(len(bin_edges) - 1):
        mask = (ells >= bin_edges[i]) & (ells < bin_edges[i + 1])
        if np.any(mask):
            bin_centers.append(np.sqrt(bin_edges[i] * bin_edges[i + 1]))
            bin_values.append(np.mean(cl[mask]))
            bin_errors.append(np.std(cl[mask]) / np.sqrt(np.sum(mask)))

    return np.array(bin_centers), np.array(bin_values), np.array(bin_errors)

def extract_calibrated_sigma8(production_dir):
    """
    Parses production_run.log or cosmology_used.txt to find the exact Sigma8 used.
    Returns float or None.
    """
    # Try cosmology_used.txt first (most reliable)
    cosmo_path = os.path.join(production_dir, "cosmology_used.txt")
    if os.path.exists(cosmo_path):
        try:
            with open(cosmo_path, 'r') as f:
                for line in f:
                    # Match specifically sigma8 line, not A_s
                    if 'A_s' in line or 'As' in line:
                        continue  # Skip A_s lines
                    match = re.search(r"[σs]_?8.*?:\s*([0-9.]+)", line, re.IGNORECASE)
                    if match:
                        val = float(match.group(1))
                        if val < 2.0:  # Sanity check
                            logger.info(f"  [Auto-Extract] Found in cosmology_used.txt: σ_8 = {val:.4f}")
                            return val
        except Exception as e:
            logger.warning(f"  [Auto-Extract] Error reading cosmology_used.txt: {e}")
    
    # Fallback to production_run.log
    log_path = os.path.join(production_dir, "production_run.log")
    if not os.path.exists(log_path):
        logger.warning(f"  [Auto-Extract] Log file not found: {log_path}")
        return None
        
    try:
        with open(log_path, 'r') as f:
            lines = f.readlines()
            
        # Search in reverse for various patterns
        patterns = [
            r"Final.*?[σs]_?8.*?:\s*([0-9.]+)",  # "Final σ_8: 0.6886" or "Final Sigma8:"
            r"Calibrated.*?[σs]_?8.*?:\s*([0-9.]+)",  # "Calibrated Sigma8:"
            r"[σs]_?8\s*=\s*([0-9.]+)",  # "σ_8 = 0.6886"
        ]
        
        for line in reversed(lines):
            for pattern in patterns:
                match = re.search(pattern, line, re.IGNORECASE)
                if match:
                    val = float(match.group(1))
                    logger.info(f"  [Auto-Extract] Found in log: σ_8 = {val:.4f}")
                    return val
                
        logger.warning("  [Auto-Extract] σ_8 pattern not found in log.")
        return None
        
    except Exception as e:
        logger.warning(f"  [Auto-Extract] Error reading log: {e}")
        return None

def theory_inputs():
    """
    The suite loader's theory inputs ({'class': ..., 'camb': ...}) for the base
    simulation of the run. Its directory is the local data_gower/simNNNNN for Gower
    Street when present, else the Source: line the producer wrote into
    cosmology_used.txt (e.g. on a cluster, and always for gowerstreet2/cosmogrid).
    """
    from glass.ext.extend.paths import _get_suite
    loader = _get_suite(args.suite)
    if args.suite == 'agora':
        return loader.theory_inputs(None)   # one fixed cosmology, no per-run files
    sim_dir = None
    if args.suite == 'gowerstreet':
        match = re.search(r"(sim\d{5})", PRODUCTION_DIR)
        if not match:
            raise RuntimeError("Could not detect simulation ID (simNNNNN) in production "
                               "dir path.")
        if os.path.isdir(os.path.join('data_gower', match.group(1))):
            sim_dir = os.path.join('data_gower', match.group(1))
    if sim_dir is None:
        cosmo_txt = os.path.join(PRODUCTION_DIR, "cosmology_used.txt")
        if os.path.exists(cosmo_txt):
            for line in open(cosmo_txt):
                if line.startswith("Source:"):
                    sim_dir = line.split("Source:", 1)[1].strip()
                    break
    if sim_dir is None or not os.path.isdir(sim_dir):
        raise RuntimeError(f"Could not resolve the base-simulation dir ({sim_dir}): no "
                           "usable Source: line in cosmology_used.txt")
    logger.info(f"  [Theory] base simulation: {sim_dir} (suite {args.suite})")
    return loader.theory_inputs(sim_dir)


def compute_theory_kappa(lmax=LMAX, sigma8_override=None, theory_mode='linear'):
    """
    Compute theoretical CMB kappa power spectrum with selectable nonlinear model.

    Args:
        lmax: Maximum multipole
        sigma8_override: Target sigma8 for amplitude calibration
        theory_mode: One of ['linear', 'casarini', 'mead2020', 'mead', 'takahashi', 'halomodel']
    """
    t0 = time.perf_counter()
    logger.info(f"Computing theory kappa (mode={theory_mode})...")

    # 1-2. Cosmology and neutrino setup from the suite's loader (theory_inputs)
    tin = theory_inputs()['camb']
    h, ob, oc, ns, w = tin['h'], tin['omega_b'], tin['omega_cdm'], tin['n_s'], tin['w0']
    logger.info(f"  [Theory] CAMB inputs: {tin}")
    nu_kw = dict(mnu=tin['mnu'], nnu=tin['nnu'],
                 num_massive_neutrinos=tin['num_massive_neutrinos'])

    # 3. Setup CAMB
    if theory_mode == 'linear':
        logger.info(f"  [Theory] Using LINEAR power spectrum (no halofit)")
        pars = camb.set_params(
            H0=h * 100,
            omch2=oc * h**2,
            ombh2=ob * h**2,
            ns=ns,
            w=w,
            tau=tin['tau'],
            **nu_kw,
        )
        pars.NonLinear = model.NonLinear_none

    else:
        logger.info(f"  [Theory] Using NONLINEAR model: {theory_mode}")
        pars = camb.set_params(
            H0=h * 100,
            omch2=oc * h**2,
            ombh2=ob * h**2,
            ns=ns,
            w=w,
            tau=tin['tau'],
            halofit_version=theory_mode,
            **nu_kw,
        )
        pars.set_nonlinear_lensing(True)
        pars.NonLinear = model.NonLinear_both
        logger.info(f"  [Theory] set_nonlinear_lensing(True), NonLinear_both")

    # 4. Amplitude calibration by binary search (matches the production method)
    if sigma8_override is not None:
        # Binary search, same method as production calibrate_as_to_sigma8()
        lo, hi = 1e-10, 2e-8  # upper bound covers high-sigma8 sims (e.g. sigma8=1.039)
        pars.set_matter_power(redshifts=[0.], kmax=2.0)
        for _ in range(40):
            mid = 0.5 * (lo + hi)
            pars.InitPower.set_params(As=mid, ns=pars.InitPower.ns)
            s8 = camb.get_results(pars).get_sigma8_0()
            if abs(s8 - sigma8_override) / sigma8_override < 1e-4:
                break
            if s8 < sigma8_override:
                lo = mid
            else:
                hi = mid
        logger.info(f"  [Theory] Calibrated to σ_8={sigma8_override:.4f} (As={mid:.3e}, achieved={s8:.6f})")
    else:
        logger.warning("  [Theory] No Sigma8 override provided. Using default As=2e-9.")
        pars.InitPower.set_params(As=2e-9, ns=pars.InitPower.ns)

    # 5. Compute spectra (lens_potential_accuracy=0 matches production)
    pars.set_for_lmax(lmax + 500, lens_potential_accuracy=0)
    results = camb.get_results(pars)

    ells = np.arange(lmax + 1)
    cl_phi = results.get_lens_potential_cls(lmax=lmax, raw_cl=True)[:, 0]
    cl_kappa = 0.25 * (ells * (ells + 1)) ** 2 * cl_phi

    elapsed = time.perf_counter() - t0
    logger.info(f"  [Theory] Computation complete - {elapsed:.2f}s")

    return ells, cl_kappa


def compute_theory_kappa_class(lmax=LMAX, sigma8_override=None, theory_mode='class_linear'):
    """
    Compute C_ell^kappa using CLASS directly (via classy), with the CLASS parameters the
    suite loader reports as the seed of the N-body run (HDF5 class_params for Gower
    Street and CosmoGrid, nbodykit_cosmology.txt for Gower Street 2), so the CLASS run
    that seeded the simulation is reproduced. Eliminates CLASS-CAMB Boltzmann code
    differences.

    theory_mode: 'class_linear' (no nonlinear), 'class_nl' (halofit), or 'class_hmcode' (HMcode 2020)
    """
    from classy import Class

    t0 = time.perf_counter()
    logger.info(f"Computing CLASS theory kappa (mode={theory_mode})...")

    # 1-2. The CLASS parameters that seeded the N-body, from the suite's loader
    # (theory_inputs): everything but A_s, which is set from sigma8 below
    class_params = theory_inputs()['class']
    if class_params is None:
        raise RuntimeError(f"suite '{args.suite}' has no CLASS seeding parameters "
                           "(CAMB-seeded); use a CAMB --theory-mode (e.g. mead2020)")
    logger.info(f"  [CLASS] seeding inputs: {class_params}")

    # 3. Binary search for A_s to match sigma8_override
    def run_class(As_val):
        cosmo = Class()
        params = dict(class_params)
        params.update({
            'A_s': As_val,
            'output': 'tCl lCl mPk',
            'lensing': 'yes',
            'l_max_scalars': lmax + 500,
            'P_k_max_h/Mpc': 10.0,
        })
        if theory_mode == 'class_nl':
            params['non linear'] = 'halofit'
        elif theory_mode == 'class_hmcode':
            params['non linear'] = 'hmcode'
        cosmo.set(params)
        cosmo.compute()
        s8 = cosmo.sigma8()
        cl_pp = cosmo.raw_cl(lmax + 1)['pp']
        cosmo.struct_cleanup()
        cosmo.empty()
        return s8, cl_pp

    if sigma8_override is not None:
        lo, hi = 1e-10, 2e-8  # upper bound covers high-sigma8 sims (e.g. sigma8=1.039)
        cl_pp = None
        for _ in range(40):
            mid = 0.5 * (lo + hi)
            s8, cl_pp = run_class(mid)
            if abs(s8 - sigma8_override) / sigma8_override < 1e-4:
                break
            if s8 < sigma8_override:
                lo = mid
            else:
                hi = mid
        logger.info(f"  [CLASS] Calibrated to σ_8={sigma8_override:.4f} (As={mid:.3e}, achieved={s8:.6f})")
    else:
        logger.warning("  [CLASS] No sigma8 override, using As=2e-9")
        s8, cl_pp = run_class(2e-9)

    ells = np.arange(lmax + 1)
    cl_kappa = 0.25 * (ells * (ells + 1)) ** 2 * cl_pp[:lmax + 1]

    elapsed = time.perf_counter() - t0
    logger.info(f"  [CLASS] Computation complete - {elapsed:.2f}s")

    return ells, cl_kappa


CT_CACHE_VERSION = 2   # v2: B_meas anafast clamped to the map band limit (4*NSIDE)

def compute_conditional_benchmark(lmax, sigma8_cal):
    """Conditional-physical benchmark:

        benchmark = measured base-only kappa spectrum
                  + continuous nonlinear (mead2020) theory for the ladder range
                  [+ ladder pixel window if the run imprinted it]

    The base leg is the data (Born-summed exactly as production assembles it, so
    it carries the base's realization, systematics, pixwin and SN by construction).
    The ladder leg is independent theory (no recipe, no discreteness, nothing
    from the pipeline), so the extension stays fully falsifiable. Cross term held
    at 0 (the theory cross term lives only in the ~150 Mpc/h boundary strip).
    Cached to conditional_target.npz.
    """
    ct_path = os.path.join(PRODUCTION_DIR, "conditional_target.npz")
    if os.path.exists(ct_path):
        d = np.load(ct_path)
        if ("ctv" in d.files and int(d["ctv"]) == CT_CACHE_VERSION
                and int(d["lmax"]) >= lmax):
            logger.info(f"  [conditional] using cached {ct_path}")
            return np.asarray(d["cl"])[:lmax + 1]
        logger.info(f"  [conditional] cache {ct_path} is stale, recomputing")

    import cosmology.compat.camb as _cosmology_compat
    import glass.lensing as _glass_lensing

    t0 = time.perf_counter()
    z_src = 1100.0
    txt = open(os.path.join(PRODUCTION_DIR, "cosmology_used.txt")).read()

    def _g(pat, default=None):
        mm = re.search(pat, txt, re.MULTILINE)
        return float(mm.group(1)) if mm else default

    # base/ladder boundary of the run (runs written before the flag existed used 2.0)
    z_max_base = _g(r"^z_max_base:\s*([\d.eE+-]+)", 2.0)

    h_ct = _g(r"^h:\s*([\d.eE+-]+)")
    mnu_ct = _g(r"^mnu:\s*([\d.eE+-]+)")
    ns_ct = _g(r"^n_s:\s*([\d.eE+-]+)")
    w0_ct = _g(r"^w0:\s*([+-]?[\d.eE+-]+)")
    if None in (h_ct, mnu_ct, ns_ct, w0_ct):
        raise RuntimeError("h/mnu/n_s/w0 missing from cosmology_used.txt; refusing "
                           "silent defaults in the conditional benchmark")
    kw = dict(H0=100 * h_ct, ombh2=_g(r"^omega_b:\s*([\d.eE+-]+)") * h_ct**2,
              omch2=_g(r"^omega_cdm:\s*([\d.eE+-]+)") * h_ct**2,
              ns=ns_ct, mnu=mnu_ct,
              # runs written before num_massive_nu was recorded all used 3
              num_massive_neutrinos=int(_g(r"^num_massive_nu:\s*(\d+)", 3)),
              halofit_version='mead2020')
    pars_ct = camb.set_params(As=2.1e-9, **kw)
    if w0_ct != -1.0:
        pars_ct.set_dark_energy(w=w0_ct)
    pars_ct.set_matter_power(redshifts=[0.0], kmax=20.0)
    s8_probe = camb.get_results(pars_ct).get_sigma8_0()
    As_cal = 2.1e-9 * (sigma8_cal / s8_probe) ** 2
    pars_ct = camb.set_params(As=As_cal, **kw)
    if w0_ct != -1.0:
        pars_ct.set_dark_energy(w=w0_ct)
    pars_ct.set_for_lmax(lmax, lens_potential_accuracy=0)
    res_ct = camb.get_background(pars_ct)
    c_over_H0 = 2997.92458 / h_ct
    chis = res_ct.comoving_radial_distance(z_src)

    # --- base leg: measured base-only kappa (same assembly as the producer) ---
    sim_dir = None
    for line in txt.splitlines():
        if line.startswith("Source:"):
            sim_dir = line.split("Source:", 1)[1].strip()
            break
    if args.suite != 'cosmogrid':
        m_id = re.search(r"(sim\d{5})", PRODUCTION_DIR)
        local_guess = f"data_gower/{m_id.group(1)}" if m_id else None
        if local_guess and os.path.isdir(local_guess):
            sim_dir = local_guess
    if sim_dir is None or not os.path.isdir(sim_dir):
        raise RuntimeError("conditional benchmark: base-simulation dir unresolvable")
    logger.info(f"  [conditional] Born-summing measured base shells from {sim_dir} "
                f"(~1-2 min, then cached)")
    if args.suite == 'cosmogrid':
        from glass.ext.extend.loaders.cosmogrid import load_simulation as _ls_cg
        _, _, wins_all, base_deltas, base_idx = _ls_cg(sim_dir, z_max_base, NSIDE)
    elif args.suite == 'agora':
        from glass.ext.extend.loaders.agora import load_shells as _ls_agora
        _, _, wins_all, base_deltas, base_idx = _ls_agora(sim_dir, z_max_base, NSIDE)
    elif args.suite == 'gowerstreet2':
        from glass.ext.extend.loaders.gowerstreet2 import load_simulation_robust as _ls_gs2
        _, _, wins_all, base_deltas, base_idx = _ls_gs2(
            os.path.join(sim_dir, "control.par"), z_max_base, NSIDE)
    else:
        from glass.ext.extend.loaders.gowerstreet import load_simulation_robust as _ls_gs
        _, _, wins_all, base_deltas, base_idx = _ls_gs(
            os.path.join(sim_dir, "control.par"), z_max_base, NSIDE)
    cosmo_lens = _cosmology_compat.Cosmology(camb.get_background(pars_ct))
    mpc_ct = _glass_lensing.MultiPlaneConvergence(cosmo_lens)
    for _d, _iw in zip(base_deltas, base_idx):
        mpc_ct.add_window(_d, wins_all[_iw])
    mpc_ct.add_plane(np.zeros_like(base_deltas[0]), zsrc=z_src)
    kappa_base = np.asarray(mpc_ct.kappa)
    # anafast beyond the map band limit (4*NSIDE) is ill-conditioned and
    # corrupts all ells (measured 6-12x at NSIDE 512 with lmax 3000)
    lm_b = min(lmax, 4 * NSIDE)
    B_meas = np.zeros(lmax + 1)
    B_meas[:lm_b + 1] = hp.anafast(kappa_base, lmax=lm_b)
    # boundary = where the measured base actually ends (no gap, no overlap)
    z_bound = float(max(np.max(wins_all[i].za) for i in base_idx))
    del base_deltas, kappa_base, mpc_ct

    # --- ladder leg: continuous nonlinear theory over (z_bound, z_src) ---
    p3 = pars_ct.copy()
    p3.set_matter_power(redshifts=np.unique(np.concatenate(
        [np.linspace(0, 6, 40), np.geomspace(6.01, z_src, 40)])), kmax=20.0)
    PK_nl = camb.get_results(p3).get_matter_power_interpolator(
        nonlinear=True, hubble_units=True, k_hunit=True)
    zg = np.geomspace(1.0 + 1e-3, 1.0 + z_src, 3000) - 1.0
    chig = res_ct.comoving_radial_distance(zg)
    Wg = 1.5 * pars_ct.omegam / c_over_H0**2 * chig * (1 + zg) * (chis - chig) / chis
    ells_ct = np.arange(lmax + 1)
    Kmesh = (ells_ct[2:, None] + 0.5) / (chig[None, :] * h_ct)
    ok = (Kmesh > 1e-4) & (Kmesh < 20)
    Zmesh = np.broadcast_to(zg, Kmesh.shape)
    Pmesh = np.zeros_like(Kmesh)
    Pmesh[ok] = PK_nl.P(Zmesh[ok], Kmesh[ok], grid=False) / h_ct**3
    integ = Wg[None, :]**2 / chig[None, :]**2 * Pmesh
    lad_m = zg > z_bound
    L_theory = np.zeros(lmax + 1)
    L_theory[2:] = np.trapezoid(np.where(lad_m[None, :], integ, 0.0), chig, axis=1)

    # runs produced with ladder_pixwin=True imprinted the pixel window on the ladder
    if re.search(r"^ladder_pixwin:\s*True", txt, re.MULTILINE):
        # healpy pixwin is only defined to 4*NSIDE; hold the last value beyond
        pw_ct = hp.pixwin(NSIDE, lmax=min(lmax, 4 * NSIDE))
        pw2_ct = np.full(lmax + 1, pw_ct[-1] ** 2)
        pw2_ct[:len(pw_ct)] = pw_ct ** 2
        L_theory = L_theory * pw2_ct
        logger.info("  [conditional] run has ladder_pixwin=True -> theory ladder leg x W_l^2")
    _lth = re.search(r"^ladder_theory:\s*(\w+)", txt, re.MULTILINE)
    if _lth and _lth.group(1) == 'nonlinear':
        logger.info("  [conditional] note: run has ladder_theory=nonlinear; the theory "
                    "leg is mead2020 continuous - differences are the discrete-NL physics")

    cl_ct = B_meas[:lmax + 1] + L_theory
    np.savez(ct_path, cl=cl_ct, lmax=lmax, ctv=CT_CACHE_VERSION,
             As_cal=As_cal, z_bound=z_bound)
    logger.info(f"  [conditional] benchmark = measured base (z<={z_bound:.2f}) + "
                f"mead2020 theory ladder; computed in {time.perf_counter()-t0:.0f}s, "
                f"cached to {ct_path}")
    return cl_ct


def main():
    logger.info("glass-extend-validate: validation started")
    overall_start = time.perf_counter()

    # ==============================================================================
    # 1. LOAD ALL KAPPA MAPS
    # ==============================================================================
    with timed("Loading kappa maps"):
        logger.info("Loading kappa maps...")
        map_files = sorted(glob.glob(os.path.join(PRODUCTION_DIR, "kappa_*.fits")))
        n_maps = len(map_files)

        if n_maps == 0:
            logger.error(f"No kappa maps found in {PRODUCTION_DIR}")
            raise FileNotFoundError(f"No kappa maps found in {PRODUCTION_DIR}")

        logger.info(f"Found {n_maps} kappa maps")

        kappa_maps = []
        for i, f in enumerate(map_files):
            t0 = time.perf_counter()
            kappa = hp.read_map(f, verbose=False)
            dt = time.perf_counter() - t0
            kappa_maps.append(kappa)
            logger.info(f"  Loaded {os.path.basename(f)}: mean={np.mean(kappa):.3e}, std={np.std(kappa):.3e} (load {dt:.2f}s)")

    # ==============================================================================
    # 2. POWER SPECTRUM ANALYSIS
    # ==============================================================================
    with timed("Power spectrum analysis"):
        logger.info("Computing power spectra...")

        target_sigma8 = extract_calibrated_sigma8(PRODUCTION_DIR)
        
        if target_sigma8 is None:
            logger.warning("  [Validation] Could not determine tuned σ_8 from logs. Defaulting to standard cosmology.")

        # Theory with selected mode
        with timed(f"Compute theory kappa ({THEORY_MODE})"):
            if THEORY_MODE in ('class_linear', 'class_nl', 'class_hmcode'):
                ells, cl_theory = compute_theory_kappa_class(
                    LMAX,
                    sigma8_override=target_sigma8,
                    theory_mode=THEORY_MODE,
                )
            else:
                ells, cl_theory = compute_theory_kappa(
                    LMAX,
                    sigma8_override=target_sigma8,
                    theory_mode=THEORY_MODE,
                )

        # --- Takahashi-style corrected benchmark (--corrected-theory) ---
        # theory x pixwin^2 + Born-weighted base shot noise: known measurement effects
        # move into the benchmark (correcting it, never replacing it; cf. Takahashi
        # et al. 2017 Eq. 5). SN term is best-effort: suite-aware windows + counts,
        # skipped with a warning if unavailable.
        if args.corrected_theory:
            from glass.ext.extend.corrections import corrected_benchmark
            cl_theory, C_SN_d = corrected_benchmark(
                cl_theory, NSIDE, PRODUCTION_DIR, suite=args.suite,
                warn=lambda m: logger.warning(f"  [corrected-theory] {m}"))
            try:
                _cu_txt = open(os.path.join(PRODUCTION_DIR, "cosmology_used.txt")).read()
            except OSError:
                _cu_txt = ""
            _lad_note = ("exact whole-map correction: run imprinted ladder pixwin"
                         if "ladder_pixwin: True" in _cu_txt else
                         "ladder-share overcorrection ~0.3% at l~1500 not removed")
            logger.info(f"  [corrected-theory] benchmark CORRECTED: theory x pixwin^2(NSIDE={NSIDE}) "
                        f"+ base shot noise C_SN={C_SN_d:.3e} (Takahashi-style; {_lad_note})")

        # --- conditional-physical benchmark (--conditional-theory) ---
        # Replaces the benchmark with: measured base-only spectrum + continuous
        # mead2020 theory ladder. Base taken as measured; extension judged
        # against independent theory.
        if args.conditional_theory:
            if target_sigma8 is None:
                raise RuntimeError("--conditional-theory needs the calibrated sigma8 "
                                   "(not found in cosmology_used.txt / logs)")
            cl_ct = compute_conditional_benchmark(max(2000, ELL_MAX_SCIENCE), target_sigma8)
            L = min(len(cl_theory), len(cl_ct))
            band_ct = (ells[:L] >= 50)
            swap = np.median(cl_ct[:L][band_ct] / cl_theory[:L][band_ct])
            cl_theory = cl_theory.copy()
            cl_theory[:L] = cl_ct[:L]
            logger.info(f"  [conditional] benchmark REPLACED for l<={L-1} "
                        f"(median conditional/continuous l[50,{L-1}] = {(swap-1)*100:+.2f}%)")

        # Measure each realization
        cls_measured = []
        for i, kappa in enumerate(kappa_maps):
            t0 = time.perf_counter()
            cl = hp.anafast(kappa, lmax=LMAX)
            cls_measured.append(cl)
            logger.debug(f"anafast map {i+1} took {time.perf_counter()-t0:.2f}s")

        # Mean and std across realizations
        cl_mean = np.mean(cls_measured, axis=0)
        cl_std = np.std(cls_measured, axis=0)

        # Sidecar dump of the exact plotted curves (absolute spectra), for
        # downstream figure scripts: the same arrays the ratio figures consume.
        _L = min(len(ells), len(cl_mean), len(cl_theory))
        np.savez(os.path.join(PRODUCTION_DIR, f'spectrum_arrays_{THEORY_MODE}{CUTOFF_SUFFIX}.npz'),
                 ell=ells[:_L], cl_meas=cl_mean[:_L], cl_theory=cl_theory[:_L])

        # Binned: geometric mean of ℓ's in each bin
        bins_per_decade = 5
        # Binning for metrics: up to ELL_MAX_SCIENCE (keeps median stable)
        bc, bv_mean, _ = log_bin_power_spectrum(ells, cl_mean, bins_per_decade, 10, ELL_MAX_SCIENCE)
        _, bv_theory, _ = log_bin_power_spectrum(ells, cl_theory, bins_per_decade, 10, ELL_MAX_SCIENCE)
        _, bv_std, _ = log_bin_power_spectrum(ells, cl_std, bins_per_decade, 10, ELL_MAX_SCIENCE)

        # Ratios and median (science range only)
        ratio_binned = bv_mean / bv_theory
        mask_main = (bc >= 20) & (bc <= ELL_MAX_SCIENCE)
        ratio_median = np.median(ratio_binned[mask_main])

        # Binning for plotting: up to LMAX so line extends to science cutoff
        bc_plot, bv_mean_plot, _ = log_bin_power_spectrum(ells, cl_mean, bins_per_decade, 10, LMAX)
        _, bv_theory_plot, _ = log_bin_power_spectrum(ells, cl_theory, bins_per_decade, 10, LMAX)
        ratio_binned_plot = bv_mean_plot / bv_theory_plot

        logger.info("Power Spectrum Results:")
        logger.info(f"  Theory Mode: {THEORY_MODE}")
        logger.info(f"  Median ratio (20-{ELL_MAX_SCIENCE}): {ratio_median:.4f}")
        logger.info(f"  Target: 1.000 ± 0.010")

        # Detailed Bin Analysis
        ratio_unbinned = cl_mean / cl_theory
        # Build ell_ranges dynamically based on ELL_MAX_SCIENCE
        ell_ranges_base = [(20, 50), (50, 200), (200, 500), (500, 1000), (1000, 1500)]
        if ELL_MAX_SCIENCE > 1500:
            ell_ranges_base.extend([(1500, 2000)])
        if ELL_MAX_SCIENCE > 2000:
            ell_ranges_base.extend([(2000, 3000)])
        if ELL_MAX_SCIENCE > 3000:
            ell_ranges_base.extend([(3000, 4000)])
        # Add overall range
        ell_ranges = ell_ranges_base + [(10, ELL_MAX_SCIENCE)]
        # Band table: ratio of band means, not the median of per-ell ratios (the
        # median of Gamma-distributed per-ell power is biased low, ~1% in [20,50]).
        # Each band is printed with its single-realization cosmic-variance error.
        logger.info(f"\nKappa Ratio by bin ({THEORY_MODE}, cutoff={ELL_MAX_SCIENCE}; "
                    f"band-mean ratio ± cosmic-variance σ):")
        band_report = []
        for lmin, lmax_bin in ell_ranges:
            if lmax_bin > LMAX: continue
            # Clip every band to the science cutoff (otherwise, e.g. with
            # --ell-cutoff 700, the [500,1000] band would average 300
            # above-cutoff multipoles).
            if lmin >= ELL_MAX_SCIENCE: continue
            lmax_bin = min(lmax_bin, ELL_MAX_SCIENCE)
            band = (ells >= lmin) & (ells <= lmax_bin) & (cl_theory > 1e-20)
            if np.any(band):
                m_sum = float(np.sum(cl_mean[band]))
                t_sum = float(np.sum(cl_theory[band]))
                r_band = m_sum / t_sum
                _lb = ells[band].astype(float)
                cv_var = float(np.sum(cl_theory[band] ** 2 * 2.0 / (2 * _lb + 1))) / t_sum ** 2
                _line = f"ℓ [{lmin:4d}, {lmax_bin:4d}]: {r_band:.5f} ± {np.sqrt(cv_var):.5f}"
                band_report.append(_line)
                logger.info(f"  {_line}")

        # Free memory
        del kappa_maps
        gc.collect()

    # ==============================================================================
    # 3. FIGURE 1: POWER SPECTRUM VALIDATION
    # ==============================================================================
    with timed("Figure 1 (Power Spectrum)"):
        logger.info("Creating Figure 1: Power Spectrum Validation...")

        # Moving average of the per-ell ratio (also feeds Figure 2).
        # Leading MA over ℓ=20–ELL_MAX_SCIENCE; upper mask extended by +window so the
        # last science point has a full window of real data above it.
        window = 200
        kernel = np.ones(window) / window
        ma_mask_ext = (ells >= 20) & (ells <= ELL_MAX_SCIENCE + window) & (cl_theory > 1e-20)
        ma_ells_ext = ells[ma_mask_ext]
        ma_bias_ext = (ratio_unbinned[ma_mask_ext] - 1.0) * 100.0

        ma_smooth = np.convolve(ma_bias_ext, kernel, mode='valid')  # length = N_ext - window + 1

        # Leading convention: output[i] is the average of ells[i : i+window].
        ma_ells_valid  = ma_ells_ext[:len(ma_smooth)]
        ma_smooth_valid = ma_smooth
        science_mask = ma_ells_valid <= ELL_MAX_SCIENCE
        ma_ells_valid   = ma_ells_valid[science_mask]
        ma_smooth_valid = ma_smooth_valid[science_mask]

        # Raw unbinned bias for background plotting (science range only)
        ma_mask = (ells >= 20) & (ells <= ELL_MAX_SCIENCE) & (cl_theory > 1e-20)
        ma_ells = ells[ma_mask]
        ma_bias = (ratio_unbinned[ma_mask] - 1.0) * 100.0

        max_ma_bias = np.max(np.abs(ma_smooth_valid)) if len(ma_smooth_valid) > 0 else np.nan

        # Null-calibrated MA significance: significance of the MA against the
        # analytic single-realization null
        # sigma_MA(l) = sqrt(ln((2l+2W+1)/(2l+1)))/W. Reported, not used as a pass/fail gate.
        if len(ma_smooth_valid) > 0:
            _l = ma_ells_valid.astype(float)
            sigma_ma = np.sqrt(np.log((2 * _l + 2 * window + 1) / (2 * _l + 1))) / window * 100.0
            nsig = np.abs(ma_smooth_valid) / sigma_ma
            max_nsig = float(np.max(nsig))
            _iw = int(np.argmax(nsig))
            worst_ell = int(ma_ells_valid[_iw])
        else:
            max_nsig, worst_ell = np.nan, -1

        logger.info(f"  Moving average window: {window} ℓ values (leading, padded above ℓ={ELL_MAX_SCIENCE})")
        logger.info(f"  Max |moving average bias|: {max_ma_bias:.3f}%  (reported, not gated)")
        logger.info(f"  Max |MA|/σ_MA: {max_nsig:.2f}σ at ℓ={worst_ell} "
                    f"(σ_MA analytic single-realization null)")

        # Per-bin cosmic-variance error on the ratio of bin means (same edges as
        # the plotting bins; var of the measured bin mean under the benchmark).
        _n_real = max(len(cls_measured), 1)
        _lgmin, _lgmax = np.log10(10), np.log10(LMAX)
        _edges = np.logspace(_lgmin, _lgmax, int((_lgmax - _lgmin) * bins_per_decade) + 1)
        cv_plot = []
        for _i in range(len(_edges) - 1):
            _m = (ells >= _edges[_i]) & (ells < _edges[_i + 1])
            if np.any(_m):
                _mt = _m & (cl_theory > 1e-20)
                _lb = ells[_mt].astype(float)
                _t_sum = float(np.sum(cl_theory[_mt]))
                _var = float(np.sum(cl_theory[_mt] ** 2 * 2.0 / (2 * _lb + 1))) / _n_real
                cv_plot.append(np.sqrt(_var) / _t_sum if _t_sum > 0 else np.nan)
        cv_plot = np.array(cv_plot)

        # Flavour-aware labels: the legend states what the benchmark is.
        _pretty = {'class_hmcode': 'CLASS HMcode-2020', 'class_nl': 'CLASS halofit',
                   'class_linear': 'CLASS linear'}.get(THEORY_MODE, THEORY_MODE)
        if args.conditional_theory:
            benchmark_label = 'Conditional theory (measured base + mead2020 extension)'
            _ratio_ylabel = r'$C_\ell^{\rm meas}/C_\ell^{\rm cond}$'
        elif args.corrected_theory:
            benchmark_label = f'Theory ({_pretty} × pixwin² + shot noise)'
            _ratio_ylabel = r'$C_\ell^{\rm meas}/C_\ell^{\rm theory}$'
        else:
            benchmark_label = f'Theory ({_pretty})'
            _ratio_ylabel = r'$C_\ell^{\rm meas}/C_\ell^{\rm theory}$'

        # Single serif panel, no title, publication-ready by default: grey per-ℓ
        # ratio, MA line, binned points with CV bars, ±1%/±5% guides, stats box.
        with plt.rc_context({'font.family': 'serif', 'font.size': 10,
                             'axes.labelsize': 11, 'xtick.labelsize': 9,
                             'ytick.labelsize': 9, 'legend.fontsize': 8.5}):
            fig1, ax1 = plt.subplots(figsize=(9.0, 5.6))

            _seam_label = ('per-$\\ell$ ratio (single realization)' if _n_real == 1
                           else f'per-$\\ell$ ratio (mean of {_n_real})')
            ax1.plot(ma_ells, 1.0 + ma_bias / 100.0, color='0.6', lw=0.5,
                     alpha=0.45, zorder=1, label=_seam_label)
            ax1.plot(ma_ells_valid, 1.0 + ma_smooth_valid / 100.0, color='#0072B2',
                     lw=2.2, zorder=4, label=f'Moving average (window $=$ {window})')

            _bsci = (bc_plot >= 20) & (bc_plot <= ELL_MAX_SCIENCE)
            ax1.errorbar(bc_plot[_bsci], ratio_binned_plot[_bsci],
                         yerr=cv_plot[_bsci], fmt='o', color='#1a1a1a', ms=4.0,
                         capsize=2.0, elinewidth=1.0, zorder=5,
                         label='log-binned ($\\pm$ cosmic variance)')

            ax1.axhline(1.0, color='black', lw=0.9)
            for _y in (0.99, 1.01):
                ax1.axhline(_y, color='#999999', lw=1.2, ls='--', alpha=0.8)
            for _y in (0.95, 1.05):
                ax1.axhline(_y, color='#bbbbbb', lw=1.0, ls=':', alpha=0.8)

            ax1.text(0.975, 0.04,
                     f'median $=$ {ratio_median:.4f}  ·  '
                     f'max $|$MA$|$ $=$ {max_ma_bias:.2f}% ({max_nsig:.1f}$\\sigma$ at $\\ell={worst_ell}$)',
                     transform=ax1.transAxes, ha='right', va='bottom', fontsize=8.5,
                     bbox=dict(boxstyle='round,pad=0.35', fc='white', ec='#555555', alpha=0.9))

            ax1.set_xscale('log')
            ax1.set_xlim(20, ELL_MAX_SCIENCE)
            ax1.set_ylim(0.8, 1.2)
            ax1.set_xlabel(r'Multipole $\ell$')
            ax1.set_ylabel(_ratio_ylabel)
            ax1.legend(title=f'vs {benchmark_label}', framealpha=0.9, loc='upper left')
            ax1.grid(True, alpha=0.25, which='both')

            fig1.tight_layout()
            out1 = os.path.join(PRODUCTION_DIR, f'validation_1_power_spectrum_{THEORY_MODE}{CUTOFF_SUFFIX}.png')
            fig1.savefig(out1, dpi=300, bbox_inches='tight', facecolor='white')
            plt.close(fig1)
        logger.info(f"  Saved: {out1}")

    # ==============================================================================
    # 4. FIGURE 2: MOVING AVERAGE BIAS
    # ==============================================================================
    with timed("Figure 2 (Moving Average Bias)"):
        logger.info("Creating Figure 2: Moving Average Bias...")
        # MA computation + significance live in the Figure 1 block; this figure
        # replots the same arrays.

        fig2ma, ax_ma = plt.subplots(figsize=(10, 4))

        # Raw unbinned bias (faint background)
        ax_ma.plot(ma_ells, ma_bias, color='gray', alpha=0.25, lw=0.5, label='Unbinned bias')

        # Moving average
        ax_ma.plot(ma_ells_valid, ma_smooth_valid, color='#4dac26', lw=2.0,
                   label=f'Moving average (window={window} $\\ell$)')

        # ±1% bands
        ax_ma.axhline(+1.0, color='blue', ls='--', lw=1.2, alpha=0.8, label='±1%')
        ax_ma.axhline(-1.0, color='blue', ls='--', lw=1.2, alpha=0.8)
        ax_ma.axhline(+5.0, color='orange', ls='--', lw=1.0, alpha=0.6, label='±5%')
        ax_ma.axhline(-5.0, color='orange', ls='--', lw=1.0, alpha=0.6)
        ax_ma.axhline(0.0,  color='black', ls='-',  lw=1.0)

        # Shade ±1% band
        ax_ma.fill_between([20, ELL_MAX_SCIENCE], -1, 1, alpha=0.06, color='blue')

        # Annotate max deviation (numbers only, no pass/fail)
        ax_ma.text(0.98, 0.95, f'Max |MA bias| = {max_ma_bias:.2f}%\n'
                               f'max signif. = {max_nsig:.1f}σ (at ℓ={worst_ell})',
                   transform=ax_ma.transAxes, ha='right', va='top', fontsize=10,
                   color='black',
                   bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.8))

        ax_ma.set_xscale('log')
        ax_ma.set_xlim(20, ELL_MAX_SCIENCE)
        ax_ma.set_ylim(-8, 8)
        ax_ma.set_xlabel(r'Multipole $\ell$', fontsize=12)
        ax_ma.set_ylabel('Bias (%) = (R$_\\ell$ − 1) × 100', fontsize=12)
        ax_ma.set_title(f'Moving Average Bias - window={window} $\\ell$ (leading), range $\\ell$=20-{ELL_MAX_SCIENCE}'
                        f'\n({THEORY_MODE}, NSIDE={NSIDE})', fontsize=11)
        ax_ma.legend(fontsize=9, loc='upper left')
        ax_ma.grid(True, alpha=0.3, which='both')

        plt.tight_layout()
        out2ma = os.path.join(PRODUCTION_DIR,
                              f'validation_2_moving_average_{THEORY_MODE}{CUTOFF_SUFFIX}.png')
        plt.savefig(out2ma, dpi=300, bbox_inches='tight')
        plt.close(fig2ma)
        logger.info(f"  Saved: {out2ma}")

    # ==============================================================================
    # 5. FINAL SUMMARY
    # ==============================================================================
    total_elapsed = time.perf_counter() - overall_start
    logger.info("=" * 70)
    logger.info("VALIDATION COMPLETE")
    logger.info("=" * 70)
    logger.info(f"Production Directory: {PRODUCTION_DIR}")
    logger.info(f"Theory Mode: {THEORY_MODE}")
    logger.info(f"Ell Range for Metrics: 20-{ELL_MAX_SCIENCE}")
    logger.info(f"Number of Maps: {n_maps}")
    logger.info(f"Resolution: NSIDE={NSIDE}, LMAX={LMAX}")
    logger.info(f"Total runtime: {total_elapsed:.2f}s")
    logger.info(f"\nKEY METRICS:")
    logger.info(f"  • Power Spectrum Ratio (20-{ELL_MAX_SCIENCE}): {ratio_median:.4f} (target: 1.00)")

    # The summary is stamped with the target class, so a result is never read as
    # "consistent with theory" unless the benchmark is the physical one.
    if args.conditional_theory:
        target_class = "CONDITIONAL-PHYSICAL (measured base + theory extension)"
    elif args.corrected_theory:
        target_class = "PHYSICAL (corrected theory: pixwin + shot noise)"
    else:
        target_class = "PHYSICAL (independent theory)"
    # Numbers-only report, no pass/fail: thresholds are arbitrary and a "fail" label
    # would mislabel expected, understood deviations. The numbers are reported with
    # their significance and interpretation is left to the reader.
    logger.info(f"\n  Target class: {target_class}")
    logger.info(f"  Median ratio (20-{ELL_MAX_SCIENCE}): {ratio_median:.4f}")
    logger.info(f"  Max |MA bias|: {max_ma_bias:.2f}%  "
                f"({max_nsig:.1f}σ vs single-realization null, at ℓ={worst_ell})")
    for _line in band_report:
        logger.info(f"  {_line}")
    logger.info(f"\nVALIDATION COMPLETED [{target_class}]")

    logger.info(f"\nOutputs saved:")
    logger.info(f"  • validation_1_power_spectrum_{THEORY_MODE}{CUTOFF_SUFFIX}.png")
    logger.info(f"  • validation_2_moving_average_{THEORY_MODE}{CUTOFF_SUFFIX}.png")
    logger.info(f"  • production_validation_{THEORY_MODE}{CUTOFF_SUFFIX}.log")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        logger.exception("Unhandled exception during validation run")
        raise