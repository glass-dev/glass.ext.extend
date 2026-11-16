"""glass.ext.extend.loaders.gowerstreet: Gower Street (v1) suite loader.

HDF5-first cosmology with hard stops on missing parameters that seeded the
N-body runs (mnu, w0, the neutrino setup), the validator's theory inputs
(theory_inputs), robust shell loading, and sigma8 lookup from the mapping CSV.
Shared by the producer and the validator, so the logic lives in one place.
"""

import csv
import os
import glob
import logging
import re

import numpy as np
import h5py
import glass
import glass.ext.pkdgrav

logger = logging.getLogger("glass.ext.extend.loaders.gowerstreet")

def parse_control_par(filepath: str) -> dict:
    """
    Parse control.par file for cosmological and simulation parameters.
    Handles Python-style math expressions (e.g., math.sqrt).
    """
    params = {}
    with open(filepath, 'r') as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith('#'):
                continue
            if '#' in line:
                line = line.split('#')[0].strip()
            match = re.match(r'(\w+)\s*=\s*(.+)', line)
            if match:
                key, value = match.groups()
                value = value.strip()
                try:
                    params[key] = eval(value, {"__builtins__": {}, "math": __import__('math')})
                except Exception:
                    params[key] = value
    return params

def load_class_hdf5_cosmology(filepath: str) -> dict:
    """
    Extract cosmological parameters from CLASS HDF5 file.
    Searches common locations for parameters.
    """
    cosmo = {}
    with h5py.File(filepath, 'r') as f:
        # Extract all datasets
        def extract(name, obj):
            if isinstance(obj, h5py.Dataset):
                try:
                    val = obj[()]
                    # Handle scalar vs array
                    if hasattr(val, 'item'):
                        val = val.item()
                    cosmo[name.split('/')[-1]] = val
                except Exception:
                    pass
        f.visititems(extract)
        
        # Also check root-level attributes
        for key in f.attrs:
            cosmo[key] = f.attrs[key]
            
        # Check common group locations
        for grp_name in ['cosmology', 'parameters', 'header', 'background']:
            if grp_name in f:
                grp = f[grp_name]
                for key in grp.attrs:
                    if key not in cosmo:
                        cosmo[key] = grp.attrs[key]
    return cosmo

def load_gowerstreet_cosmology(base_dir: str):
    """
    Load full cosmological parameters from Gower Street simulation.
    
    Returns dict with:
        h, omega_b, omega_cdm, A_s, n_s, sigma8 (if available),
        N_eff, mnu, tau, box_size, n_grid, z_initial
    """
    control_par_path = os.path.join(base_dir, "control.par")
    par_params = parse_control_par(control_par_path)
    
    # Get CLASS HDF5 path
    class_filename = par_params.get('achClassFilename', '')
    if class_filename.startswith('./'):
        class_filename = class_filename[2:]
    class_hdf5_path = os.path.join(base_dir, class_filename)
    
    # Load HDF5 if exists
    hdf5_cosmo = {}
    if os.path.exists(class_hdf5_path):
        logger.info(f"  Loading CLASS HDF5: {class_hdf5_path}")
        hdf5_cosmo = load_class_hdf5_cosmology(class_hdf5_path)
        logger.info(f"  Found {len(hdf5_cosmo)} parameters in HDF5")
    else:
        logger.warning(f"  CLASS HDF5 not found: {class_hdf5_path}")

    # Load nbodykit_cosmology.txt: source for tau_reio (absent from the HDF5) and
    # a cross-check for the neutrino mass (see the mnu block below)
    nb = _read_nbodykit(base_dir)
    if nb:
        logger.info(f"  Loaded nbodykit_cosmology.txt ({len(nb)} keys)")
    
    # Extract h (Hubble parameter)
    h = None
    for key in ['h', 'H0']:
        if key in hdf5_cosmo:
            val = float(hdf5_cosmo[key])
            h = val / 100 if key == 'H0' else val
            break
    if h is None:
        raise ValueError("Could not find h or H0 in HDF5 file")
    
    # Extract Omega_b
    omega_b = None
    if 'Omega_b' in hdf5_cosmo:
        omega_b = float(hdf5_cosmo['Omega_b'])
    elif 'omega_b' in hdf5_cosmo:
        omega_b = float(hdf5_cosmo['omega_b'])
    elif 'ombh2' in hdf5_cosmo:
        omega_b = float(hdf5_cosmo['ombh2']) / h**2
    
    # Extract Omega_cdm
    omega_cdm = None
    if 'Omega_cdm' in hdf5_cosmo:
        omega_cdm = float(hdf5_cosmo['Omega_cdm'])
    elif 'omega_cdm' in hdf5_cosmo:
        omega_cdm = float(hdf5_cosmo['omega_cdm'])
    elif 'omch2' in hdf5_cosmo:
        omega_cdm = float(hdf5_cosmo['omch2']) / h**2
    elif 'Omega_m' in hdf5_cosmo and omega_b is not None:
        omega_cdm = float(hdf5_cosmo['Omega_m']) - omega_b
    
    # A_s from control.par (dNormalization) - authoritative
    A_s = par_params.get('dNormalization')
    if A_s is None and 'A_s' in hdf5_cosmo:
        A_s = float(hdf5_cosmo['A_s'])
    
    # n_s from control.par (dSpectral) - authoritative
    n_s = par_params.get('dSpectral')
    if n_s is None and 'n_s' in hdf5_cosmo:
        n_s = float(hdf5_cosmo['n_s'])
    
    # Optional parameters with defaults
    sigma8 = hdf5_cosmo.get('sigma8', hdf5_cosmo.get('sigma_8'))
    N_eff = float(hdf5_cosmo.get('N_eff', hdf5_cosmo.get('Neff', 3.046)))
    _w0_raw = hdf5_cosmo.get('w0', hdf5_cosmo.get('w_0', hdf5_cosmo.get('w0_fld', hdf5_cosmo.get('w'))))
    if _w0_raw is None:
        # Hard stop: Gower Street is a w0CDM suite, and a missing w0 silently
        # becoming LCDM is a multi-percent distance/growth error.
        logger.error("  w0 not found in HDF5 cosmology; not defaulting to w0=-1 (LCDM)")
        raise RuntimeError("w0 missing from HDF5 cosmology; aborting (no silent LCDM fallback)")
    w0 = float(_w0_raw)

    # Neutrino setup: the HDF5 class_params group holds the CLASS run that seeded
    # the N-body (N_ncdm = 1 species of mass m_ncdm, deg_ncdm-fold degenerate, plus
    # N_ur massless), so Σm_ν = m_ncdm x deg_ncdm. The m_ncdm entry of
    # nbodykit_cosmology.txt follows a different convention and can differ from
    # it, so it is only used as a cross-check.
    mnu = None
    cp = _read_class_params(class_hdf5_path)
    if 'm_ncdm' in cp:
        missing = [k for k in ('N_ncdm', 'deg_ncdm', 'N_ur') if k not in cp]
        if missing:
            raise RuntimeError(f"{missing} missing from HDF5 class_params; refusing to "
                               "guess the neutrino setup (no silent fallback)")
        if int(cp['N_ncdm']) != 1:
            raise RuntimeError(f"N_ncdm = {cp['N_ncdm']} in HDF5 class_params; only one "
                               "(degenerate) massive species is supported")
        m_per = float(cp['m_ncdm'])
        deg = float(cp['deg_ncdm'])
        mnu = m_per * deg
        num_massive_nu = int(deg)
        N_ur = float(cp['N_ur'])
        logger.info(f"  mnu from HDF5 class_params: {m_per:.6f} eV/species "
                    f"x deg {deg:.0f} = {mnu:.6f} eV (N_ur = {N_ur})")
    if mnu is not None and 'm_ncdm' in nb:
        mnu_nb = float(nb['m_ncdm'].strip('[]').split(',')[0])
        if abs(mnu_nb - mnu) > 1e-4:
            logger.warning(f"  mnu differs: nbodykit {mnu_nb:.6f} vs HDF5 class_params "
                           f"{mnu:.6f}; using HDF5 (exact N-body seeding params)")
    if mnu is None:
        # Hard stop: a fallback mass would run the whole pipeline with the wrong
        # cosmology, and the nbodykit m_ncdm entry is not a valid source.
        logger.error("  mnu not found in HDF5 class_params; refusing to run with a "
                     "default mass. Check the sim's class_processed HDF5 metadata.")
        raise RuntimeError("mnu missing from HDF5 class_params; aborting (no silent fallback)")

    # tau_reio: not present in HDF5, so read it from nbodykit_cosmology.txt
    if 'tau_reio' in nb:
        tau = float(nb['tau_reio'])
        logger.info(f"  tau from nbodykit_cosmology.txt: {tau:.6f}")
    else:
        tau = float(hdf5_cosmo.get('tau', hdf5_cosmo.get('tau_reio', 0.0544)))
        logger.warning(f"  tau fallback (nbodykit not found): {tau:.6f}")
    
    # Box parameters from control.par
    box_size = par_params.get('dBoxSize')
    n_grid = par_params.get('nGrid')
    z_initial = par_params.get('dRedFrom')
    
    return {
        'h': h,
        'omega_b': omega_b,
        'omega_cdm': omega_cdm,
        'A_s': A_s,
        'n_s': n_s,
        'sigma8': float(sigma8) if sigma8 is not None else None,
        'N_eff': N_eff,
        'mnu': mnu,
        'tau': tau,
        'w0': w0,
        'box_size': float(box_size) if box_size else None,
        'n_grid': int(n_grid) if n_grid else None,
        'z_initial': float(z_initial) if z_initial else None,
        'num_massive_nu': num_massive_nu,
        'N_ur': N_ur,
    }


def _class_hdf5_path(base_dir: str) -> str:
    """The CLASS HDF5 named by control.par's achClassFilename."""
    class_filename = parse_control_par(os.path.join(base_dir, "control.par")).get(
        'achClassFilename', '')
    if class_filename.startswith('./'):
        class_filename = class_filename[2:]
    return os.path.join(base_dir, class_filename)


def _read_class_params(class_hdf5_path: str) -> dict:
    """The class_params attributes of the CLASS HDF5 ({} when absent)."""
    if not os.path.isfile(class_hdf5_path):
        return {}
    with h5py.File(class_hdf5_path, 'r') as f:
        return dict(f['class_params'].attrs) if 'class_params' in f else {}


def _read_nbodykit(base_dir: str) -> dict:
    """`key = value` lines of nbodykit_cosmology.txt ({} when absent)."""
    nb = {}
    path = os.path.join(base_dir, 'nbodykit_cosmology.txt')
    if os.path.exists(path):
        for line in open(path).read().splitlines():
            if '=' in line:
                k, v = line.split('=', 1)
                nb[k.strip()] = v.strip()
    return nb


def theory_inputs(base_dir: str) -> dict:
    """
    Inputs of the validator's theory benchmark (validate.py), one dict per code:

    'class': the CLASS parameters that seeded the N-body (HDF5 class_params, plus
             n_s and tau_reio from nbodykit_cosmology.txt), all but A_s, which the
             validator sets from sigma8.
    'camb':  the CAMB benchmark modes' inputs, kept exactly as the validator has
             always read them: h, Omega_b, Omega_cdm, n_s and tau from
             nbodykit_cosmology.txt, mnu and w0 from the HDF5, and CAMB's default
             neutrino setup (one massive species, nnu = 3.044). The producer uses
             three degenerate species and N_eff = 3.046 (load_gowerstreet_cosmology).
    """
    nb = _read_nbodykit(base_dir)
    hdf5_path = _class_hdf5_path(base_dir)
    cp = _read_class_params(hdf5_path)
    if not cp:
        raise FileNotFoundError(f"no class_params in {hdf5_path}; the CLASS HDF5 holds "
                                "the parameters that seeded the N-body run")
    missing = [k for k in ('h', 'Omega_b', 'Omega_cdm', 'n_s', 'tau_reio') if k not in nb]
    missing += [k for k in ('H0', 'Omega_b', 'Omega_cdm', 'N_ur', 'N_ncdm', 'deg_ncdm',
                            'm_ncdm', 'T_ncdm', 'w0_fld', 'wa_fld') if k not in cp]
    if missing:
        raise RuntimeError(f"seeding parameters {missing} missing from {base_dir} "
                           "(nbodykit_cosmology.txt / HDF5 class_params); no defaults")
    tau = float(nb['tau_reio'])
    with h5py.File(hdf5_path, 'r') as f:
        bg = dict(f['background'].attrs) if 'background' in f else {}
    w0 = bg.get('w_0', bg.get('w0_fld'))
    if w0 is None:
        raise RuntimeError(f"w0 missing from the HDF5 background in {hdf5_path}; "
                           "aborting (no silent LCDM fallback)")

    class_params = {
        'H0': float(cp['H0']),
        'Omega_b': float(cp['Omega_b']),
        'Omega_cdm': float(cp['Omega_cdm']),
        'n_s': float(nb['n_s']),
        'tau_reio': tau,
        'N_ur': float(cp['N_ur']),
        'N_ncdm': int(cp['N_ncdm']),
        'deg_ncdm': float(cp['deg_ncdm']),
        'm_ncdm': float(cp['m_ncdm']),
        'T_ncdm': float(cp['T_ncdm']),
        'w0_fld': float(cp['w0_fld']),
        'wa_fld': float(cp['wa_fld']),
        'Omega_Lambda': 0,
    }
    camb_params = {
        'h': float(nb['h']),
        'omega_b': float(nb['Omega_b']),
        'omega_cdm': float(nb['Omega_cdm']),
        'n_s': float(nb['n_s']),
        'mnu': float(cp['m_ncdm']) * float(cp['deg_ncdm']),
        'tau': tau,
        'w0': float(w0),
        'nnu': 3.044,
        'num_massive_neutrinos': 1,
    }
    return {'class': class_params, 'camb': camb_params}

def load_simulation_robust(gowerst_path, z_max, nside):
    """Load simulation data, handling missing initial shells."""
    try:
        sim = glass.ext.pkdgrav.load(gowerst_path)
    except ValueError as e:
        logger.error(f"Failed to load {gowerst_path}: {e}")
        raise  # re-raise so the caller can skip this sim
    
    cosmo = sim.cosmology
    shells_gowerst = glass.tophat_windows(sim.redshifts)
    
    sim_dir = os.path.dirname(gowerst_path)
    
    # Check available files
    available_files = sorted(glob.glob(os.path.join(sim_dir, "run.*.lightcone.npy")))
    if not available_files:
        raise FileNotFoundError(f"No lightcone files in {sim_dir}")
    
    # Shells to load: every window up to z_max
    valid_indices = [i for i, s in enumerate(shells_gowerst) if s.zeff <= z_max]

    # Load
    base_shells = []
    matter_gen = glass.ext.pkdgrav.read_gowerst(sim, zmax=z_max, nside=nside)
    
    try:
        for i, delta in enumerate(matter_gen):
            if i in valid_indices:
                base_shells.append(delta.astype(np.float32))
                logger.info(f"    Loaded shell {i} (z={shells_gowerst[i].zeff:.2f})")
    except Exception as e:
        logger.warning(f"    Stopping load early due to: {e}")
        
    if len(base_shells) < 10:
        raise ValueError("Loaded fewer than 10 shells. Check simulation files.")
        
    actual_indices = valid_indices[:len(base_shells)]
    
    return sim, cosmo, shells_gowerst, base_shells, actual_indices

def get_sigma8_from_csv(sim_id):
    """Read true sigma_8 from the GS mapping file by serial number extracted from sim_id."""
    serial = int(sim_id.replace('sim', '').lstrip('0') or '0')
    csv_path = os.path.normpath(_MAPPING_CSV)
    with open(csv_path) as f:
        reader = csv.reader(f)
        next(reader)  # skip group-label row
        next(reader)  # skip column-name row
        for row in reader:
            if len(row) > 4 and row[0].strip():
                try:
                    if int(row[0].strip()) == serial:
                        return float(row[4])  # sigma_8 column
                except ValueError:
                    continue
    raise ValueError(f'sim_id {sim_id} (serial {serial}) not found in mapping CSV at {csv_path}')


# ==============================================================================
# Serial number -> simulation directory, via the Gower Street mapping CSV.
# _DIRAC_BASE is the directory layout of the original DiRAC files (runs{Run}/run{Job}),
# as mirrored on NERSC.
# ==============================================================================
_DIRAC_BASE = '/global/cfs/cdirs/des/dirac_sims/original_files'
_CSV_NAME = 'PKDGRAV3_on_DiRAC_DES_330 - Sheet1.csv'
def _find_mapping_csv():
    cands = [os.environ.get('GLASS_EXTEND_MAPPING_CSV', ''),
             os.path.join(os.path.dirname(os.path.abspath(__file__)), _CSV_NAME),
             os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', '..', '..', _CSV_NAME),
             os.path.join(os.getcwd(), _CSV_NAME)]
    for c in cands:
        if c and os.path.exists(c):
            return c
    return cands[1]
_MAPPING_CSV = _find_mapping_csv()

def resolve_serial(serial: int):
    """
    Look up serial number in mapping CSV and return (sim_dir, sim_name).
    sim_dir: {_DIRAC_BASE}/runs{Run}/run{Job:03d}
    sim_name: sim{serial:05d}  (used for output directory naming)
    Raises ValueError if serial not found or CSV missing.
    """
    if not os.path.exists(_MAPPING_CSV):
        raise FileNotFoundError(f"Gower Street mapping CSV not found at {_MAPPING_CSV}. "
                                f"Place '{_CSV_NAME}' there or set GLASS_EXTEND_MAPPING_CSV.")
    with open(_MAPPING_CSV) as f:
        reader = csv.reader(f)
        next(reader)  # skip group-label row
        next(reader)  # skip column-name row
        for row in reader:
            if not row or not row[0].strip().isdigit():
                continue
            if int(row[0].strip()) == serial:
                run_type = row[1].strip()   # C, L, S, I, J, ...
                job_num  = int(row[2].strip())
                sim_dir = f"{_DIRAC_BASE}/runs{run_type}/run{job_num:03d}"
                sim_name = f"sim{serial:05d}"
                return sim_dir, sim_name
    raise ValueError(f"Serial {serial} not found in mapping CSV at {_MAPPING_CSV}")


def resolve(sim_name=None, serial=None, sim_dir=None):
    """Gower Street base-sim resolution: explicit dir > local data_gower > DiRAC CSV."""
    if sim_dir:
        return sim_dir, os.path.basename(os.path.normpath(sim_dir))
    if sim_name:
        for root in ('data_gower', os.path.join(os.getcwd(), 'data_gower')):
            cand = os.path.join(root, sim_name)
            if os.path.isdir(cand):
                return cand, sim_name
        if serial is None and sim_name.startswith('sim'):
            serial = int(sim_name[3:])
    if serial is not None:
        return resolve_serial(int(serial))
    raise ValueError("gowerstreet.resolve needs sim_dir, sim_name (local), or serial (CSV)")
