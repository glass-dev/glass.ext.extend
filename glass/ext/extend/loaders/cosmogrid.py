"""glass.ext.extend.loaders.cosmogrid: per-suite loader for CosmoGridV1 (Kacprzak et al. 2023).

Layout of one realisation (e.g. data_cosmogrid/run_0009/):
    params.yml                       flat "key: value" cosmology (As, H0, Ob, O_cdm,
                                     O_nu, m_nu [per species], ns, s8, w0, wa, ...)
    param_files/class_processed.hdf5 CLASS parameter record (same pkdgrav3/CONCEPT
                                     toolchain as Gower Street): 'class_params' attrs
                                     carry H0, Omega_b, Omega_cdm, N_ncdm, deg_ncdm,
                                     m_ncdm, T_ncdm, w0_fld, wa_fld; 'background'
                                     attrs carry h, w_0, w_a.
    shells_nside={N}.npz             'shells' (n_shell, npix) int32 particle counts,
                                     'shell_info' structured array with per-shell
                                     lower_z/upper_z/lower_com/upper_com/shell_com.

Policy (mirrors gowerstreet.py):
  - Neutrino mass: class HDF5 is PRIMARY (m_ncdm x deg_ncdm); params.yml m_nu is the
    cross-check. Missing HDF5 mass = hard stop, never a placeholder.
  - w0: must be present explicitly (params.yml or HDF5 background); no silent LCDM.
  - n_s, A_s, h: hard stop if absent.
  - tau_reio is NOT in CosmoGrid metadata; the CMB lensing potential is insensitive
    to tau, so we use 0.066 and log it.
  - theory_inputs gives the validator the CLASS seeding parameters (class_params)
    and the CAMB benchmark inputs.
"""

import os
import glob
import logging
import re

import h5py
import numpy as np

logger = logging.getLogger(__name__)

TAU_REIO_FALLBACK = 0.066  # not seeding-critical for lensing; logged when used


def parse_params_yml(filepath: str) -> dict:
    """Parse CosmoGrid's flat params.yml without a yaml dependency.

    Every line is 'key: value' with scalar values; that flatness is asserted so a
    future format change halts loudly instead of being silently misread.
    """
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"CosmoGrid params.yml not found: {filepath}")
    params = {}
    for lineno, raw in enumerate(open(filepath).read().splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith('#'):
            continue
        if raw != line or ':' not in line or not line.split(':', 1)[1].strip():
            # indentation or an empty value means nesting, so the file is not flat
            raise ValueError(f"{filepath}:{lineno}: expected flat 'key: value', got "
                             f"{raw!r}; params.yml format changed, refusing to guess")
        k, v = line.split(':', 1)
        v = v.strip()
        try:
            params[k.strip()] = float(v)
        except ValueError:
            params[k.strip()] = v
    return params


def _find_class_hdf5(base_dir: str) -> str:
    candidates = (glob.glob(os.path.join(base_dir, 'param_files', '*.hdf5'))
                  + glob.glob(os.path.join(base_dir, '*.hdf5')))
    if not candidates:
        raise FileNotFoundError(f"No CLASS HDF5 found under {base_dir} "
                                "(looked in param_files/ and the run dir)")
    return sorted(candidates)[0]


def load_cosmogrid_cosmology(base_dir: str) -> dict:
    """Load full cosmology for one CosmoGrid realization.

    Returns the same dict contract as load_gowerstreet_cosmology:
        h, omega_b, omega_cdm, A_s, n_s, sigma8, N_eff, mnu, tau, w0, wa,
        box_size, n_grid, z_initial (the last three None where CosmoGrid
        does not record them in params.yml), num_massive_nu, N_ur (three
        degenerate species, N_ur = 0, N_eff = 3.046).
    """
    yml = parse_params_yml(os.path.join(base_dir, 'params.yml'))

    hdf5_path = _find_class_hdf5(base_dir)
    logger.info(f"  Loading CLASS HDF5: {hdf5_path}")
    with h5py.File(hdf5_path, 'r') as f:
        cp = dict(f['class_params'].attrs) if 'class_params' in f else {}
        bg = dict(f['background'].attrs) if 'background' in f else {}

    # --- neutrino mass: HDF5 primary, params.yml cross-check ---
    if 'm_ncdm' not in cp:
        raise RuntimeError(f"m_ncdm missing from class_params in {hdf5_path}; "
                           "refusing to run without the seeded neutrino mass "
                           "(no placeholder masses)")
    deg_ncdm = float(cp.get('deg_ncdm', 3))
    mnu = float(cp['m_ncdm']) * deg_ncdm
    # neutrino setup: one species, deg_ncdm-fold degenerate, plus N_ur massless
    missing = [k for k in ('N_ncdm', 'deg_ncdm', 'N_ur') if k not in cp]
    if missing or int(cp.get('N_ncdm', 0)) != 1:
        raise RuntimeError(f"class_params in {hdf5_path} must give N_ncdm = 1, deg_ncdm "
                           f"and N_ur (missing: {missing}); refusing to guess the "
                           "neutrino setup")
    if 'm_nu' in yml:
        mnu_yml = float(yml['m_nu']) * deg_ncdm
        if abs(mnu_yml - mnu) > 1e-6:
            logger.warning(f"  MISMATCH: params.yml Σmν={mnu_yml:.4f} vs "
                           f"class HDF5 Σmν={mnu:.4f}; using HDF5 (primary)")

    # --- h ---
    if 'h' in bg:
        h = float(bg['h'])
    elif 'H0' in yml:
        h = float(yml['H0']) / 100.0
    else:
        raise RuntimeError(f"h missing from both {hdf5_path} background and params.yml")

    # --- w0 (explicit, never defaulted: the suite family includes wCDM) ---
    if 'w_0' in bg:
        w0 = float(bg['w_0'])
    elif 'w0' in yml:
        w0 = float(yml['w0'])
    else:
        raise RuntimeError("w0 missing from both HDF5 background and params.yml; "
                           "refusing silent LCDM default")
    wa = float(bg.get('w_a', yml.get('wa', 0.0)))

    # --- remaining seeding parameters: hard stops, no silent values ---
    for key in ('As', 'ns', 'Ob', 'O_cdm'):
        if key not in yml:
            raise RuntimeError(f"'{key}' missing from params.yml; refusing to default "
                               "a seeding parameter")

    cosmology = {
        'h': h,
        'omega_b': float(yml['Ob']),
        'omega_cdm': float(yml['O_cdm']),
        'A_s': float(yml['As']),
        'n_s': float(yml['ns']),
        'sigma8': float(yml['s8']) if 's8' in yml else None,
        'N_eff': 3.046,
        'mnu': mnu,
        'tau': TAU_REIO_FALLBACK,
        'w0': w0,
        'wa': wa,
        'box_size': None,
        'n_grid': None,
        'z_initial': None,
        'num_massive_nu': int(deg_ncdm),
        'N_ur': float(cp['N_ur']),
    }
    logger.info(f"  tau_reio not in CosmoGrid metadata; using {TAU_REIO_FALLBACK} "
                "(CMB lensing potential is insensitive to tau)")
    return cosmology


def theory_inputs(base_dir: str) -> dict:
    """Inputs of the validator's theory benchmark (validate.py), one dict per code.

    'class': the CLASS parameters that seeded the N-body (HDF5 class_params, n_s
             from params.yml, tau_reio = TAU_REIO_FALLBACK), all but A_s, which
             the validator sets from sigma8.
    'camb':  the CAMB benchmark modes' inputs, from load_cosmogrid_cosmology, with
             the same neutrino setup as the producer.
    """
    c = load_cosmogrid_cosmology(base_dir)
    with h5py.File(_find_class_hdf5(base_dir), 'r') as f:
        cp = dict(f['class_params'].attrs)
    missing = [k for k in ('H0', 'Omega_b', 'Omega_cdm', 'T_ncdm', 'w0_fld', 'wa_fld')
               if k not in cp]
    if missing:
        raise RuntimeError(f"seeding parameters {missing} missing from the CLASS HDF5 "
                           f"class_params in {base_dir}; no defaults")
    class_params = {
        'H0': float(cp['H0']),
        'Omega_b': float(cp['Omega_b']),
        'Omega_cdm': float(cp['Omega_cdm']),
        'n_s': c['n_s'],
        'tau_reio': TAU_REIO_FALLBACK,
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
        'h': c['h'],
        'omega_b': c['omega_b'],
        'omega_cdm': c['omega_cdm'],
        'n_s': c['n_s'],
        'mnu': c['mnu'],
        'tau': c['tau'],
        'w0': c['w0'],
        'nnu': c['N_eff'],
        'num_massive_neutrinos': c['num_massive_nu'],
    }
    return {'class': class_params, 'camb': camb_params}


def get_target_sigma8(base_dir: str) -> float:
    """Target sigma8 of the run (params.yml 's8'), a cross-check value."""
    yml = parse_params_yml(os.path.join(base_dir, 'params.yml'))
    if 's8' not in yml:
        raise RuntimeError(f"'s8' missing from {base_dir}/params.yml; no calibration "
                           "target; refusing to guess")
    return float(yml['s8'])


def load_simulation(base_dir: str, z_max: float, nside: int):
    """Load CosmoGrid particle-count shells as overdensity maps up to z_max.

    Returns the load_simulation_robust contract:
        (sim, cosmo, shell_windows, base_shells, actual_indices)
    sim/cosmo are None; nothing downstream consumes them (the producer uses only
    the windows, the delta maps, and the indices).
    """
    import glass

    shell_file = os.path.join(base_dir, f'shells_nside={nside}.npz')
    if not os.path.exists(shell_file):
        available = sorted(os.path.basename(p) for p in
                           glob.glob(os.path.join(base_dir, 'shells_nside=*.npz')))
        raise FileNotFoundError(
            f"No CosmoGrid shell file for nside={nside} in {base_dir}. "
            f"Available: {available or 'none'}; run at a matching --nside or "
            "downgrade the full-resolution compressed_shells.npz first.")

    with np.load(shell_file) as data:
        shell_info = data['shell_info']
        counts = data['shells']

    if len(shell_info) != len(counts):
        raise ValueError(f"shell_info ({len(shell_info)}) and shells ({len(counts)}) "
                         f"disagree in {shell_file}")

    # Contiguity check, then a single z-grid for tophat windows
    lower_z = np.asarray(shell_info['lower_z'], dtype=float)
    upper_z = np.asarray(shell_info['upper_z'], dtype=float)
    order = np.argsort(lower_z)
    lower_z, upper_z, counts = lower_z[order], upper_z[order], counts[order]
    if not np.allclose(lower_z[1:], upper_z[:-1], atol=1e-6):
        raise ValueError(f"CosmoGrid shells are not contiguous in z ({shell_file}); "
                         "window construction would be wrong; refusing")

    zgrid = np.concatenate([lower_z[:1], upper_z])
    shell_windows = glass.tophat_windows(zgrid)

    target_indices = [i for i, w in enumerate(shell_windows) if w.zeff <= z_max]
    if len(target_indices) < 10:
        raise ValueError(f"Only {len(target_indices)} shells at z <= {z_max}; "
                         "check simulation files")

    base_shells = []
    for i in target_indices:
        c = counts[i].astype(np.float64)
        nbar = c.mean()
        if nbar <= 0:
            raise ValueError(f"Shell {i} has zero mean particle count; corrupt file?")
        base_shells.append((c / nbar - 1.0).astype(np.float32))
        logger.info(f"    Loaded shell {i} (z={shell_windows[i].zeff:.2f}, "
                    f"nbar={nbar:.1f}/px)")

    return None, None, shell_windows, base_shells, target_indices


def get_shell_zgrid(base_dir: str, nside: int = None) -> np.ndarray:
    """Shell-boundary z-grid from shell_info (geometry is nside-independent;
    any available shells_nside=*.npz serves)."""
    if nside is not None:
        candidates = [os.path.join(base_dir, f'shells_nside={nside}.npz')]
    else:
        candidates = sorted(glob.glob(os.path.join(base_dir, 'shells_nside=*.npz')))
    for f in candidates:
        if os.path.exists(f):
            with np.load(f) as data:
                si = data['shell_info']
            lower = np.sort(np.asarray(si['lower_z'], dtype=float))
            upper = np.sort(np.asarray(si['upper_z'], dtype=float))
            return np.concatenate([lower[:1], upper])
    raise FileNotFoundError(f"No shells_nside=*.npz in {base_dir}; cannot build z-grid")


def get_shell_totals(base_dir: str, nside: int) -> np.ndarray:
    """Exact total particle count per shell (for Poisson shot noise C_SN = 4pi/N).

    Reads the counts once; preferable to the box/ngrid volume estimate used for
    Gower Street. Fine at nside<=512; for full-resolution runs stash totals at
    production time instead of re-reading here.
    """
    shell_file = os.path.join(base_dir, f'shells_nside={nside}.npz')
    if not os.path.exists(shell_file):
        raise FileNotFoundError(f"{shell_file} not found; shot-noise totals need the "
                                "same-nside shell file")
    with np.load(shell_file) as data:
        si = data['shell_info']
        order = np.argsort(np.asarray(si['lower_z'], dtype=float))
        totals = data['shells'].sum(axis=1, dtype=np.int64)[order]
    return totals


def build_shells_file(base_dir: str, nside_out: int,
                      source: str = 'compressed_shells.npz') -> str:
    """Build shells_nside={nside_out}.npz from the native-resolution counts.

    CosmoGrid's own shells_nside=512.npz is an exact RING sum-degrade of
    compressed_shells.npz (checked on run_0009: totals are equal, and ud_grade
    RING power=-2 reproduces the 512 product bit for bit). This
    applies the same convention at any lower nside.

    CLI:  python -m glass.ext.extend.loaders.cosmogrid <run_dir> <nside_out>
    """
    import healpy as _hp

    src_path = os.path.join(base_dir, source)
    if not os.path.exists(src_path):
        raise FileNotFoundError(f"{src_path} not found; download the full-resolution "
                                "shell file for this run first")
    out_path = os.path.join(base_dir, f'shells_nside={nside_out}.npz')
    if os.path.exists(out_path):
        raise FileExistsError(f"{out_path} already exists; refusing to overwrite")

    with np.load(src_path) as data:
        shell_info = data['shell_info']
        shells_in = data['shells']
        npix_in = shells_in.shape[1]
        nside_in = _hp.npix2nside(npix_in)
        if nside_out >= nside_in:
            raise ValueError(f"nside_out={nside_out} must be below the native "
                             f"nside={nside_in} (sum-degrade only)")
        n_shell = shells_in.shape[0]
        out = np.empty((n_shell, 12 * nside_out**2), dtype=np.int32)
        for i in range(n_shell):
            deg = _hp.ud_grade(shells_in[i].astype(np.float64), nside_out,
                               order_in='RING', order_out='RING', power=-2)
            out[i] = np.rint(deg).astype(np.int32)
            if int(out[i].sum()) != int(shells_in[i].astype(np.int64).sum()):
                raise RuntimeError(f"shell {i}: count total changed in degrade"
                                   "; refusing to write a lossy shell file")
        logger.info(f"  degraded {n_shell} shells {nside_in} -> {nside_out}")

    # atomic write: a reader must never see a half-written shell file
    # (np.load on a partially written npz raises BadZipFile)
    tmp_path = out_path[:-len('.npz')] + '.tmp.npz'   # savez appends .npz to other names
    np.savez_compressed(tmp_path, shell_info=shell_info, shells=out)
    os.replace(tmp_path, out_path)
    logger.info(f"  wrote {out_path}")
    return out_path


def resolve(sim_dir=None, sim_name=None, serial=None):
    """Validate a CosmoGrid run dir and derive its short name (e.g. 'cg0009').

    The 'cgNNNN' token in output-dir names is how the validator recognises the
    suite later (parallel to Gower's 'simNNNNN' token). Signature matches the
    paths.resolve_sim dispatcher; CosmoGrid resolves by directory only.
    """
    if sim_name is not None or serial is not None:
        raise ValueError("cosmogrid resolves by sim_dir only; there is no "
                         "serial/CSV mapping for this suite")
    if sim_dir is None:
        raise ValueError("cosmogrid resolve() requires sim_dir")
    if not os.path.isdir(sim_dir):
        raise FileNotFoundError(f"CosmoGrid run dir not found: {sim_dir}")
    if not os.path.exists(os.path.join(sim_dir, 'params.yml')):
        raise FileNotFoundError(f"{sim_dir} has no params.yml; not a CosmoGrid run dir")
    m = re.search(r"run[_-]?(\d+)", os.path.basename(os.path.normpath(sim_dir)))
    if not m:
        raise ValueError(f"Cannot derive a run number from {sim_dir!r}; expected a "
                         "'run_NNNN' directory name")
    return sim_dir, f"cg{int(m.group(1)):04d}"


if __name__ == '__main__':
    import argparse as _ap
    _p = _ap.ArgumentParser(description="Build shells_nside={N}.npz from "
                                        "compressed_shells.npz (RING sum-degrade)")
    _p.add_argument('run_dir')
    _p.add_argument('nside_out', type=int)
    _a = _p.parse_args()
    logging.basicConfig(level=logging.INFO, format='%(message)s')
    build_shells_file(_a.run_dir, _a.nside_out)
