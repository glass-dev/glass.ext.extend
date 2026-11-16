"""glass.ext.extend.loaders.gowerstreet2: Gower Street 2 (Gower Street Extended) suite loader.

Same interface as gowerstreet.py (cosmology dict, load_simulation_robust 5-tuple,
resolve), so the producer can call it the same way. What differs from v1:

- No class_processed HDF5. PKDGRAV ran from a CLASS transfer-function file
  (achTfFile), so the cosmology comes from nbodykit_cosmology.txt (the CLASS
  inputs that made that file), cross-checked against control.par. Every
  parameter that seeded the run (h, Omega_b, Omega_cdm, A_s, n_s, w0, mnu, N_ur)
  is a hard stop when missing; none is defaulted. The same file gives the CLASS
  inputs of the validator's benchmark (theory_inputs).
- control.par holds Python expressions (e.g. w0 = 2.0*math.cos(...)). They are
  evaluated by a small AST evaluator that allows only numbers, arithmetic,
  earlier parameters and math functions; nothing else is executed.
- z_values.txt (step, z_far, z_near, ... per step) maps each shell to its step
  and is checked against run.log; the window edges are run.log's full-precision
  redshifts, as in v1 (z_values.txt is rounded to 1e-6).
- Shells are uint16 particle counts at the native lightcone Nside (4096 for
  batch W). They are degraded to the requested nside and turned into
  overdensity exactly as glass.ext.pkdgrav.read_gowerst does for v1.
- Partial downloads: missing shell files below z_max are listed and are fatal
  by default (a gap breaks the lensing integral); allow_gaps=True loads the
  shells that are present, for inspection only.
"""

import ast
import logging
import math
import operator
import os

import numpy as np
import healpy as hp
import glass
import glass.ext.pkdgrav

logger = logging.getLogger("glass.ext.extend.loaders.gowerstreet2")

# ==============================================================================
# control.par: restricted expression evaluator
# ==============================================================================
_BINOPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
           ast.Div: operator.truediv, ast.Pow: operator.pow}
_UNARYOPS = {ast.UAdd: operator.pos, ast.USub: operator.neg}


def _math_attr(node):
    """math.<name> (public names only), else None."""
    if (isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name)
            and node.value.id == 'math' and not node.attr.startswith('_')
            and hasattr(math, node.attr)):
        return getattr(math, node.attr)
    return None


def _number(x):
    """Arithmetic is allowed on numbers only (no string repetition etc.)."""
    if isinstance(x, bool) or not isinstance(x, (int, float)):
        raise ValueError(f"not a number: {x!r}")
    return x


def _eval_expr(node, names):
    """Evaluate numbers, strings, + - * / **, earlier parameters and math.* only."""
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float, str)):
        return node.value
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARYOPS:
        return _UNARYOPS[type(node.op)](_number(_eval_expr(node.operand, names)))
    if isinstance(node, ast.BinOp) and type(node.op) in _BINOPS:
        left = _number(_eval_expr(node.left, names))
        right = _number(_eval_expr(node.right, names))
        if isinstance(node.op, ast.Pow) and abs(right) > 100:
            raise ValueError("exponent too large")
        return _BINOPS[type(node.op)](left, right)
    if isinstance(node, ast.Name) and node.id in names:
        return names[node.id]
    if isinstance(node, ast.Attribute) and _math_attr(node) is not None:
        return _math_attr(node)
    if (isinstance(node, ast.Call) and not node.keywords
            and callable(_math_attr(node.func))):
        return _math_attr(node.func)(*[_eval_expr(a, names) for a in node.args])
    raise ValueError(f"expression not allowed: {ast.unparse(node)}")


def parse_control_par(filepath: str) -> dict:
    """
    Parse a PKDGRAV control.par (Python syntax) without executing it.
    Each `name = expr` is evaluated with _eval_expr; a value it cannot evaluate
    is kept as its source text (as gowerstreet.parse_control_par does).
    """
    with open(filepath) as f:
        source = f.read()
    params = {}
    for stmt in ast.parse(source, filename=filepath).body:
        if (isinstance(stmt, ast.Assign) and len(stmt.targets) == 1
                and isinstance(stmt.targets[0], ast.Name)):
            key = stmt.targets[0].id
            try:
                params[key] = _eval_expr(stmt.value, params)
            except (ValueError, TypeError, ArithmeticError):
                params[key] = ast.get_source_segment(source, stmt.value)
    return params


def parse_nbodykit_cosmology(filepath: str) -> dict:
    """`key = value` lines of nbodykit_cosmology.txt, values kept as strings."""
    nb = {}
    with open(filepath) as f:
        for line in f:
            line = line.split('#')[0]
            if '=' in line:
                k, v = line.split('=', 1)
                nb[k.strip()] = v.strip()
    return nb


def _float_list(value: str) -> list:
    """'[0.09, 0.01]' or '0.09' -> list of floats."""
    return [float(x) for x in value.strip('[]').split(',') if x.strip()]


def read_z_values(filepath: str):
    """
    Read z_values.txt (one row per step: Step, z_far, z_near, ...; v1 and v2
    files both carry 12 columns, only the first three are used).

    Returns (zgrid, steps): zgrid is ascending from z=0 with len(steps)+1 edges,
    and steps[i] is the PKDGRAV step whose shell fills [zgrid[i], zgrid[i+1]].
    """
    data = np.loadtxt(filepath, delimiter=',', comments='#', ndmin=2)
    if data.shape[1] < 3:
        raise ValueError(f"{filepath}: expected Step, z_far, z_near columns")
    steps = data[:, 0].astype(int)
    z_far, z_near = data[:, 1], data[:, 2]
    order = np.argsort(z_near)
    steps, z_far, z_near = steps[order], z_far[order], z_near[order]
    if not np.all(z_far > z_near):
        raise ValueError(f"{filepath}: a shell has z_far <= z_near")
    if not np.allclose(z_near[1:], z_far[:-1], rtol=0, atol=1e-6):
        raise ValueError(f"{filepath}: shells are not contiguous in z; refusing")
    zgrid = np.concatenate([z_near[:1], z_far])
    return zgrid, steps


# ==============================================================================
# Cosmology
# ==============================================================================
_REQUIRED_NB = ('h', 'Omega_b', 'Omega_cdm', 'A_s', 'n_s', 'w0_fld', 'm_ncdm', 'N_ur')

# N_eff carried by one massive species at CLASS's default T_ncdm (0.71611 T_cmb):
# with N_ur = 2.0328 and one species this gives N_eff = 3.046
_NEFF_PER_NCDM = 1.0132

# The CLASS inputs that seeded the N-body, as written to nbodykit_cosmology.txt
# (the rest of that file is output settings and derived values). Keys the file
# leaves out took CLASS's defaults, so they are left out here too.
_CLASS_SEED_KEYS = ('h', 'Omega_b', 'Omega_cdm', 'n_s', 'k_pivot', 'tau_reio', 'T_cmb',
                    'N_ur', 'N_ncdm', 'm_ncdm', 'deg_ncdm', 'T_ncdm', 'w0_fld', 'wa_fld',
                    'Omega_Lambda', 'Omega_k')
_CLASS_LIST_KEYS = ('m_ncdm', 'deg_ncdm', 'T_ncdm')


def _cross_check(name, value, par, key, rtol=1e-6, atol=0.0):
    """Hard stop if control.par holds `key` and it disagrees with `value`."""
    if key not in par:
        return
    try:
        other = float(par[key])
    except (TypeError, ValueError):
        raise RuntimeError(f"control.par {key} = {par[key]!r} could not be evaluated")
    if not math.isclose(value, other, rel_tol=rtol, abs_tol=atol):
        raise RuntimeError(f"{name} mismatch: nbodykit_cosmology.txt {value!r} vs "
                           f"control.par {key} {other!r}; the two files disagree on "
                           "a seeding parameter")
    logger.info(f"  {name} cross-check OK (control.par {key} = {other!r})")


def load_gowerstreet2_cosmology(base_dir: str):
    """
    Load full cosmological parameters from a Gower Street 2 run.

    Returns the load_gowerstreet_cosmology dict (h, omega_b, omega_cdm, A_s, n_s,
    sigma8, N_eff, mnu, tau, w0, box_size, n_grid, z_initial, num_massive_nu,
    N_ur), plus Omega_m (nbodykit Omega0_m: cdm + b + massive nu at z=0) and wa
    (only when the run files define it). Batch W: one massive species carrying
    the whole mass, N_ur = 2.0328, N_eff = 3.046.
    """
    par = parse_control_par(os.path.join(base_dir, "control.par"))
    nbodykit_path = os.path.join(base_dir, 'nbodykit_cosmology.txt')
    if not os.path.exists(nbodykit_path):
        raise FileNotFoundError(f"nbodykit_cosmology.txt not found in {base_dir}; it is "
                                "the cosmology source for Gower Street 2 (no CLASS HDF5)")
    nb = parse_nbodykit_cosmology(nbodykit_path)
    logger.info(f"  Loaded nbodykit_cosmology.txt ({len(nb)} keys)")

    # Hard stop: every parameter that seeded the N-body run must be present
    missing = [k for k in _REQUIRED_NB if k not in nb]
    if missing:
        logger.error(f"  missing from nbodykit_cosmology.txt: {missing}; no defaults")
        raise RuntimeError(f"seeding parameters missing from {nbodykit_path}: "
                           f"{', '.join(missing)}; aborting (no silent fallback)")

    h = float(nb['h'])
    omega_b = float(nb['Omega_b'])
    omega_cdm = float(nb['Omega_cdm'])
    A_s = float(nb['A_s'])
    n_s = float(nb['n_s'])
    # w0 from nbodykit: control.par writes it as 2*cos(2pi/3), which evaluates to
    # -1.0000000000000004 and would switch on CAMB's dark-energy branch
    w0 = float(nb['w0_fld'])

    # Σm_ν: CLASS m_ncdm is a per-species mass, times deg_ncdm (CLASS default 1).
    # Batch W: N_ncdm = 1, m_ncdm = [0.0917], so the single species is the total.
    m_ncdm = _float_list(nb['m_ncdm'])
    deg_ncdm = _float_list(nb['deg_ncdm']) if 'deg_ncdm' in nb else [1.0] * len(m_ncdm)
    if 'N_ncdm' in nb and int(float(nb['N_ncdm'])) != len(m_ncdm):
        raise RuntimeError(f"N_ncdm = {nb['N_ncdm']} but m_ncdm has {len(m_ncdm)} entries")
    if len(deg_ncdm) != len(m_ncdm):
        raise RuntimeError("deg_ncdm and m_ncdm have different lengths")
    mnu = sum(m * d for m, d in zip(m_ncdm, deg_ncdm))
    logger.info(f"  mnu from nbodykit m_ncdm {m_ncdm} x deg {deg_ncdm} = {mnu:.6f} eV")
    # Neutrino setup for CAMB: equal-mass species only (its degenerate hierarchy)
    num_massive_nu = sum(deg_ncdm)
    if len(set(m_ncdm)) != 1 or num_massive_nu != int(num_massive_nu):
        raise RuntimeError(f"m_ncdm {m_ncdm} x deg {deg_ncdm}: only equal masses with an "
                           "integer total degeneracy map onto CAMB's neutrino setup")
    num_massive_nu = int(num_massive_nu)
    if 'T_ncdm' in nb:
        raise RuntimeError("nbodykit_cosmology.txt sets T_ncdm; N_eff below assumes "
                           "CLASS's default T_ncdm (0.71611)")

    # Cross-checks against control.par (the PKDGRAV side of the same run)
    _cross_check('h', h, par, 'h')
    _cross_check('n_s', n_s, par, 'dSpectral')
    _cross_check('A_s', A_s, par, 'dNormalization')
    _cross_check('w0', w0, par, 'w0', rtol=0.0, atol=1e-9)

    # wa: only when the run defines it (w0wa batches); never invented
    wa = None
    if 'wa_fld' in nb:
        wa = float(nb['wa_fld'])
        _cross_check('wa', wa, par, 'wa', rtol=0.0, atol=1e-9)
    elif 'wa' in par:
        raise RuntimeError("control.par sets wa but nbodykit_cosmology.txt has no "
                           "wa_fld; the two files disagree on the dark-energy model")

    sigma8 = float(nb['sigma8']) if 'sigma8' in nb else None
    if sigma8 is not None:
        _cross_check('sigma8', sigma8, par, 'dSigma8')

    # Omega_m: the physical matter density is nbodykit Omega0_m. control.par
    # dOmega0 = 1 - dOmegaDE is larger by the radiation density, which PKDGRAV
    # (no dOmegaRad) lumps into its matter term; the shell normalisation in
    # load_simulation_robust uses dOmega0 through glass, as the N-body did.
    Omega_m = float(nb['Omega0_m']) if 'Omega0_m' in nb else None
    if Omega_m is not None and 'dOmega0' in par and 'T_cmb' in nb and 'N_ur' in nb:
        omega_g = 2.4728e-5 * (float(nb['T_cmb']) / 2.7255) ** 4 / h ** 2
        omega_rad = omega_g * (1 + float(nb['N_ur']) * 7 / 8 * (4 / 11) ** (4 / 3))
        gap = float(par['dOmega0']) - Omega_m
        logger.info(f"  dOmega0 - Omega0_m = {gap:.3e} (radiation Omega_g + Omega_ur "
                    f"= {omega_rad:.3e})")
        if abs(gap - omega_rad) > 1e-6:
            logger.warning(f"  dOmega0 - Omega0_m = {gap:.3e} is not the radiation "
                           f"density {omega_rad:.3e}; check the run files")

    # N_eff from the CLASS species: N_ur plus each massive species
    N_ur = float(nb['N_ur'])
    N_eff = N_ur + _NEFF_PER_NCDM * num_massive_nu

    # tau_reio: not seeding-critical; same fallback as gowerstreet.py
    if 'tau_reio' in nb:
        tau = float(nb['tau_reio'])
        logger.info(f"  tau from nbodykit_cosmology.txt: {tau:.6f}")
    else:
        tau = 0.0544
        logger.warning(f"  tau fallback (not in nbodykit_cosmology.txt): {tau:.6f}")

    # Box parameters from control.par
    box_size = par.get('dBoxSize')
    n_grid = par.get('nGrid')
    z_initial = par.get('dRedFrom')

    cosmo = {
        'h': h,
        'omega_b': omega_b,
        'omega_cdm': omega_cdm,
        'A_s': A_s,
        'n_s': n_s,
        'sigma8': sigma8,
        'N_eff': N_eff,
        'mnu': mnu,
        'tau': tau,
        'w0': w0,
        'box_size': float(box_size) if box_size else None,
        'n_grid': int(n_grid) if n_grid else None,
        'z_initial': float(z_initial) if z_initial else None,
        'Omega_m': Omega_m,
        'num_massive_nu': num_massive_nu,
        'N_ur': N_ur,
    }
    if wa is not None:
        cosmo['wa'] = wa
    return cosmo


def theory_inputs(base_dir: str) -> dict:
    """
    Inputs of the validator's theory benchmark (validate.py), one dict per code:

    'class': the CLASS parameters that seeded the N-body, read from
             nbodykit_cosmology.txt (_CLASS_SEED_KEYS), all but A_s, which the
             validator sets from sigma8.
    'camb':  the CAMB benchmark modes' inputs, from load_gowerstreet2_cosmology,
             with the same neutrino setup as the producer.
    """
    c = load_gowerstreet2_cosmology(base_dir)
    nb = parse_nbodykit_cosmology(os.path.join(base_dir, 'nbodykit_cosmology.txt'))
    missing = [k for k in ('N_ncdm', 'Omega_Lambda') if k not in nb]
    if missing:
        raise RuntimeError(f"seeding parameters {missing} missing from "
                           f"{base_dir}/nbodykit_cosmology.txt; no defaults")
    class_params = {}
    for k in _CLASS_SEED_KEYS:
        if k not in nb:
            continue
        if k in _CLASS_LIST_KEYS:
            class_params[k] = ','.join(repr(x) for x in _float_list(nb[k]))
        elif k == 'N_ncdm':
            class_params[k] = int(float(nb[k]))
        else:
            class_params[k] = float(nb[k])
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


# ==============================================================================
# Shells
# ==============================================================================
def _shell_path(sim, step):
    # same file naming as glass.ext.pkdgrav's NpyLoader
    tag = "lightcone" if step > 1 else "incomplete"
    return os.path.join(sim.dir, f"{sim.outname}.{step:05d}.{tag}.npy")


def read_shell(sim, step, z_near, z_far, nside):
    """
    One lightcone shell as an overdensity map at `nside`, with the
    glass.ext.pkdgrav.read_gowerst convention: particle-conserving ud_grade,
    then counts / nbar - 1, where nbar comes from the nGrid^3 mean density and
    the shell's comoving volume in the PKDGRAV background (sim.cosmology).
    The PKDGRAV background uses dOmega0 (matter plus radiation), as the N-body did.
    """
    data = np.load(_shell_path(sim, step))
    particles = data.sum()
    native = hp.get_nside(data)
    if nside != native:
        # int64 first: ud_grade keeps the uint16 dtype, and summed counts wrap
        # past 65535 at low nside (W/001: Nside <= 128); identical results otherwise
        data = hp.ud_grade(data.astype(np.int64), nside, power=-2)
        if data.sum() != particles:
            raise ValueError(f"step {step}: resampling {native} -> {nside} lost particles")
    boxsize = sim.parameters["dBoxSize"] / sim.cosmology.h
    density = (sim.parameters["nGrid"] / boxsize) ** 3
    nbar = density * sim.cosmology.comoving_volume(z_near, z_far) / data.size
    return data / nbar - 1.0


def load_simulation_robust(gowerst_path, z_max, nside, allow_gaps=False):
    """
    Load the shells up to z_max as overdensity maps at `nside`.

    Returns the gowerstreet.load_simulation_robust contract:
        (sim, cosmo, shell_windows, base_shells, actual_indices)
    Missing shell files below z_max raise ValueError (listing the steps) unless
    allow_gaps=True, which loads the shells present and skips the rest.
    """
    try:
        sim = glass.ext.pkdgrav.load(gowerst_path)
    except ValueError as e:
        logger.error(f"Failed to load {gowerst_path}: {e}")
        raise  # re-raise so the caller can skip this sim

    cosmo = sim.cosmology

    # z_values.txt gives the step behind each shell and must agree with run.log;
    # the edges themselves come from run.log (as in v1), since z_values.txt is
    # rounded to 1e-6 (a 1.3e-4 volume error on the nearest shell)
    zgrid_txt, steps = read_z_values(os.path.join(sim.dir, "z_values.txt"))
    zgrid = np.asarray(sim.redshifts)
    if len(zgrid_txt) != len(zgrid) or not np.allclose(zgrid_txt, zgrid, rtol=0, atol=1e-5):
        raise ValueError("z_values.txt and run.log disagree on the shell redshifts")
    shell_windows = glass.tophat_windows(zgrid)

    valid_indices = [i for i, s in enumerate(shell_windows) if s.zeff <= z_max]
    missing = [int(steps[i]) for i in valid_indices
               if not os.path.exists(_shell_path(sim, steps[i]))]
    if missing:
        logger.warning(f"    {len(missing)} of {len(valid_indices)} shells at z <= {z_max} "
                       f"missing (steps {missing})")
        if not allow_gaps:
            raise ValueError(f"{len(missing)} of {len(valid_indices)} shells at z <= "
                             f"{z_max} missing (steps {missing}); a gap in the base "
                             "shells breaks the lensing integral")

    base_shells = []
    actual_indices = []
    for i in valid_indices:
        if int(steps[i]) in missing:
            continue
        delta = read_shell(sim, int(steps[i]), zgrid[i], zgrid[i + 1], nside)
        base_shells.append(delta.astype(np.float32))
        actual_indices.append(i)
        logger.info(f"    Loaded shell {i} (step {steps[i]}, z={shell_windows[i].zeff:.2f})")

    if not allow_gaps and len(base_shells) < 10:
        raise ValueError("Loaded fewer than 10 shells. Check simulation files.")

    return sim, cosmo, shell_windows, base_shells, actual_indices


# ==============================================================================
# Resolution
# ==============================================================================
def resolve(sim_name=None, serial=None, sim_dir=None):
    """Gower Street 2 base-sim resolution: explicit dir > local data_gower2.

    There is no serial mapping file for Gower Street 2 yet, so serials raise.
    """
    if serial is not None:
        raise ValueError("gowerstreet2 has no serial mapping; pass sim_dir")
    if sim_dir:
        return sim_dir, os.path.basename(os.path.normpath(sim_dir))
    if sim_name:
        for root in ('data_gower2', os.path.join(os.getcwd(), 'data_gower2')):
            cand = os.path.join(root, sim_name)
            if os.path.isdir(cand):
                return cand, sim_name
    raise ValueError("gowerstreet2.resolve needs sim_dir or sim_name (local data_gower2)")
