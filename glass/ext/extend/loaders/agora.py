"""glass.ext.extend.loaders.agora: loader for the Agora simulation (Omori et al. 2024, MNRAS
530, 5030; arXiv:2212.07420), built on the MultiDark-Planck2 (MDPL2) N-body simulation.

The layout below follows the Agora data release (/global/cfs/cdirs/cmb/data/agora/
at NERSC).

Released convergence (raytrace/fullcmbkappa/...zs1.k_highzadded.fits): ray-traced,
not Born, with GRayTrix through the simulation's lensing-potential planes, with the remainder
out to the CMB source plane (zs = 1089) added analytically ("k_highzadded").
The convergence of this package (glass.lensing.MultiPlaneConvergence) is the discretised
Born integral along the undeflected line of sight, so Agora's map is an independent
ray-traced reference. Its analytic high-z term is a different mechanism from the
generated ladder; the two should not be assumed interchangeable.

Mass shells (misc/redshifts/agora_shell_redshifts.txt and
rawshells/density/agora_density.tar):
  - 253 shells (index 0-252) of 25 Mpc/h on a regular comoving grid, out to
    z_up = 8.6251 for shell 252 (the paper's "z = 8.6"). See AGORA_N_SHELLS.
  - Units: the redshift table is in Mpc (no h), the density filenames in Mpc/h
    (36.8895 Mpc x h = 25.00 Mpc/h). Convert before cross-referencing the two.
  - Canonical filename: mdpl2_density_{index}_{chi_low}_{chi_up}.fits, chi in Mpc/h
    (see AGORA_DENSITY_FILENAME_TEMPLATE). The tar also holds non-canonical members
    (a duplicated shell 0, an off-grid shell 1, and a file with no shell index);
    load_shells() builds filenames from the grid formula, so it never picks them.
  - Format: HEALPix Nside 8192, RING, float32 particle counts per pixel (not
    overdensity).

Cosmology: one fixed MDPL2/Planck-2013 cosmology for the whole suite, not one per
realisation as for Gower Street (per-sim HDF5) or CosmoGrid (per-run params.yml).
The values come from misc/camb/mdpl2_params.ini, the CAMB ini file of Agora's own
theory pipeline, with A_s = 2.0983651e-9 and n_s = 0.96 at the CAMB default pivot
0.05 Mpc^-1. sigma8 = 0.818 (AGORA_SIGMA8_TARGET) is derived from them and kept as a
cross-check value.

Policy (as in cosmogrid.py and gowerstreet.py): stop rather than guess. Every value
below has a stated source; none is a silent default.
"""

import logging
import os

import numpy as np

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# MDPL2 / Agora fixed cosmology – single suite-wide cosmology, no per-run file.
# Every value below has a stated source.
# ---------------------------------------------------------------------------

# h: Omori et al. 2024 Table 1, and misc/camb/mdpl2_params.ini ("hubble = 67.77").
AGORA_H = 0.6777

# Omega_b/Omega_cdm/Omega_m: from the physical densities in misc/camb/mdpl2_params.ini
# (ombh2 = Omega_b * h^2, omch2 = Omega_cdm * h^2, the CAMB convention).
# Omega_b, Omega_cdm and Omega_m are derived from them rather than hardcoded
# separately, so the two representations cannot drift apart.
AGORA_OMBH2 = 0.0221399    # mdpl2_params.ini: ombh2
AGORA_OMCH2 = 0.1189110    # mdpl2_params.ini: omch2
AGORA_OMNUH2 = 0.0         # mdpl2_params.ini: omnuh2 = 0 (massless neutrinos)
AGORA_OMEGA_B = AGORA_OMBH2 / AGORA_H ** 2
AGORA_OMEGA_CDM = AGORA_OMCH2 / AGORA_H ** 2
AGORA_OMEGA_M = AGORA_OMEGA_B + AGORA_OMEGA_CDM
# Cross-check: 0.307115 is also the "omegam" value in
# raytrace/fullcmbkappa/raytrace16384_ip20_cmbkappa.log and the MDPL2 Omega_m of
# Klypin et al. 2016 (MNRAS 457, 4340). The assert fails at import time if the
# constants above are edited inconsistently.
assert abs(AGORA_OMEGA_M - 0.307115) < 1e-5, (
    "derived Omega_m no longer matches the confirmed raytrace-log/Klypin+16 value "
    "0.307115 -- check the AGORA_OMBH2/AGORA_OMCH2/AGORA_H constants above")

# n_s: misc/camb/mdpl2_params.ini, "scalar_spectral_index = 0.96" (the
# Planck-2013 baseline value also used by Klypin et al. 2016).
AGORA_N_S = 0.96

# A_s: misc/camb/mdpl2_params.ini, "scalar_amp = 2.0983651e-9" at
# "pivot_scalar = 0.05" (Mpc^-1). CAMB's default pivot_scalar is also 0.05 Mpc^-1
# (theory.py's InitPower.set_params call does not pass a pivot), so the value is
# used directly with no pivot correction.
AGORA_A_S = 2.0983651e-9
AGORA_PIVOT_SCALAR = 0.05    # Mpc^-1, mdpl2_params.ini's pivot_scalar (== CAMB default)

# sigma8: Omori et al. 2024, Table 1 footnote: "the original simulation uses
# sigma8=0.8288. However, it is found that the amplitude of the matter power
# spectrum matches better with sigma8=0.818". Agora adopts 0.818. (Klypin et al.
# 2016 give 0.8228 for the same run, differing from the footnote in the third digit;
# this does not affect the value below.) With A_s and n_s set directly, sigma8 is a derived
# quantity rather than a calibration anchor: CAMB run with the constants in this
# module should give get_sigma8_0() close to 0.818. That check is not done here,
# because this module does not import camb (as in cosmogrid.py).
# get_target_sigma8() returns this value as a cross-check target.
AGORA_SIGMA8_TARGET = 0.818

# w0/wa: mdpl2_params.ini, "w = -1", "wa = 0".
AGORA_W0 = -1.0
AGORA_WA = 0.0

# Neutrinos: mdpl2_params.ini, "omnuh2 = 0", "massless_neutrinos = 3.046",
# "massive_neutrinos = 0", i.e. massless neutrinos with N_eff = 3.046.
AGORA_N_EFF = 3.046
AGORA_MNU = 0.0

# T_cmb: mdpl2_params.ini, "temp_cmb = 2.7255". Not part of the suite-agnostic
# cosmology dict (no other loader carries it, and CAMB's default already matches);
# kept as a documented constant.
AGORA_TCMB = 2.7255

# tau: not in mdpl2_params.ini (a matter-power-only CAMB run has no reionisation
# settings) and irrelevant to collisionless N-body initial conditions. The CMB
# lensing potential is insensitive to tau, so the CosmoGrid fallback value is reused.
AGORA_TAU_FALLBACK = 0.066

# Box / particle metadata (Omori+24 Table 1)
AGORA_BOX_SIZE = 1000.0           # h^-1 Mpc ("1 h^-1 Gpc")
AGORA_N_PART_PER_SIDE = 3840      # N_part^3 = 3840**3 total particles (not an FFT grid)
AGORA_Z_INITIAL = 120.0

# CAMB run settings in mdpl2_params.ini (not cosmology, but relevant to the accuracy
# and nonlinear treatment a theory comparison should match):
# do_nonlinear=3, l_max_scalar=11000, accuracy_boost=2.

# ---------------------------------------------------------------------------
# Shell / ray-tracing geometry
# ---------------------------------------------------------------------------
AGORA_SHELL_THICKNESS_MPC_H = 25.0    # = 36.8895 Mpc (see module docstring)
AGORA_SHELL_NSIDE = 8192              # release resolution (density + kappa)
AGORA_RAYTRACE_NSIDE = 16384          # psi planes; intermediate only
AGORA_N_SHELLS = 253                  # index 0..252 (agora_shell_redshifts.txt);
                                       # one source plane per density shell in the
                                       # "zs1..zs253" weak-lensing product naming
AGORA_Z_MAX_SHELLS = 8.6251           # shell 252's z_up (the paper's "z=8.6"); not
                                       # the convergence source redshift (see
                                       # AGORA_ZS_SOURCE, reached via k_highzadded)
AGORA_CHI_MAX_MPC_H = 6325.0          # shell 252's chi_up (9333.0382 Mpc) in Mpc/h;
                                       # = 253 * 25 Mpc/h, so the shell grid is
                                       # regular with no partial final shell
AGORA_ZS_SOURCE = 1089.0              # CMB source redshift of the released
                                       # convergence map (via k_highzadded)
AGORA_DS_SOURCE_MPC_H = 9486.71       # comoving distance to AGORA_ZS_SOURCE
AGORA_SHELL_FILE_BYTES = 3_221_233_920   # density shells and the kappa map
AGORA_DENSITY_TAR_PATH = "rawshells/density/agora_density.tar"
AGORA_DENSITY_FILENAME_TEMPLATE = "mdpl2_density_{index}_{chi_low_mpch}_{chi_up_mpch}.fits"
AGORA_REDSHIFTS_FILE = "misc/redshifts/agora_shell_redshifts.txt"
AGORA_REDSHIFTS_FILE_UNIT = "Mpc"     # not Mpc/h; see the module docstring
AGORA_KAPPA_RELEASE_PATH = (
    "raytrace/fullcmbkappa/raytrace16384_ip20_cmbkappa.zs1.k_highzadded.fits")
AGORA_NERSC_BASE = "/global/cfs/cdirs/cmb/data/agora/"   # world-readable
# Non-canonical members of the density tar: a duplicated shell 0
# (mdpl2_density_0_0_10.fits and mdpl2_density_0_0_25.fits), an off-grid shell 1
# (10_20 instead of the 25 Mpc/h spacing), and a stray mdpl2_density_100Mpch.fits
# with no shell index. load_shells() builds filenames from the grid formula, so it
# never produces these names; see its docstring.
AGORA_KNOWN_ANOMALOUS_FILENAMES = (
    "mdpl2_density_0_0_10.fits",
    "mdpl2_density_100Mpch.fits",
)


def load_agora_cosmology(metadata_path: str = None) -> dict:
    """Return the fixed MDPL2/Agora cosmology in the suite-agnostic dict contract
    (same keys as load_gowerstreet_cosmology / load_cosmogrid_cosmology).

    Unlike Gower Street or CosmoGrid this is not read per realisation: Agora is one
    box with one cosmology, hardcoded above with a source for every value. All the
    seeding-critical values (h, Omega_b, Omega_cdm, Omega_m, A_s, n_s, w0, wa, mnu,
    N_eff) come from misc/camb/mdpl2_params.ini.

    A_s is AGORA_A_S = 2.0983651e-9 at pivot_scalar = 0.05 Mpc^-1 (CAMB's default
    pivot). sigma8 (AGORA_SIGMA8_TARGET) is included in the dict as a derived
    cross-check value, not the calibration anchor (see the module docstring);
    get_target_sigma8() returns it, and it is consistent with A_s for this suite.

    metadata_path: optional hook for cross-checking against an Agora metadata file.
    Not implemented: mdpl2_params.ini is transcribed into the constants above, not
    parsed here. Passing a path raises NotImplementedError rather than silently
    skipping the check.
    """
    cosmology = {
        'h': AGORA_H,
        'omega_b': AGORA_OMEGA_B,
        'omega_cdm': AGORA_OMEGA_CDM,
        'A_s': AGORA_A_S,
        'n_s': AGORA_N_S,
        'sigma8': AGORA_SIGMA8_TARGET,
        'N_eff': AGORA_N_EFF,
        'mnu': AGORA_MNU,
        'tau': AGORA_TAU_FALLBACK,
        'w0': AGORA_W0,
        'wa': AGORA_WA,
        'box_size': AGORA_BOX_SIZE,
        'n_grid': None,           # Agora is particle-based (N_part=3840**3), not grid-based
        'z_initial': AGORA_Z_INITIAL,
        'num_massive_nu': 0,      # massless neutrinos only (mdpl2_params.ini)
        'N_ur': AGORA_N_EFF,
    }
    logger.info(f"  Agora/MDPL2 fixed cosmology: h={AGORA_H:.4f} "
                f"Om={AGORA_OMEGA_M:.6f} Ob={AGORA_OMEGA_B:.6f} "
                f"A_s={AGORA_A_S:.7e} ns={AGORA_N_S:.3f} "
                f"(sigma8={AGORA_SIGMA8_TARGET:.3f} is a derived cross-check, "
                "not the calibration anchor)")

    if metadata_path is not None:
        if not os.path.exists(metadata_path):
            raise FileNotFoundError(
                f"Agora metadata path given but not found: {metadata_path}")
        # mdpl2_params.ini is transcribed into the module constants rather than
        # parsed. A parser here would check every hardcoded value above and stop
        # on any mismatch.
        raise NotImplementedError(
            "Agora metadata cross-check not implemented -- mdpl2_params.ini has been "
            "read manually into the module constants, not parsed here yet (see "
            "module docstring)")

    return cosmology


def theory_inputs(base_dir: str = None) -> dict:
    """Inputs of the validator's theory benchmark (validate.py), one dict per code.

    'class': None. Agora is CAMB-seeded (mdpl2_params.ini), so there are no CLASS
             seeding parameters; use a CAMB --theory-mode.
    'camb':  the CAMB benchmark modes' inputs, kept exactly as the validator has
             always used them: this module's constants and CAMB's default neutrino
             setup (nnu = 3.044; the mass is zero, so the species count is moot).
             mdpl2_params.ini has N_eff = 3.046, which the producer uses.
    base_dir is unused (one fixed cosmology); it keeps the loaders' signature.
    """
    c = load_agora_cosmology()
    camb_params = {
        'h': c['h'],
        'omega_b': c['omega_b'],
        'omega_cdm': c['omega_cdm'],
        'n_s': c['n_s'],
        'mnu': c['mnu'],
        'tau': c['tau'],
        'w0': c['w0'],
        'nnu': 3.044,
        'num_massive_neutrinos': 1,
    }
    return {'class': None, 'camb': camb_params}


def get_target_sigma8() -> float:
    """Agora's sigma8 cross-check value, 0.818 (Omori et al. 2024, Table 1 footnote:
    the value that matches the matter power spectrum better than the original N-body
    sigma8). With A_s and n_s set directly (AGORA_A_S, AGORA_N_S), this is not the
    calibration route for this suite; it serves cross-checks. Same contract as cosmogrid.get_target_sigma8 but with no argument,
    since there is one Agora cosmology rather than one per run directory.
    """
    return AGORA_SIGMA8_TARGET


def load_shell_redshift_table(base_dir: str) -> dict:
    """Parse AGORA_REDSHIFTS_FILE (misc/redshifts/agora_shell_redshifts.txt) into
    {shell_index: {chi_low_mpc, chi_mid_mpc, chi_up_mpc, z_low, z_mid, z_up}}.

    Columns are whitespace-separated: shellnum chi_low chi_mid chi_up z_low z_mid
    z_up, chi in Mpc (not Mpc/h; see AGORA_REDSHIFTS_FILE_UNIT and the module
    docstring). Blank lines and '#'-prefixed comments are skipped; any other row
    that is not exactly 7 whitespace-separated numeric fields raises ValueError,
    since it means the file format differs from the one this loader assumes and
    guessing which columns shifted would be unsafe.

    Does not require exactly AGORA_N_SHELLS (253) rows: a local smoke-test bundle
    may legitimately ship the full redshift table (it is tiny, 13.7 KB) alongside
    only a handful of density shells, or a synthetic test fixture may define just
    the few shells it needs. Callers that need specific shell indices (load_shells
    below) check for those explicitly and hard-stop if missing.
    """
    path = os.path.join(base_dir, AGORA_REDSHIFTS_FILE)
    if not os.path.exists(path):
        raise FileNotFoundError(f"Agora shell redshift table not found: {path}")
    rows = {}
    with open(path) as f:
        for lineno, raw in enumerate(f, start=1):
            line = raw.strip()
            if not line or line.startswith('#'):
                continue
            parts = line.split()
            if len(parts) != 7:
                raise ValueError(
                    f"{path}:{lineno}: expected 7 columns (shellnum chi_low chi_mid "
                    f"chi_up z_low z_mid z_up), got {len(parts)}: {line!r} -- "
                    "refusing to guess which columns shifted")
            try:
                idx = int(float(parts[0]))
                chi_low, chi_mid, chi_up, z_low, z_mid, z_up = (
                    float(x) for x in parts[1:])
            except ValueError as exc:
                raise ValueError(f"{path}:{lineno}: non-numeric row: {line!r}") from exc
            rows[idx] = dict(chi_low_mpc=chi_low, chi_mid_mpc=chi_mid,
                             chi_up_mpc=chi_up, z_low=z_low, z_mid=z_mid, z_up=z_up)
    if len(rows) != AGORA_N_SHELLS:
        logger.info(f"  Agora redshift table at {path} has {len(rows)} rows "
                    f"(the canonical full table has {AGORA_N_SHELLS}) -- fine for a "
                    "partial local bundle, just noting the difference")
    return rows


def load_shells(base_dir: str, z_max: float, nside: int, shell_range: tuple = None):
    """Load canonical Agora density shells as overdensity maps, converted from raw
    particle counts. File format (see the module docstring for details and sources):
      - Nside=8192, RING ordering, float32, one particle count per pixel
        (non-negative near-integers, not overdensity).
      - Canonical filename: AGORA_DENSITY_FILENAME_TEMPLATE, chi in Mpc/h on the
        25 Mpc/h grid (AGORA_SHELL_THICKNESS_MPC_H), 253 shells total
        (AGORA_N_SHELLS), index 0..252.
      - Path: base_dir / dirname(AGORA_DENSITY_TAR_PATH) / filename, i.e.
        base_dir/rawshells/density/mdpl2_density_..., following the release
        directory layout rather than a flattened bundle. AGORA_REDSHIFTS_FILE
        (base_dir/misc/redshifts/...) is read the same way.

    Returns the load_simulation_robust / cosmogrid.load_simulation contract:
        (sim, cosmo, shell_windows, base_shells, actual_indices)
    sim/cosmo are None (nothing downstream consumes them). actual_indices are
    POSITIONS into the returned shell_windows (matching cosmogrid's convention),
    not absolute Agora shell numbers -- e.g. loading shell_range=(135, 155) with no
    z_max cut returns shell_windows of length 21 and actual_indices == list(range(21)).

    shell_range: optional (lo, hi) inclusive Agora shell-index bounds, both in
    [0, AGORA_N_SHELLS - 1]. Defaults to the full canonical set (0, 252). Pass an
    explicit range to work with a partial local bundle without the full
    253-shell, 796 GB production tar, e.g. a 21-shell bundle (shells 135-155 at
    Nside=512, shell_range=(135, 155)). AGORA_REDSHIFTS_FILE is still read in full
    (it is small, 13.7 KB, and expected to ship with any partial bundle); only the
    density FITS files for the requested range need to be on disk.

    Pre-degraded local copies: when `nside` is below AGORA_SHELL_NSIDE (8192),
    a file named like the canonical one but with "_ns{nside}.fits" instead of
    ".fits" (e.g. mdpl2_density_135_3375_3400_ns512.fits) is preferred over the
    native-resolution file if present, skipping the runtime ud_grade. This lets a
    laptop-sized bundle (e.g. at Nside=512) be used directly. Falls back to the
    native file plus a runtime degrade when no pre-degraded copy exists.

    Every candidate shell's chi boundaries (from AGORA_REDSHIFTS_FILE, converted
    Mpc -> Mpc/h) are checked against the regular 25 Mpc/h grid before its
    filename is constructed. This excludes the non-canonical tar members
    (mdpl2_density_0_0_10.fits, the off-grid shell-1 file, the file with no shell
    index) by construction: filenames are built from the grid formula, never taken
    from a directory listing.

    nside: the requested output resolution. Each file's native Nside is read per
    file (hp.get_nside) rather than assumed to be AGORA_SHELL_NSIDE (8192), since
    a local bundle may be pre-degraded (e.g. to Nside=512). A native Nside above
    8192 raises, as no Agora product has one (the file would be corrupt or
    mislabelled). If the requested nside is below a shell's native Nside, the map
    is degraded as in glass.ext.pkdgrav.read_gowerst's "nside is not None and
    nside != native" ud_grade, with the same particle-count-conserving convention
    (power=-2, with a check that the total count is conserved, as in read_gowerst
    and cosmogrid.build_shells_file). Requesting an nside above a shell's native
    Nside (upgrading) is refused.

    The overdensity uses the empirical per-map mean (nbar = counts.mean()), as in
    cosmogrid.load_simulation, rather than glass.ext.pkdgrav.read_gowerst's
    theoretical convention (particle number density
    AGORA_N_PART_PER_SIDE**3/AGORA_BOX_SIZE**3 times the shell's comoving volume,
    divided by npix). The shells are full density: for shell 145 at Nside=512 the
    measured mean is 74800.78 counts/px against a theoretical 74822/px (0.03%
    agreement), as for Gower Street's PKDGRAV3 output. The empirical mean is used
    because it is invariant to any uniform rescaling of a file, so the overdensity
    is correct whichever convention was used to degrade a local copy (a copy
    degraded by averaging instead of summing has counts lower by
    (8192/512)**2 = 256 at Nside=512). The theoretical value is computed and logged
    per shell as a diagnostic only.
    """
    import glass    # lazy import, mirrors cosmogrid.load_simulation
    import healpy as hp    # lazy import, mirrors cosmogrid.build_shells_file

    lo, hi = shell_range if shell_range is not None else (0, AGORA_N_SHELLS - 1)
    if not (0 <= lo <= hi <= AGORA_N_SHELLS - 1):
        raise ValueError(f"shell_range {shell_range} out of bounds "
                         f"[0, {AGORA_N_SHELLS - 1}]")

    redshift_table = load_shell_redshift_table(base_dir)

    # Build the canonical filename for every index in range, cross-checked against
    # the redshift table and the regular grid; hard-stop on any mismatch rather
    # than silently accept an off-grid/anomalous shell.
    candidates = []
    for idx in range(lo, hi + 1):
        row = redshift_table.get(idx)
        if row is None:
            raise FileNotFoundError(
                f"Shell index {idx} missing from {AGORA_REDSHIFTS_FILE} in "
                f"{base_dir} -- cannot validate its chi boundaries")
        if row['z_low'] > z_max:
            # A tophat window's zeff lies within [z_low, z_up], so z_low > z_max
            # can never pass the zeff <= z_max cut below. Skip before the
            # file-existence check: a base-region bundle (e.g. shells 0-155 for
            # z_max=2.0) must not be required to ship the high-z shells it will
            # never use.
            continue
        chi_low_mpch = row['chi_low_mpc'] * AGORA_H
        chi_up_mpch = row['chi_up_mpc'] * AGORA_H
        expected_low = idx * AGORA_SHELL_THICKNESS_MPC_H
        expected_up = (idx + 1) * AGORA_SHELL_THICKNESS_MPC_H
        if abs(chi_low_mpch - expected_low) > 0.5 or abs(chi_up_mpch - expected_up) > 0.5:
            raise ValueError(
                f"Shell {idx}: chi boundaries [{chi_low_mpch:.2f}, "
                f"{chi_up_mpch:.2f}] Mpc/h (converted from {AGORA_REDSHIFTS_FILE}'s "
                f"Mpc units) do not match the canonical "
                f"{AGORA_SHELL_THICKNESS_MPC_H} Mpc/h grid "
                f"[{expected_low:.2f}, {expected_up:.2f}] -- refusing an off-grid/"
                "anomalous shell rather than guessing its filename")
        filename = AGORA_DENSITY_FILENAME_TEMPLATE.format(
            index=idx, chi_low_mpch=round(expected_low), chi_up_mpch=round(expected_up))
        if filename in AGORA_KNOWN_ANOMALOUS_FILENAMES:
            raise RuntimeError(
                f"constructed canonical filename {filename} matches a known-"
                "anomalous member -- this should be impossible from the regular "
                "grid formula; check AGORA_SHELL_THICKNESS_MPC_H and the redshift "
                "table parsing above")
        # Density files live in the same subdirectory as the tar
        # (rawshells/density/), following the release layout; a local bundle is
        # expected to keep that subdirectory rather than flatten it into base_dir.
        density_dir = os.path.join(base_dir, os.path.dirname(AGORA_DENSITY_TAR_PATH))
        native_path = os.path.join(density_dir, filename)
        # A pre-degraded local copy ("..._ns{nside}.fits") matching the requested
        # nside is preferred when it exists: it avoids a runtime ud_grade.
        want_pregraded = nside is not None and nside != AGORA_SHELL_NSIDE
        pregraded_path = (os.path.join(density_dir, filename.replace(
            ".fits", f"_ns{nside}.fits")) if want_pregraded else None)
        if want_pregraded and os.path.exists(pregraded_path):
            path, is_pregraded = pregraded_path, True
        elif os.path.exists(native_path):
            path, is_pregraded = native_path, False
        else:
            tried = [native_path] + ([pregraded_path] if want_pregraded else [])
            raise FileNotFoundError(
                f"No Agora shell file found for shell {idx}: tried "
                f"{' and '.join(tried)} -- neither the native-resolution "
                f"canonical file nor a pre-degraded _ns{nside}.fits copy exists")
        candidates.append((idx, path, is_pregraded, row['z_low'], row['z_up']))

    # z-grid for glass.tophat_windows: contiguous boundaries across the loaded
    # range. Does not need to start at z=0 -- a partial bundle (e.g. shells
    # 135-155) is a valid, if physically mid-lightcone, set of tophat windows for
    # loader smoke tests; it is not meant to feed a full production ladder.
    zgrid = np.array([candidates[0][3]] + [c[4] for c in candidates])
    shell_windows = glass.tophat_windows(zgrid)

    target = [i for i in range(len(candidates)) if shell_windows[i].zeff <= z_max]
    if not target:
        raise ValueError(
            f"No shells in Agora index range [{lo},{hi}] have zeff <= z_max={z_max}")

    particle_density_mpch3 = AGORA_N_PART_PER_SIDE ** 3 / AGORA_BOX_SIZE ** 3

    base_shells = []
    actual_indices = []
    for i in target:
        idx, path, is_pregraded, _, _ = candidates[i]
        counts = hp.read_map(path, nest=False, dtype=np.float32)
        native_nside = hp.get_nside(counts)
        if native_nside > AGORA_SHELL_NSIDE:
            # AGORA_SHELL_NSIDE (8192) is the release resolution, so no Agora file
            # should exceed it. A lower native Nside is allowed: local bundles and
            # test fixtures are pre-degraded copies.
            raise ValueError(f"{path}: native Nside {native_nside} exceeds the "
                             f"known release resolution {AGORA_SHELL_NSIDE} -- "
                             "file is corrupt or mislabelled")

        total_before = float(counts.sum())
        if nside is not None and nside != native_nside:
            if nside > native_nside:
                raise ValueError(
                    f"Cannot upgrade Agora shells: requested nside={nside} > "
                    f"native {native_nside}")
            # count-conserving degrade, mirroring glass.ext.pkdgrav.read_gowerst's
            # inline downgrade and cosmogrid.build_shells_file's sum-degrade
            counts = hp.ud_grade(counts.astype(np.float64), nside, order_in='RING',
                                 order_out='RING', power=-2)
            total_after = float(counts.sum())
            if not np.isclose(total_after, total_before, rtol=1e-4):
                raise RuntimeError(
                    f"{path}: particle count changed on ud_grade "
                    f"({total_before} -> {total_after}) -- refusing a lossy degrade")

        npix = counts.size
        # nbar: empirical per-map mean (cosmogrid.load_simulation's convention),
        # not gowerstreet's theoretical particle_density*volume/npix convention.
        # It is invariant to any uniform rescaling of the file, so delta is
        # correct whichever convention (sum or average) was used to degrade a
        # local copy. See the docstring.
        nbar = float(counts.mean())
        if nbar <= 0:
            raise ValueError(
                f"{path}: non-positive empirical nbar ({nbar}) -- shell has zero "
                "or negative mean particle count, cannot form an overdensity")
        # Theoretical nbar, logged as a diagnostic only and never used for delta.
        # It should track the empirical value closely for a correctly prepared
        # full-density shell; a large deviation points to an input file degraded
        # by averaging rather than summing.
        row = redshift_table[idx]
        chi_low_mpch = row['chi_low_mpc'] * AGORA_H
        chi_up_mpch = row['chi_up_mpc'] * AGORA_H
        shell_volume_mpch3 = (4.0 / 3.0) * np.pi * (
            chi_up_mpch ** 3 - chi_low_mpch ** 3)
        nbar_theory = particle_density_mpch3 * shell_volume_mpch3 / npix
        nbar_ratio = nbar / nbar_theory if nbar_theory > 0 else float('nan')
        delta = (counts.astype(np.float64) / nbar - 1.0).astype(np.float32)
        base_shells.append(delta)
        actual_indices.append(i)
        logger.info(f"    Loaded Agora shell {idx} "
                    f"({'pre-degraded' if is_pregraded else 'native'} file, "
                    f"z={shell_windows[i].zeff:.3f}, "
                    f"nbar_empirical={nbar:.2f}/px, nbar_theory={nbar_theory:.2f}/px, "
                    f"nbar_ratio(empirical/theory)~{nbar_ratio:.4f}, npix={npix})")

    return None, None, shell_windows, base_shells, actual_indices


def get_shell_zgrid(base_dir: str, shell_range: tuple = None) -> np.ndarray:
    """Shell-boundary z-grid from AGORA_REDSHIFTS_FILE, mirroring
    cosmogrid.get_shell_zgrid's contract (used by glass.ext.extend.corrections to build
    glass.tophat_windows without re-reading every FITS file). Geometry only:
    unlike load_shells/get_shell_totals, it does not read the density FITS files
    and does not require them to be present.
    """
    lo, hi = shell_range if shell_range is not None else (0, AGORA_N_SHELLS - 1)
    redshift_table = load_shell_redshift_table(base_dir)
    z_low, z_up = [], []
    for idx in range(lo, hi + 1):
        row = redshift_table.get(idx)
        if row is None:
            raise FileNotFoundError(
                f"Shell index {idx} missing from {AGORA_REDSHIFTS_FILE} in {base_dir}")
        z_low.append(row['z_low'])
        z_up.append(row['z_up'])
    return np.concatenate([[z_low[0]], z_up])


def get_shell_totals(base_dir: str, nside: int, shell_range: tuple = None) -> np.ndarray:
    """Exact total particle count per shell (for Poisson shot noise C_SN=4pi/N),
    with the same contract as cosmogrid.get_shell_totals. Used by the shot-noise
    term in glass.ext.extend.corrections (exact per-shell counts instead of the box/ngrid
    volume estimate, as for cosmogrid).

    Reads each shell's raw counts again (load_shells returns only the
    overdensity, not the counts). This is cheap for Nside<=512 local bundles;
    at Nside=8192 it is a one-time cost per validation run, as for cosmogrid.
    """
    import healpy as hp

    lo, hi = shell_range if shell_range is not None else (0, AGORA_N_SHELLS - 1)
    redshift_table = load_shell_redshift_table(base_dir)
    density_dir = os.path.join(base_dir, os.path.dirname(AGORA_DENSITY_TAR_PATH))
    totals = []
    for idx in range(lo, hi + 1):
        row = redshift_table.get(idx)
        if row is None:
            raise FileNotFoundError(
                f"Shell index {idx} missing from {AGORA_REDSHIFTS_FILE} in {base_dir}")
        expected_low = idx * AGORA_SHELL_THICKNESS_MPC_H
        expected_up = (idx + 1) * AGORA_SHELL_THICKNESS_MPC_H
        filename = AGORA_DENSITY_FILENAME_TEMPLATE.format(
            index=idx, chi_low_mpch=round(expected_low), chi_up_mpch=round(expected_up))
        native_path = os.path.join(density_dir, filename)
        pregraded_path = os.path.join(density_dir, filename.replace(
            ".fits", f"_ns{nside}.fits")) if nside != AGORA_SHELL_NSIDE else None
        if pregraded_path is not None and os.path.exists(pregraded_path):
            path = pregraded_path
        elif os.path.exists(native_path):
            path = native_path
        else:
            raise FileNotFoundError(f"No Agora shell file found for shell {idx} "
                                    f"(tried {native_path}"
                                    f"{' and ' + pregraded_path if pregraded_path else ''})")
        counts = hp.read_map(path, nest=False, dtype=np.float32)
        totals.append(float(counts.sum()))
    return np.asarray(totals)


AGORA_LOCAL_DIR = "data_agora"   # local untracked data directory at the repo
                                  # root, like gowerstreet's data_gower and
                                  # cosmogrid's data_cosmogrid


def resolve(sim_dir=None, sim_name=None, serial=None):
    """Validate an Agora data directory and return (dir, short_name).

    Agora is one fixed simulation: there is no serial/CSV mapping (unlike Gower
    Street) and no per-run subdirectory naming (unlike CosmoGrid's run_NNNN), so
    this resolves by directory only. Priority: explicit sim_dir > local
    AGORA_LOCAL_DIR ("data_agora", cwd and cwd-relative), following
    gowerstreet.resolve's "explicit dir > local data_gower" convention
    (data_gower, data_cosmogrid and data_agora all live at the repo root). Unlike
    gowerstreet there is no per-sim subfolder under data_agora/: the whole suite
    is one directory, since Agora is a single fixed cosmology.

    The release directory /global/cfs/cdirs/cmb/data/agora/ contains
    rawshells/density/, raytrace/fullcmbkappa/, misc/redshifts/, misc/camb/ and
    misc/box_rotation_angles/, but this function does not dispatch on that
    structure; it is only an isdir check. load_shells() and
    load_shell_redshift_table() validate their own required paths
    (AGORA_REDSHIFTS_FILE, the density FITS files) rather than relying on
    resolve(), so a partial local bundle (e.g. shells 135-155 only) is a valid
    sim_dir even without the full density tar or raytrace/fullcmbkappa/.
    """
    if sim_name is not None or serial is not None:
        raise ValueError("agora resolves by sim_dir only -- there is no serial/CSV "
                         "mapping for this suite (single fixed cosmology)")
    if sim_dir is not None:
        if not os.path.isdir(sim_dir):
            raise FileNotFoundError(f"Agora data dir not found: {sim_dir}")
        return sim_dir, 'agora'
    for cand in (AGORA_LOCAL_DIR, os.path.join(os.getcwd(), AGORA_LOCAL_DIR)):
        if os.path.isdir(cand):
            return cand, 'agora'
    raise ValueError(
        f"agora resolve() needs sim_dir, or a local '{AGORA_LOCAL_DIR}/' "
        "directory (mirroring data_gower/data_cosmogrid's repo-root convention) "
        "-- neither was found")
