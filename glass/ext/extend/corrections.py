"""glass.ext.extend.corrections: Takahashi-style benchmark correction (shared).

theory × pixwin²(NSIDE) + Born-weighted base shot noise: known measurement
effects are added to the benchmark (correcting it, not replacing it; cf.
Takahashi et al. 2017, Eq. 5). Used by both the validator (--corrected-theory)
and glass-extend-pilotfig (--target corrected), so the physics lives in one place.
"""

import os
import re

import numpy as np
import healpy as hp


def born_base_shot_noise(production_dir, nside, suite="gowerstreet"):
    """Born-weighted shot-noise floor of the base-simulation shells (kappa C_SN).

    Reads the run's cosmology_used.txt for the cosmology and the base-sim
    source path; per-shell counts come from the suite loader (cosmogrid) or
    the mean-density volume estimate (gowerstreet). Raises on any missing
    ingredient; the caller decides whether that is fatal.
    """
    import camb
    import glass as _glass

    txt = open(os.path.join(production_dir, "cosmology_used.txt")).read()

    def _g(pat, default=None):
        mm = re.search(pat, txt, re.MULTILINE)
        return float(mm.group(1)) if mm else default

    h = _g(r"^h:\s*([\d.eE+-]+)")
    # base/ladder boundary of the run (runs written before the flag existed used 2.0)
    z_max_base = _g(r"^z_max_base:\s*([\d.eE+-]+)", 2.0)
    sim_dir = None
    for line in txt.splitlines():
        if line.startswith("Source:"):
            sim_dir = line.split("Source:", 1)[1].strip()
            break

    pars = camb.set_params(
        H0=100 * h, ombh2=_g(r"^omega_b:\s*([\d.eE+-]+)") * h ** 2,
        omch2=_g(r"^omega_cdm:\s*([\d.eE+-]+)") * h ** 2,
        ns=_g(r"^n_s:\s*([\d.eE+-]+)"), As=2.1e-9,
        mnu=_g(r"^mnu:\s*([\d.eE+-]+)"),
        # runs written before num_massive_nu was recorded all used 3
        num_massive_neutrinos=int(_g(r"^num_massive_nu:\s*(\d+)", 3)))
    w0 = _g(r"^w0:\s*([+-]?[\d.eE+-]+)")
    if w0 is not None and w0 != -1.0:
        pars.set_dark_energy(w=w0)
    res = camb.get_background(pars)

    if suite == "cosmogrid":
        from glass.ext.extend.loaders.cosmogrid import get_shell_zgrid, get_shell_totals
        base_z = get_shell_zgrid(sim_dir)
        totals = get_shell_totals(sim_dir, nside)
    elif suite == "agora":
        # Exact per-shell counts, as for cosmogrid. Agora's shells are full
        # density (the measured mean matches the particle-density-times-volume
        # prediction to 0.03%), so the shot-noise term is small either way.
        # Measured totals from get_shell_totals are still preferred over the
        # gowerstreet-style theoretical estimate in the `else` branch below,
        # as for cosmogrid.
        from glass.ext.extend.loaders.agora import get_shell_zgrid, get_shell_totals
        base_z = get_shell_zgrid(sim_dir)
        totals = get_shell_totals(sim_dir, nside)
    else:
        import glass.ext.pkdgrav as _gep
        base_z = np.asarray(_gep.load(os.path.join(sim_dir, "control.par")).redshifts)
        totals = None
        ngrid = _g(r"^n_grid:\s*([\d.eE+-]+)", 1080.0)
        box = _g(r"^box_size:\s*([\d.eE+-]+)", 1250.0)

    wins = list(_glass.tophat_windows(base_z))
    chi_s = res.comoving_radial_distance(1100.0)
    c_sn = 0.0
    for iw, w in enumerate(wins):
        if w.zeff > z_max_base:   # only base shells carry particle shot noise
            continue
        z = w.zeff
        chi = res.comoving_radial_distance(z) * h
        dchi = (res.comoving_radial_distance(float(np.max(w.za)))
                - res.comoving_radial_distance(float(np.min(w.za)))) * h
        if dchi <= 0 or chi <= 0 or chi >= chi_s * h:
            continue
        wk = (1.5 * pars.omegam * (1.0 / 2997.92458) ** 2
              * (1 + z) * chi * (1 - chi / (chi_s * h)) * dchi)
        if totals is not None:
            n_shell = float(totals[iw])
        else:
            vol = 4 * np.pi / 3 * ((chi + dchi / 2) ** 3 - (chi - dchi / 2) ** 3)
            n_shell = ngrid ** 3 * vol / box ** 3
        c_sn += wk ** 2 * 4 * np.pi / n_shell
    return c_sn


def corrected_benchmark(cl_theory, nside, production_dir, suite="gowerstreet",
                        warn=None):
    """theory × pixwin² + C_SN. Returns (cl_corrected, C_SN).

    C_SN is best-effort: on failure it is 0.0 and `warn` (if given) is called
    with the reason. The pixwin² part always applies.
    """
    lmax = len(cl_theory) - 1
    if lmax > 1.5 * nside and warn is not None:
        # At l/NSIDE ~ 2 the map no longer loses the full pixwin factor
        # (aliasing + shot-noise floor) and the corrected ratio rises by ~20%
        # (NSIDE 512); the model is only reliable up to l ~ 1.5 NSIDE.
        warn(f"lmax={lmax} > 1.5*NSIDE={int(1.5 * nside)}: pixwin correction is "
             f"outside its validity range; judge only l <~ {int(1.4 * nside)}")
    pw2 = hp.pixwin(nside, lmax=lmax) ** 2
    cl = cl_theory * pw2[:len(cl_theory)]
    c_sn = 0.0
    try:
        c_sn = born_base_shot_noise(production_dir, nside, suite)
        cl = cl + c_sn
    except Exception as e:
        if warn is not None:
            warn(f"shot-noise term skipped ({e}); pixwin^2 only")
    return cl, c_sn
