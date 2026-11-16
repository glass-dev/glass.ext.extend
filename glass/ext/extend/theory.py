"""glass.ext.extend.theory: CAMB setup from a normalized cosmology dict.

Suite-agnostic: loaders produce the normalized dict (h, omega_b, omega_cdm, A_s, n_s,
w0, tau, and the neutrino setup mnu, num_massive_nu, N_eff, N_ur, ...); this module
turns it into CAMBparams. Suite-specific
logic ends at the loader boundary, so nothing here depends on a particular suite.
"""

import logging

import camb

logger = logging.getLogger("glass.ext.extend.theory")


def setup_camb_from_cosmology(gs_cosmo: dict, lmax: int) -> camb.CAMBparams:
    """
    Create CAMB parameters matching the base-simulation cosmology.

    Handles dark-matter-only simulations by injecting minimal baryons
    for correct transfer function shape.
    """
    h = gs_cosmo['h']
    omega_b = gs_cosmo['omega_b']
    omega_cdm = gs_cosmo['omega_cdm']
    
    # Handle DM-only simulations (Omega_b = 0)
    # CAMB needs distinct baryons for BAO in transfer function
    if omega_b is None or omega_b < 1e-5:
        omega_b_use = 0.05
        omega_cdm_use = (omega_cdm + (gs_cosmo.get('omega_b') or 0)) - omega_b_use
        if omega_cdm_use < 0:
            omega_cdm_use = omega_cdm * 0.95
            omega_b_use = omega_cdm * 0.05
        logger.info(f"  DM-only sim: injecting Omega_b={omega_b_use:.4f} for transfer function")
    else:
        omega_b_use = omega_b
        omega_cdm_use = omega_cdm
    
    # Build CAMB params. The neutrino setup comes from the loader: mnu (total, split
    # equally over num_massive_nu species), N_eff (total) and N_ur (massless). CAMB's
    # degenerate hierarchy gives the massive species num_massive_nu * 3.044/3 of N_eff
    # and the rest to the massless ones, so its split can differ slightly from the
    # seed's N_ur (logged below; Gower Street 2: 2.0313 massless vs N_ur = 2.0328,
    # a 0.002% change in sigma8).
    pars = camb.CAMBparams()
    pars.set_cosmology(
        H0=h * 100,
        ombh2=omega_b_use * h**2,
        omch2=omega_cdm_use * h**2,
        omk=0.0,
        tau=gs_cosmo['tau'],
        nnu=gs_cosmo['N_eff'],
        mnu=gs_cosmo['mnu'],
        num_massive_neutrinos=gs_cosmo['num_massive_nu'],
    )
    logger.info(f"  neutrinos: {gs_cosmo['num_massive_nu']} massive species, "
                f"sum m = {gs_cosmo['mnu']:.6f} eV, N_eff = {gs_cosmo['N_eff']:.4f}; "
                f"CAMB massless {pars.num_nu_massless:.4f} vs seed N_ur {gs_cosmo['N_ur']:.4f}")

    # w0wa runs are not supported here: a nonzero wa must never be dropped silently
    if gs_cosmo.get('wa', 0.0) != 0.0:
        raise RuntimeError(f"wa = {gs_cosmo['wa']} but the CAMB setup only handles w0; "
                           "refusing to run with the wrong dark-energy model")

    # Set dark energy if w != -1
    if gs_cosmo['w0'] != -1.0:
        pars.set_dark_energy(w=gs_cosmo['w0'])
    
    # Set primordial power spectrum from simulation
    pars.InitPower.set_params(
        As=gs_cosmo['A_s'],
        ns=gs_cosmo['n_s'],
    )
    
    pars.set_for_lmax(lmax, lens_potential_accuracy=0)
    pars.set_matter_power(redshifts=[0.], kmax=2.0)
    
    return pars
