"""Tests for theory.setup_camb_from_cosmology (suite-agnostic CAMB setup), every branch."""

import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from glass.ext.extend.theory import setup_camb_from_cosmology

BASE = dict(h=0.6972487130333977, omega_b=0.04580404235223167,
            omega_cdm=0.17541324319451013, A_s=7.578509e-09, n_s=0.971419,
            N_eff=3.046, mnu=0.073342, tau=0.066, w0=-0.649687572234,
            num_massive_nu=3, N_ur=0.0)


class TestSetupCamb:
    def test_sim230_params_land_in_pars(self):
        pars = setup_camb_from_cosmology(dict(BASE), lmax=500)
        assert pars.InitPower.ns == pytest.approx(BASE['n_s'])
        assert pars.InitPower.As == pytest.approx(BASE['A_s'])
        assert pars.H0 == pytest.approx(100 * BASE['h'])
        assert pars.num_nu_massive == 3

    def test_w0_branch_applied(self):
        pars = setup_camb_from_cosmology(dict(BASE), lmax=500)
        assert pars.DarkEnergy.w == pytest.approx(BASE['w0'])

    def test_lcdm_skips_dark_energy_call(self):
        c = dict(BASE); c['w0'] = -1.0
        pars = setup_camb_from_cosmology(c, lmax=500)
        assert pars.DarkEnergy.w == pytest.approx(-1.0)

    def test_dm_only_baryon_injection(self):
        c = dict(BASE); c['omega_b'] = 0.0
        pars = setup_camb_from_cosmology(c, lmax=500)
        assert pars.ombh2 > 0  # injected baryons for the transfer function

    def test_dm_only_extreme_low_cdm_branch(self):
        # omega_cdm so small the default baryon injection would go negative
        c = dict(BASE); c['omega_b'] = 0.0; c['omega_cdm'] = 0.03
        pars = setup_camb_from_cosmology(c, lmax=500)
        assert pars.ombh2 > 0 and pars.omch2 > 0
