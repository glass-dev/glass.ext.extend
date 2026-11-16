"""Tests for the theory-side loader contract of the Gower Street 2 loader.

The same contract as in test_theory_inputs.py: the neutrino setup in the cosmology dict and
theory_inputs(base_dir). Synthetic fixtures always run. The real-data tests need the run W/001,
set with GLASS_EXTEND_GS2_DIR (see data_paths.py), and skip when it is absent.
"""

import os
import sys

import camb
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))

from glass.ext.extend import cli
from glass.ext.extend.loaders import gowerstreet2 as gs2
from glass.ext.extend.theory import setup_camb_from_cosmology
from test_loaders_gowerstreet2 import make_run as make_gs2_run

from data_paths import GS2_DIR as GS2_FULL
SRC = os.path.join(os.path.dirname(__file__), "..", "glass", "ext", "extend")

NU_KEYS = ("mnu", "num_massive_nu", "N_eff", "N_ur")
CAMB_KEYS = {"h", "omega_b", "omega_cdm", "n_s", "mnu", "tau", "w0", "nnu",
             "num_massive_neutrinos"}


class TestGowerStreet2:
    def test_neutrino_setup(self, tmp_path):
        c = gs2.load_gowerstreet2_cosmology(str(make_gs2_run(tmp_path)))
        assert c["num_massive_nu"] == 1 and c["N_ur"] == 2.0328
        assert c["N_eff"] == pytest.approx(3.046, abs=1e-6)

    def test_theory_inputs(self, tmp_path):
        tin = gs2.theory_inputs(str(make_gs2_run(tmp_path)))
        cl = tin["class"]
        # seeding inputs only: no amplitude, no derived values, no output settings
        for k in ("A_s", "sigma8", "Omega0_m", "Omega_fld", "output"):
            assert k not in cl
        assert cl["h"] == 0.72 and cl["N_ur"] == 2.0328 and cl["N_ncdm"] == 1
        assert cl["m_ncdm"] == "0.09165151389911678" and cl["Omega_Lambda"] == 0.0
        assert set(tin["camb"]) == CAMB_KEYS
        assert tin["camb"]["nnu"] == pytest.approx(3.046, abs=1e-6)
        assert tin["camb"]["num_massive_neutrinos"] == 1

    def test_non_default_T_ncdm_hard_stop(self, tmp_path):
        run = make_gs2_run(tmp_path, nb_overrides={"T_ncdm": "0.716486"})
        with pytest.raises(RuntimeError, match="T_ncdm"):
            gs2.load_gowerstreet2_cosmology(str(run))

    @pytest.mark.parametrize("key", ["N_ncdm", "Omega_Lambda"])
    def test_class_input_missing_hard_stop(self, tmp_path, key):
        run = make_gs2_run(tmp_path, drop_nb=(key,))
        with pytest.raises(RuntimeError, match=key):
            gs2.theory_inputs(str(run))


W001 = dict(h=0.72, omega_b=0.04263117283950618, omega_cdm=0.2455111264195963,
            A_s=1.868934128615222e-09, n_s=0.97, tau=0.066, w0=-1.0,
            mnu=0.09165151389911678, num_massive_nu=1, N_eff=3.046, N_ur=2.0328)
W001_SIGMA8 = 0.8034483230193507   # nbodykit_cosmology.txt (CLASS, the seed)


def test_one_massive_species_matches_simulation_sigma8():
    # three degenerate species gave +0.28%; one species is within CAMB-CLASS
    pars = setup_camb_from_cosmology(dict(W001), 500)
    assert pars.num_nu_massive == 1
    assert pars.num_nu_massless == pytest.approx(2.0313, abs=1e-4)
    s8 = camb.get_results(pars).get_sigma8_0()
    assert abs(s8 / W001_SIGMA8 - 1) < 3e-4


def test_loader_gives_the_neutrino_setup(tmp_path):
    c = gs2.load_gowerstreet2_cosmology(str(make_gs2_run(tmp_path)))
    for k in NU_KEYS:
        assert c[k] is not None


def test_suite_choices_include_gowerstreet2():
    assert cli.build_parser().parse_args(["--sim", "x", "--suite", "gowerstreet2"]).suite \
        == "gowerstreet2"
    src = open(os.path.join(SRC, "validate.py")).read()
    idx = src.index("'--suite'")
    assert "'gowerstreet2'" in src[idx:idx + 200]
    # and the conditional benchmark reads GS2 shells with the GS2 loader
    assert "loaders.gowerstreet2 import load_simulation_robust" in src


def test_plan_passes_gowerstreet2_suite():
    args = cli.build_parser().parse_args(["--sim", "/a/runsW/run001", "--suite", "gowerstreet2",
                                          "--nside", "512", "--tag", "t"])
    plan = dict(cli.build_plan(args))
    assert plan["produce"][plan["produce"].index("--suite") + 1] == "gowerstreet2"
    v = plan["validate[corrected]"]
    assert v[v.index("--suite") + 1] == "gowerstreet2"
    assert v[v.index("--input") + 1] == \
        "production_runs/gowerstreet2_grid_512_dchi400_sh100_run001_t"


# ---------------------------------------------------------------- Gower Street 2 real run

gs2_data = pytest.mark.skipif(not os.path.isfile(os.path.join(GS2_FULL, "control.par")),
                              reason="Gower Street 2 run W/001 (full) not present")


@gs2_data
class TestGowerStreet2RealRun:
    def test_class_inputs_reproduce_the_seed(self):
        # CLASS run on the loader's inputs plus the seed A_s gives back the
        # nbodykit-recorded matter density exactly; sigma8 agrees to 0.05% (the
        # local CLASS 3.3 vs the run's CLASS, not the inputs)
        from classy import Class
        c = gs2.load_gowerstreet2_cosmology(GS2_FULL)
        k = Class()
        k.set(dict(gs2.theory_inputs(GS2_FULL)["class"], A_s=c["A_s"], output="mPk"))
        k.compute()
        assert k.Omega0_m() == pytest.approx(c["Omega_m"], rel=1e-9)
        assert k.sigma8() == pytest.approx(c["sigma8"], rel=1e-3)
        k.struct_cleanup()
        k.empty()

    def test_camb_sigma8_matches_simulation(self):
        c = gs2.load_gowerstreet2_cosmology(GS2_FULL)
        s8 = camb.get_results(setup_camb_from_cosmology(c, 500)).get_sigma8_0()
        assert abs(s8 / c["sigma8"] - 1) < 3e-4
