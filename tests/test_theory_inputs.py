"""Tests for the loader contract on the theory side.

Each loader gives:
  - in its cosmology dict, the neutrino setup: mnu (total), num_massive_nu
    (equal-mass species), N_eff (total), N_ur (massless);
  - theory_inputs(base_dir) -> {'class': CLASS seeding parameters (all but A_s)
    or None, 'camb': the validator's CAMB benchmark inputs}.
theory.setup_camb_from_cosmology and validate.py consume these, so no suite
detail lives in either.

Synthetic fixtures always run. Real-data tests skip when the data is absent
(sim00230 in the test data root; see data_paths.py).
"""

import os
import shutil
import sys

import camb
import h5py
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))

from glass.ext.extend import cli, corrections
from glass.ext.extend.loaders import agora, cosmogrid as cg, gowerstreet as gs
from glass.ext.extend.theory import setup_camb_from_cosmology
from test_loaders_cosmogrid import make_run_dir as make_cg_run

from data_paths import SIM230
SRC = os.path.join(os.path.dirname(__file__), "..", "glass", "ext", "extend")

NU_KEYS = ("mnu", "num_massive_nu", "N_eff", "N_ur")
CAMB_KEYS = {"h", "omega_b", "omega_cdm", "n_s", "mnu", "tau", "w0", "nnu",
             "num_massive_neutrinos"}


# one massive neutrino species: a cosmology that is not the CAMB default split
ONE_MASSIVE = dict(h=0.7, omega_b=0.045, omega_cdm=0.25, A_s=2.0e-09, n_s=0.97, tau=0.066,
                   w0=-1.0, mnu=0.09, num_massive_nu=1, N_eff=3.046, N_ur=2.0328)


class TestTheoryNeutrinos:
    def test_missing_neutrino_setup_raises(self):
        c = dict(ONE_MASSIVE)
        del c["num_massive_nu"]
        with pytest.raises(KeyError):
            setup_camb_from_cosmology(c, 500)

    def test_nonzero_wa_refused(self):
        with pytest.raises(RuntimeError, match="wa"):
            setup_camb_from_cosmology(dict(ONE_MASSIVE, wa=-0.3), 500)

    def test_agora_massless_setup_is_unchanged(self):
        # Agora's 0 massive species with mnu = 0 gives the same CAMB parameters as
        # the 3 the producer always passed, so Agora maps stay bit-identical
        c = agora.load_agora_cosmology()
        assert c["num_massive_nu"] == 0 and c["mnu"] == 0.0 and c["N_ur"] == c["N_eff"]
        assert (str(setup_camb_from_cosmology(c, 500))
                == str(setup_camb_from_cosmology(dict(c, num_massive_nu=3), 500)))


# ---------------------------------------------------------------- CosmoGrid

class TestCosmoGrid:
    def test_neutrino_setup(self, tmp_path):
        c = cg.load_cosmogrid_cosmology(str(make_cg_run(tmp_path)))
        assert c["num_massive_nu"] == 3 and c["N_ur"] == 0.0 and c["N_eff"] == 3.046

    def test_theory_inputs(self, tmp_path):
        run = make_cg_run(tmp_path)
        with h5py.File(run / "param_files" / "class_processed.hdf5", "r+") as f:
            f["class_params"].attrs.update({
                "H0": "67.36", "Omega_b": "0.0493", "Omega_cdm": "0.209277442262",
                "T_ncdm": "0.716486364613", "w0_fld": "-1", "wa_fld": "0"})
        tin = cg.theory_inputs(str(run))
        assert tin["class"]["H0"] == 67.36 and tin["class"]["deg_ncdm"] == 3.0
        assert tin["class"]["n_s"] == 0.9649 and tin["class"]["tau_reio"] == 0.066
        assert set(tin["camb"]) == CAMB_KEYS
        assert tin["camb"]["num_massive_neutrinos"] == 3

    def test_missing_class_param_hard_stop(self, tmp_path):
        with pytest.raises(RuntimeError, match="H0"):
            cg.theory_inputs(str(make_cg_run(tmp_path)))

    def test_missing_N_ur_hard_stop(self, tmp_path):
        run = make_cg_run(tmp_path)
        with h5py.File(run / "param_files" / "class_processed.hdf5", "r+") as f:
            del f["class_params"].attrs["N_ur"]
        with pytest.raises(RuntimeError, match="N_ur"):
            cg.load_cosmogrid_cosmology(str(run))


# ---------------------------------------------------------------- Gower Street (v1)

gs1_data = pytest.mark.skipif(not os.path.isdir(SIM230), reason="sim00230 data not present")


def _gs1_copy(tmp_path, drop_attrs=(), drop_nb=()):
    for f in ("control.par", "nbodykit_cosmology.txt", "class_processed_batch3_042.hdf5"):
        shutil.copy(os.path.join(SIM230, f), tmp_path)
    with h5py.File(tmp_path / "class_processed_batch3_042.hdf5", "r+") as f:
        for a in drop_attrs:
            del f["class_params"].attrs[a]
    nb = tmp_path / "nbodykit_cosmology.txt"
    nb.write_text("".join(l for l in nb.read_text().splitlines(True)
                          if l.split("=")[0].strip() not in drop_nb))
    return str(tmp_path)


@gs1_data
class TestGowerStreet:
    def test_neutrino_setup(self):
        c = gs.load_gowerstreet_cosmology(SIM230)
        assert c["num_massive_nu"] == 3 and c["N_ur"] == 0.0 and c["N_eff"] == 3.046

    def test_theory_inputs(self):
        tin = gs.theory_inputs(SIM230)
        assert tin["class"]["deg_ncdm"] == 3.0 and tin["class"]["N_ncdm"] == 1
        assert tin["class"]["n_s"] == pytest.approx(0.971419, abs=1e-6)
        assert "A_s" not in tin["class"]
        # the CAMB benchmark modes keep their historical (CAMB default) setup
        assert set(tin["camb"]) == CAMB_KEYS
        assert tin["camb"]["nnu"] == 3.044 and tin["camb"]["num_massive_neutrinos"] == 1
        assert tin["camb"]["mnu"] == pytest.approx(0.073342, abs=1e-5)

    @pytest.mark.parametrize("attr", ["deg_ncdm", "N_ur", "N_ncdm"])
    def test_missing_neutrino_attr_hard_stop(self, tmp_path, attr):
        with pytest.raises(RuntimeError, match=attr):
            gs.load_gowerstreet_cosmology(_gs1_copy(tmp_path, drop_attrs=(attr,)))

    def test_missing_n_s_hard_stop(self, tmp_path):
        with pytest.raises(RuntimeError, match="n_s"):
            gs.theory_inputs(_gs1_copy(tmp_path, drop_nb=("n_s",)))


# ---------------------------------------------------------------- consumers

def test_every_loader_gives_the_neutrino_setup(tmp_path):
    dicts = [cg.load_cosmogrid_cosmology(str(make_cg_run(tmp_path))),
             agora.load_agora_cosmology()]
    for c in dicts:
        for k in NU_KEYS:
            assert c[k] is not None


@pytest.mark.parametrize("line, expected", [("num_massive_nu: 1\n", 1), ("", 3)])
def test_shot_noise_background_uses_recorded_neutrinos(tmp_path, monkeypatch, line, expected):
    # runs written before num_massive_nu was recorded were all produced with 3
    (tmp_path / "cosmology_used.txt").write_text(
        "Source: /nowhere\nh: 0.72\nomega_b: 0.0426\nomega_cdm: 0.2455\nn_s: 0.97\n"
        "mnu: 0.0917\nw0: -1.0\n" + line)
    seen = {}

    def spy(**kw):
        seen.update(kw)
        raise StopIteration
    monkeypatch.setattr(camb, "set_params", spy)
    with pytest.raises(StopIteration):
        corrections.born_base_shot_noise(str(tmp_path), 16, suite="gowerstreet")
    assert seen["num_massive_neutrinos"] == expected
