"""Tests for the Gower Street 2 loader.

Synthetic fixtures (always run): control.par expression parsing, the 12-column
z_values.txt, nbodykit_cosmology.txt, hard stops on missing seeding parameters,
and shell loading against glass.ext.pkdgrav.read_gowerst on a tiny fake run.

Real-data tests run on the batch W run 1 data (private, never copied into
the repo) and skip when it is absent. Set GLASS_EXTEND_GS2_DIR to point at it.
"""

import math
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from glass.ext.extend.loaders import gowerstreet2 as gs2
from glass.ext.extend.paths import resolve_sim

# ---------------------------------------------------------------- fixtures

N_STEPS = 20
Z_TOP = 3.0
NSIDE_NATIVE = 8

CONTROL_PAR = """import math

achOutName      = "run"
dBoxSize        = 1250       # Mpc/h
nGrid           = 8          # Simulation has nGrid^3 particles
dRedFrom        = 3          # Starting redshift
dSpectral       = 0.97
achTfFile       = "./transfer_function_W_001.txt"
dOmega0         = 0.29011018494166385    # 1-dOmegaDE
dOmegaDE        = 0.7098898150583361
dSigma8         = 0.8034483230193504
w0              = 2.0*math.cos(2.0943951023931957)  # -1.0
h               = 0.72
nSteps          = {n_steps}
nSideHealpix    = 16
dHubble0        = math.sqrt(math.pi*8/3)
dTau            = 0.2 / nGrid
{extra}
"""

NBODYKIT = {
    "output": "vTk dTk mPk", "n_s": "0.97", "N_ur": "2.0328", "tau_reio": "0.066",
    "T_cmb": "2.7255", "N_ncdm": "1", "h": "0.72", "w0_fld": "-1.0",
    "Omega_cdm": "0.2455111264195963", "Omega_b": "0.04263117283950618",
    "A_s": "1.868934128615222e-09", "m_ncdm": "[0.09165151389911678]",
    "sigma8": "0.8034483230193507", "Omega_fld": "0.7098898150583361", "Omega_Lambda": "0.0",
    "Omega0_m": "0.29004037491783163",
}


def zgrid_fixture():
    return np.linspace(0.0, Z_TOP, N_STEPS + 1)


def make_run(tmp_path, *, drop_nb=(), nb_overrides=None, par_extra="",
             shells=False, drop_steps=()):
    """Build a tiny synthetic Gower Street 2 run dir."""
    run = tmp_path / "gs2_X_run001"
    run.mkdir()
    (run / "control.par").write_text(CONTROL_PAR.format(n_steps=N_STEPS, extra=par_extra))
    nb = dict(NBODYKIT, **(nb_overrides or {}))
    for k in drop_nb:
        nb.pop(k, None)
    (run / "nbodykit_cosmology.txt").write_text(
        "".join(f"{k} = {v}\n" for k, v in nb.items()))

    # z_values.txt: 12 columns, one row per step, step 1 is the farthest shell
    z = zgrid_fixture()
    rows = ["# Step,z_far,z_near,delta_z,cmd_far(Mpc/h),cmd_near(Mpc/h),delta_cmd(Mpc/h),"
            "cmd/box_far,cmd/box_near,delta_cmd/box,cmvolume,cmvolume/boxvolume"]
    for step in range(1, N_STEPS + 1):
        z_far, z_near = z[N_STEPS - step + 1], z[N_STEPS - step]
        rows.append(f"{step},{z_far:.6f},{z_near:.6f},{z_far - z_near:.6f}"
                    + ",0.0" * 8)
    (run / "z_values.txt").write_text("\n".join(rows) + "\n")

    # run.log: column 1 is z from step 0 (z = Z_TOP) to step N_STEPS (z = 0)
    log = ["# pkdgrav3 ./control.par"]
    log += [f"{step} {float(z[N_STEPS - step])!r} 0.0" for step in range(N_STEPS + 1)]
    (run / "run.log").write_text("\n".join(log) + "\n")

    if shells:
        rng = np.random.default_rng(1)
        npix = 12 * NSIDE_NATIVE ** 2
        for step in range(1, N_STEPS + 1):
            if step in drop_steps:
                continue
            tag = "lightcone" if step > 1 else "incomplete"
            counts = rng.poisson(50, npix).astype(np.uint16)
            np.save(run / f"run.{step:05d}.{tag}.npy", counts)
    return run


# ---------------------------------------------------------------- control.par

class TestControlPar:
    def test_expressions_evaluated(self, tmp_path):
        par = gs2.parse_control_par(str(make_run(tmp_path) / "control.par"))
        assert par["w0"] == pytest.approx(-1.0, abs=1e-12)
        assert par["dHubble0"] == pytest.approx(math.sqrt(math.pi * 8 / 3), rel=1e-15)
        assert par["dTau"] == pytest.approx(0.2 / 8)   # uses an earlier parameter
        assert par["achOutName"] == "run"
        assert par["nGrid"] == 8 and par["h"] == 0.72

    def test_code_is_never_executed(self, tmp_path):
        marker = tmp_path / "pwned"
        extra = (f"a = __import__('os').system('touch {marker}')\n"
                 "b = (1).__class__\n"
                 "c = 'x' * 10\n"
                 "d = open('control.par')\n"
                 "e = math.__loader__\n"
                 "f = 2 ** 10 ** 10\n")
        par = gs2.parse_control_par(str(make_run(tmp_path, par_extra=extra) / "control.par"))
        assert not marker.exists()
        # disallowed values are kept as their source text, not evaluated
        for key in "abcdef":
            assert isinstance(par[key], str), key
        assert par["c"] == "'x' * 10"


# ---------------------------------------------------------------- z_values.txt

class TestZValues:
    def test_twelve_column_file(self, tmp_path):
        zgrid, steps = gs2.read_z_values(str(make_run(tmp_path) / "z_values.txt"))
        assert len(zgrid) == N_STEPS + 1 and len(steps) == N_STEPS
        assert zgrid[0] == 0.0 and zgrid[-1] == pytest.approx(Z_TOP)
        assert np.all(np.diff(zgrid) > 0)
        # nearest shell is the last step, farthest is step 1
        assert steps[0] == N_STEPS and steps[-1] == 1

    def test_gap_in_z_raises(self, tmp_path):
        p = make_run(tmp_path) / "z_values.txt"
        lines = p.read_text().splitlines()
        lines.pop(5)   # drop one step: shells no longer contiguous
        p.write_text("\n".join(lines) + "\n")
        with pytest.raises(ValueError, match="not contiguous"):
            gs2.read_z_values(str(p))


# ---------------------------------------------------------------- cosmology

class TestCosmology:
    def test_values_and_contract(self, tmp_path):
        c = gs2.load_gowerstreet2_cosmology(str(make_run(tmp_path)))
        # the GS1 dict contract, plus Omega_m
        for key in ("h", "omega_b", "omega_cdm", "A_s", "n_s", "sigma8", "N_eff",
                    "mnu", "tau", "w0", "box_size", "n_grid", "z_initial"):
            assert key in c
        assert c["w0"] == -1.0                 # exact, from nbodykit, not 2cos(2pi/3)
        assert c["mnu"] == pytest.approx(0.09165151389911678, rel=1e-12)
        assert c["N_eff"] == pytest.approx(3.046, abs=1e-6)
        assert c["Omega_m"] == pytest.approx(0.29004037491783163, rel=1e-12)
        assert c["n_grid"] == 8 and c["box_size"] == 1250.0
        assert "wa" not in c                   # w0 run: wa is never invented

    def test_mnu_sums_species_times_degeneracy(self, tmp_path):
        run = make_run(tmp_path, nb_overrides={"N_ncdm": "2", "m_ncdm": "[0.03, 0.03]",
                                               "deg_ncdm": "[1, 2]"})
        c = gs2.load_gowerstreet2_cosmology(str(run))
        assert c["mnu"] == pytest.approx(0.09)
        assert c["num_massive_nu"] == 3

    def test_unequal_masses_hard_stop(self, tmp_path):
        # CAMB's degenerate setup cannot hold them; never averaged silently
        run = make_run(tmp_path, nb_overrides={"N_ncdm": "2", "m_ncdm": "[0.05, 0.01]",
                                               "deg_ncdm": "[1, 2]"})
        with pytest.raises(RuntimeError, match="equal masses"):
            gs2.load_gowerstreet2_cosmology(str(run))

    @pytest.mark.parametrize("key", gs2._REQUIRED_NB)
    def test_missing_seeding_parameter_hard_stop(self, tmp_path, key):
        run = make_run(tmp_path, drop_nb=(key,))
        with pytest.raises(RuntimeError, match=f"missing.*{key}"):
            gs2.load_gowerstreet2_cosmology(str(run))

    def test_missing_nbodykit_file_raises(self, tmp_path):
        run = make_run(tmp_path)
        (run / "nbodykit_cosmology.txt").unlink()
        with pytest.raises(FileNotFoundError):
            gs2.load_gowerstreet2_cosmology(str(run))

    def test_cross_check_mismatch_raises(self, tmp_path):
        run = make_run(tmp_path, nb_overrides={"n_s": "0.96"})
        with pytest.raises(RuntimeError, match="n_s mismatch"):
            gs2.load_gowerstreet2_cosmology(str(run))

    def test_wa_read_when_present(self, tmp_path):
        run = make_run(tmp_path, nb_overrides={"w0_fld": "-0.9", "wa_fld": "-0.3"},
                       par_extra="wa = -0.3")
        (run / "control.par").write_text(
            (run / "control.par").read_text().replace(
                "w0              = 2.0*math.cos(2.0943951023931957)", "w0 = -0.9"))
        c = gs2.load_gowerstreet2_cosmology(str(run))
        assert c["w0"] == -0.9 and c["wa"] == -0.3

    def test_wa_only_in_control_par_raises(self, tmp_path):
        run = make_run(tmp_path, par_extra="wa = -0.3")
        with pytest.raises(RuntimeError, match="wa"):
            gs2.load_gowerstreet2_cosmology(str(run))


# ---------------------------------------------------------------- shells

class TestShells:
    def test_matches_glass_read_gowerst(self, tmp_path):
        import glass.ext.pkdgrav
        run = make_run(tmp_path, shells=True)
        par = str(run / "control.par")
        sim, _, wins, shells, idx = gs2.load_simulation_robust(par, 2.0, 4)
        assert idx == list(range(len(idx))) and len(idx) >= 10
        assert all(w.zeff <= 2.0 for w in (wins[i] for i in idx))
        assert shells[0].dtype == np.float32 and shells[0].size == 12 * 4 ** 2
        # same overdensity maps as the glass reader used for Gower Street v1
        ref = glass.ext.pkdgrav.read_gowerst(glass.ext.pkdgrav.load(par), zmax=2.0, nside=4)
        for mine, theirs in zip(shells, ref):
            np.testing.assert_array_equal(mine, theirs.astype(np.float32))

    def test_degrade_does_not_wrap_uint16(self, tmp_path):
        # 16 native pixels of 30000 counts each sum to 480000, past uint16: the
        # degrade must conserve particles (healpy keeps the input dtype)
        import glass.ext.pkdgrav
        run = make_run(tmp_path, shells=True)
        np.save(run / f"run.{N_STEPS:05d}.lightcone.npy",
                np.full(12 * NSIDE_NATIVE ** 2, 30000, dtype=np.uint16))
        sim = glass.ext.pkdgrav.load(str(run / "control.par"))
        d = gs2.read_shell(sim, N_STEPS, sim.redshifts[0], sim.redshifts[1], 2)
        assert np.all(d == d[0])

    def test_missing_shell_raises_by_default(self, tmp_path):
        run = make_run(tmp_path, shells=True, drop_steps=(15,))
        with pytest.raises(ValueError, match=r"missing \(steps \[15\]\)"):
            gs2.load_simulation_robust(str(run / "control.par"), 2.0, 4)

    def test_allow_gaps_skips_missing(self, tmp_path):
        run = make_run(tmp_path, shells=True, drop_steps=(15,))
        _, _, wins, shells, idx = gs2.load_simulation_robust(
            str(run / "control.par"), 2.0, 4, allow_gaps=True)
        assert N_STEPS - 15 not in idx          # window of step 15 skipped
        assert len(shells) == len(idx)

    def test_z_values_must_match_run_log(self, tmp_path):
        run = make_run(tmp_path, shells=True)
        p = run / "z_values.txt"
        p.write_text(p.read_text().replace(",0.150000,", ",0.150100,"))
        with pytest.raises(ValueError):
            gs2.load_simulation_robust(str(run / "control.par"), 2.0, 4)


# ---------------------------------------------------------------- dispatch

class TestResolve:
    def test_route(self):
        d, name = resolve_sim(sim_dir="/x/gs2_W_run001", suite="gowerstreet2")
        assert (d, name) == ("/x/gs2_W_run001", "gs2_W_run001")

    def test_serial_rejected(self):
        with pytest.raises(ValueError, match="no serial mapping"):
            resolve_sim(serial=230, suite="gowerstreet2")


# ---------------------------------------------------------------- real data

def _find_gs2_dir():
    c = os.environ.get("GLASS_EXTEND_GS2_DIR", "")
    return c if c and os.path.isfile(os.path.join(c, "control.par")) else None


GS2_DIR = _find_gs2_dir()
real = pytest.mark.skipif(GS2_DIR is None, reason="Gower Street 2 run W/001 not present")


@real
class TestRealRunW001:
    def test_cosmology_matches_run_sheet(self):
        # run sheet values for batch W, run 1
        c = gs2.load_gowerstreet2_cosmology(GS2_DIR)
        # the sheet's Omega_m is Omega_cdm + Omega_b + m_nu / (93.14 h^2); CLASS's
        # Omega0_m (exact neutrino density) is 1.1e-7 lower
        sheet_om = c["omega_cdm"] + c["omega_b"] + c["mnu"] / (93.14 * c["h"] ** 2)
        assert sheet_om == pytest.approx(0.2900404837, rel=1e-9)
        assert c["Omega_m"] == pytest.approx(0.2900404837, rel=1e-6)
        assert c["sigma8"] == pytest.approx(0.803448323, rel=1e-9)
        assert c["w0"] == -1.0
        assert c.get("wa", 0.0) == 0.0
        assert c["omega_b"] == pytest.approx(0.04263117284, rel=1e-9)
        assert c["h"] == 0.72
        assert c["n_s"] == 0.97
        assert c["mnu"] == pytest.approx(0.0916515139, rel=1e-9)
        assert c["n_grid"] == 1350 and c["box_size"] == 1250.0

    def test_z_edges(self):
        import glass.ext.pkdgrav
        zgrid, steps = gs2.read_z_values(os.path.join(GS2_DIR, "z_values.txt"))
        assert len(zgrid) == 101 and zgrid[0] == 0.0 and zgrid[-1] == 49.0
        assert np.all(np.diff(zgrid) > 0)
        assert list(steps) == list(range(100, 0, -1))
        sim = glass.ext.pkdgrav.load(os.path.join(GS2_DIR, "control.par"))
        np.testing.assert_allclose(zgrid, sim.redshifts, rtol=0, atol=1e-6)

    def test_shells_load(self):
        import glass.ext.pkdgrav
        par = os.path.join(GS2_DIR, "control.par")
        sim, _, wins, shells, idx = gs2.load_simulation_robust(par, 2.0, 64)
        assert idx == list(range(76))   # steps 100 down to 25, no gaps
        for d in shells:
            assert d.dtype == np.float32 and d.size == 12 * 64 ** 2
            assert d.min() >= -1.0
        # shells near z = 0.55 hold the nGrid^3 mean density to 0.1%
        for s in (61, 60):
            assert abs(float(np.mean(shells[idx.index(100 - s)]))) < 0.01
        # nearest shell identical to the glass reader (Nside 4096 -> 64)
        ref = next(glass.ext.pkdgrav.read_gowerst(sim, zmax=0.005, nside=64))
        np.testing.assert_array_equal(shells[0], ref.astype(np.float32))
