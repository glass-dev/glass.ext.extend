"""Tests for the CosmoGrid loader, using synthetic fixtures (no specimen required).

As in test_regressions.py for Gower Street, every missing seeding parameter
(mnu, w0, ns) must raise an error on CosmoGrid rather than fall back to a
silent default.
"""

import os
import sys

import h5py
import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from glass.ext.extend.loaders import cosmogrid as cg

NSIDE_TINY = 16
NPIX_TINY = 12 * NSIDE_TINY ** 2


# ---------------------------------------------------------------- fixtures

def make_run_dir(tmp_path, *, n_shells=24, drop_yml_keys=(), yml_overrides=None,
                 hdf5_drop_mncdm=False, hdf5_drop_w0=False, non_contiguous=False,
                 name="run_0009"):
    """Build a minimal synthetic CosmoGrid run dir."""
    run = tmp_path / name
    (run / "param_files").mkdir(parents=True)

    yml = {
        "As": 3.0589e-09, "H0": 67.36, "Ob": 0.0493, "O_cdm": 0.209277442262,
        "O_nu": 0.00142, "Om": 0.26, "m_nu": 0.02, "ns": 0.9649, "s8": 0.84,
        "w0": -1.0, "wa": 0.0, "pkd_seed": 21,
    }
    yml.update(yml_overrides or {})
    for k in drop_yml_keys:
        yml.pop(k, None)
    (run / "params.yml").write_text("\n".join(f"{k}: {v}" for k, v in yml.items()) + "\n")

    with h5py.File(run / "param_files" / "class_processed.hdf5", "w") as f:
        cp = f.create_group("class_params")
        if not hdf5_drop_mncdm:
            cp.attrs["m_ncdm"] = "0.02"
        cp.attrs["deg_ncdm"] = "3"
        cp.attrs["N_ncdm"] = "1"
        cp.attrs["N_ur"] = "0"
        bg = f.create_group("background")
        bg.attrs["h"] = 0.6736
        if not hdf5_drop_w0:
            bg.attrs["w_0"] = -1.0
        bg.attrs["w_a"] = 0.0

    # contiguous z-shells out to z ~ 3.5, tiny healpix particle counts
    edges = np.linspace(0.0, 3.5, n_shells + 1)
    lower, upper = edges[:-1].copy(), edges[1:].copy()
    if non_contiguous:
        lower[3] += 0.05  # break contiguity
    shell_info = np.zeros(n_shells, dtype=[
        ("shell_name", "U64"), ("shell_id", "i4"), ("lower_z", "f4"),
        ("upper_z", "f4"), ("lower_com", "f4"), ("upper_com", "f4"),
        ("shell_com", "f4")])
    shell_info["shell_id"] = np.arange(n_shells)
    shell_info["lower_z"], shell_info["upper_z"] = lower, upper
    rng = np.random.default_rng(7)
    counts = rng.poisson(40.0, size=(n_shells, NPIX_TINY)).astype(np.int32)
    np.savez(run / f"shells_nside={NSIDE_TINY}.npz",
             shell_info=shell_info, shells=counts)
    return run


# ---------------------------------------------------------------- cosmology

def test_cosmology_happy_path(tmp_path):
    run = make_run_dir(tmp_path)
    c = cg.load_cosmogrid_cosmology(str(run))
    assert c["h"] == pytest.approx(0.6736)
    assert c["omega_b"] == pytest.approx(0.0493)
    assert c["omega_cdm"] == pytest.approx(0.209277442262)
    assert c["A_s"] == pytest.approx(3.0589e-09)
    assert c["n_s"] == pytest.approx(0.9649)
    assert c["sigma8"] == pytest.approx(0.84)
    assert c["mnu"] == pytest.approx(0.06)   # 0.02 x deg_ncdm 3, from HDF5 (primary)
    assert c["w0"] == pytest.approx(-1.0)


def test_missing_mnu_in_hdf5_halts(tmp_path):
    run = make_run_dir(tmp_path, hdf5_drop_mncdm=True)
    with pytest.raises(RuntimeError, match="m_ncdm"):
        cg.load_cosmogrid_cosmology(str(run))


def test_missing_w0_everywhere_halts(tmp_path):
    run = make_run_dir(tmp_path, hdf5_drop_w0=True, drop_yml_keys=("w0",))
    with pytest.raises(RuntimeError, match="w0"):
        cg.load_cosmogrid_cosmology(str(run))


def test_missing_ns_halts(tmp_path):
    run = make_run_dir(tmp_path, drop_yml_keys=("ns",))
    with pytest.raises(RuntimeError, match="ns"):
        cg.load_cosmogrid_cosmology(str(run))


def test_mnu_mismatch_warns_and_uses_hdf5(tmp_path, caplog):
    run = make_run_dir(tmp_path, yml_overrides={"m_nu": 0.04})
    with caplog.at_level("WARNING"):
        c = cg.load_cosmogrid_cosmology(str(run))
    assert c["mnu"] == pytest.approx(0.06)   # HDF5 wins
    assert any("MISMATCH" in r.message for r in caplog.records)


def test_target_sigma8(tmp_path):
    run = make_run_dir(tmp_path)
    assert cg.get_target_sigma8(str(run)) == pytest.approx(0.84)
    run2 = make_run_dir(tmp_path, drop_yml_keys=("s8",), name="run_0010")
    with pytest.raises(RuntimeError, match="s8"):
        cg.get_target_sigma8(str(run2))


def test_params_yml_format_drift_halts(tmp_path):
    run = make_run_dir(tmp_path)
    (run / "params.yml").write_text("As: 3e-9\nnested:\n  key: 1\n")
    with pytest.raises(ValueError, match="format changed"):
        cg.parse_params_yml(str(run / "params.yml"))


# ---------------------------------------------------------------- shells

def test_load_simulation_windows_and_delta(tmp_path):
    run = make_run_dir(tmp_path)
    sim, cosmo, windows, shells, idx = cg.load_simulation(str(run), z_max=2.0,
                                                          nside=NSIDE_TINY)
    assert sim is None and cosmo is None
    assert len(windows) == 24                       # all windows built
    assert all(windows[i].zeff <= 2.0 for i in idx)  # but only z<=z_max loaded
    assert len(shells) == len(idx)
    for d in shells:
        assert d.dtype == np.float32
        assert d.mean() == pytest.approx(0.0, abs=1e-6)   # overdensity by construction
        assert d.min() >= -1.0


def test_missing_nside_file_lists_available(tmp_path):
    run = make_run_dir(tmp_path)
    with pytest.raises(FileNotFoundError, match="shells_nside=16"):
        cg.load_simulation(str(run), z_max=2.0, nside=512)


def test_non_contiguous_shells_halt(tmp_path):
    run = make_run_dir(tmp_path, non_contiguous=True)
    with pytest.raises(ValueError, match="contiguous"):
        cg.load_simulation(str(run), z_max=2.0, nside=NSIDE_TINY)


# ---------------------------------------------------------------- resolve / cli

def test_resolve_short_name(tmp_path):
    run = make_run_dir(tmp_path)
    base, name = cg.resolve(str(run))
    assert name == "cg0009"
    with pytest.raises(FileNotFoundError):
        cg.resolve(str(tmp_path / "not_there"))


def test_resolve_rejects_non_cosmogrid_dir(tmp_path):
    d = tmp_path / "run_0042"
    d.mkdir()
    with pytest.raises(FileNotFoundError, match="params.yml"):
        cg.resolve(str(d))


def test_plan_carries_suite(tmp_path):
    from glass.ext.extend import cli
    run = make_run_dir(tmp_path)
    args = cli.build_parser().parse_args(
        ["--sim", str(run), "--suite", "cosmogrid", "--nside", "16",
         "--num-shells", "5", "--tag", "cgsmoke"])
    plan = cli.build_plan(args)
    stages = dict(plan)
    assert "--suite" in stages["produce"] and "cosmogrid" in stages["produce"]
    n_validate = 0
    for stage, cmd in plan:
        if stage.startswith("validate"):
            n_validate += 1
            assert "--suite" in cmd and "cosmogrid" in cmd
            # derive_output_dir must mirror the producer's naming (suite prefix +
            # cg short name), or the validator would be pointed at a directory
            # that never gets created
            in_dir = cmd[cmd.index("--input") + 1]
            assert "cg0009" in in_dir
            assert "cosmogrid_grid_" in in_dir      # suite prefix leads the name
    assert n_validate == 1      # corrected


def test_plan_gowerstreet_unchanged():
    """Adding --suite must not change the default Gower Street command lines."""
    from glass.ext.extend import cli
    args = cli.build_parser().parse_args(
        ["--sim", "data_gower/sim00230", "--tag", "mytag"])
    plan = cli.build_plan(args)
    for stage, cmd in plan:
        assert "--suite" not in cmd, f"{stage} gained --suite on the default path"
    assert "sim00230" in " ".join(dict(plan)["produce"])


# ---------------------------------------------------------------- drift guards

def test_validator_has_no_silent_ns_default():
    """Regression test: the validator must not fall back to a default n_s
    (nb.get('n_s', 0.966)). Such a fallback would only fire for a non-Gower
    suite, which is exactly when the default is wrong. The validator's theory
    inputs now come from the loaders (theory_inputs), so all of them are checked;
    the hard stops themselves are tested in test_theory_inputs.py."""
    root = os.path.join(os.path.dirname(__file__), "..", "glass", "ext", "extend")
    for name in ("validate.py", "loaders/gowerstreet.py", "loaders/gowerstreet2.py",
                 "loaders/cosmogrid.py"):
        src = open(os.path.join(root, name)).read()
        assert "nb.get('n_s'" not in src and 'nb.get("n_s"' not in src, name
        assert "yml.get('ns'" not in src, name


# ---------------------------------------------------------------- specimen (optional)

sys.path.insert(0, os.path.dirname(__file__))
from data_paths import COSMOGRID_RUN as SPECIMEN


@pytest.mark.skipif(not os.path.isdir(SPECIMEN), reason="specimen not downloaded")
def test_specimen_cosmology_matches_published():
    c = cg.load_cosmogrid_cosmology(SPECIMEN)
    assert c["h"] == pytest.approx(0.6736)
    assert c["mnu"] == pytest.approx(0.06)
    assert c["n_s"] == pytest.approx(0.9649)
    assert c["sigma8"] == pytest.approx(0.84)
    assert c["w0"] == pytest.approx(-1.0)
    _, name = cg.resolve(SPECIMEN)
    assert name == "cg0009"


# ---------------------------------------------------------------- converter

def _add_compressed(run, n_shells=6, nside=8):
    rng = np.random.default_rng(11)
    counts = rng.poisson(25.0, size=(n_shells, 12 * nside**2)).astype(np.uint16)
    with np.load(run / f"shells_nside={NSIDE_TINY}.npz") as d:
        si = d["shell_info"][:n_shells]
    np.savez(run / "compressed_shells.npz", shell_info=si, shells=counts)
    return counts


def test_build_shells_file_conserves_counts(tmp_path):
    run = make_run_dir(tmp_path)
    counts = _add_compressed(run, nside=8)
    out = cg.build_shells_file(str(run), 4)
    with np.load(out) as d:
        built = d["shells"]
        assert built.shape == (6, 12 * 4**2)
        assert built.dtype == np.int32
        # sum-degrade must conserve every shell's total count exactly
        assert np.array_equal(built.sum(axis=1),
                              counts.astype(np.int64).sum(axis=1))


def test_build_shells_file_guards(tmp_path):
    run = make_run_dir(tmp_path)
    _add_compressed(run, nside=8)
    with pytest.raises(ValueError, match="below the native"):
        cg.build_shells_file(str(run), 8)          # not a downgrade
    with pytest.raises(FileExistsError):
        cg.build_shells_file(str(run), NSIDE_TINY)  # 16 exists from the fixture
    run2 = make_run_dir(tmp_path, name="run_0012")
    with pytest.raises(FileNotFoundError, match="compressed_shells"):
        cg.build_shells_file(str(run2), 4)          # no source file
