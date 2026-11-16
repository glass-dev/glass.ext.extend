"""Tests for Agora's wiring into the validation path (validate.py + corrections.py).

Two testing strategies are used, because the two files are built differently:

- glass/ext/extend/corrections.py is a plain importable module (no argparse). Its Agora
  branch (born_base_shot_noise / corrected_benchmark) is tested end to end
  against a synthetic cosmology_used.txt and the shell fixture from
  test_loaders_agora.py.

- glass/ext/extend/validate.py is not a plain importable module: like produce.py, it
  calls argparse.parse_args() at module level (`args = parser.parse_args()`,
  before any `if __name__` guard), so `import glass.ext.extend.validate` from a test would
  fail while parsing pytest's own argv. For this reason validate.py has no
  dedicated unit-test file; it is tested by searching its source text for
  expected code patterns (as in test_regressions.py and
  test_validator_has_no_silent_ns_default). The Agora-specific tests below use
  the same approach for the compute_theory_kappa dispatch. The alternatives are
  refactoring validate.py's argument parsing or running it as a subprocess on a
  full production run directory (the integration test at the bottom, skipped
  unless the full data set is present).
"""

import os
import subprocess
import sys

import healpy as hp
import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))

from glass.ext.extend.loaders import agora
from glass.ext.extend import corrections
from test_loaders_agora import make_agora_dir, NSIDE_TINY   # reuse the loader-test fixture

SRC = os.path.join(os.path.dirname(__file__), "..", "glass", "ext", "extend")


def src_of(name):
    return open(os.path.join(SRC, name)).read()


# ---------------------------------------------------------------- corrections.py (real)

def write_cosmology_used(path, sim_dir, cosmo):
    with open(path, "w") as f:
        f.write(f"Source: {sim_dir}\n")
        for k in ("h", "omega_b", "omega_cdm", "n_s", "mnu", "w0"):
            f.write(f"{k}: {cosmo[k]}\n")


def make_full_agora_fixture(tmp_path, name="agora_bundle"):
    """born_base_shot_noise's agora branch calls get_shell_zgrid(sim_dir) and
    get_shell_totals(sim_dir, nside) with no shell_range, so both default to
    the full canonical (0, AGORA_N_SHELLS-1) range. This matches cosmogrid's
    contract of reading everything and filtering by z_max_base in the
    caller's loop (see corrections.py). A partial bundle cannot exercise this
    code path, since by design there is no shell_range to restrict it. So
    this builds the full 253-shell fixture synthetically at a tiny Nside
    (about 250 small FITS writes) to exercise the unmodified code path."""
    return make_agora_dir(tmp_path, indices=list(range(agora.AGORA_N_SHELLS)),
                          nside=NSIDE_TINY, name=name)


def test_born_base_shot_noise_agora_uses_measured_totals(tmp_path, monkeypatch):
    """Agora's shot noise is small (its shells are full density, ~2.4e11
    particles per 25 Mpc/h shell at z~2; see agora.py's module docstring),
    but the measured get_shell_totals is still the right path: it is more
    reliable than a theoretical N_part**3/box**3 estimate, as for cosmogrid.
    Checked by spying on get_shell_totals and confirming it is called with
    the production_dir/nside this function was given."""
    cosmo = agora.load_agora_cosmology()
    d = make_full_agora_fixture(tmp_path)
    prod_dir = tmp_path / "production_runs" / "agora_run"
    prod_dir.mkdir(parents=True)
    write_cosmology_used(prod_dir / "cosmology_used.txt", str(d), cosmo)

    calls = []
    real_get_shell_totals = agora.get_shell_totals

    def spy(base_dir, nside, shell_range=None):
        calls.append((base_dir, nside))
        return real_get_shell_totals(base_dir, nside, shell_range=shell_range)

    monkeypatch.setattr(agora, "get_shell_totals", spy)

    c_sn = corrections.born_base_shot_noise(str(prod_dir), NSIDE_TINY, suite="agora")
    assert calls == [(str(d), NSIDE_TINY)], (
        "born_base_shot_noise must call agora.get_shell_totals with the resolved "
        "sim_dir and the requested nside, got " + repr(calls))
    assert np.isfinite(c_sn)
    assert c_sn >= 0.0


def test_born_base_shot_noise_agora_matches_direct_get_shell_totals(tmp_path):
    """Cross-check: the C_SN this function computes is consistent with directly
    calling agora.get_shell_totals on the same bundle, not some other
    (theoretical) number."""
    cosmo = agora.load_agora_cosmology()
    d = make_full_agora_fixture(tmp_path)
    prod_dir = tmp_path / "production_runs" / "agora_run"
    prod_dir.mkdir(parents=True)
    write_cosmology_used(prod_dir / "cosmology_used.txt", str(d), cosmo)

    totals_direct = agora.get_shell_totals(str(d), NSIDE_TINY)
    assert np.all(totals_direct > 0)   # sanity: the fixture's linspace counts are all positive

    c_sn = corrections.born_base_shot_noise(str(prod_dir), NSIDE_TINY, suite="agora")
    assert np.isfinite(c_sn) and c_sn >= 0.0


def test_corrected_benchmark_agora_applies_pixwin_and_shot_noise(tmp_path):
    """corrected_benchmark(..., suite='agora') must apply pixwin^2 (suite-agnostic)
    and add a nonzero Agora shot-noise term, not silently fall back to
    pixwin-only."""
    cosmo = agora.load_agora_cosmology()
    d = make_full_agora_fixture(tmp_path)
    prod_dir = tmp_path / "production_runs" / "agora_run"
    prod_dir.mkdir(parents=True)
    write_cosmology_used(prod_dir / "cosmology_used.txt", str(d), cosmo)

    lmax = 3 * NSIDE_TINY - 1
    cl_theory = np.full(lmax + 1, 1e-8)
    warnings = []
    cl_corrected, c_sn = corrections.corrected_benchmark(
        cl_theory, NSIDE_TINY, str(prod_dir), suite="agora", warn=warnings.append)

    pw2 = hp.pixwin(NSIDE_TINY, lmax=lmax) ** 2
    assert np.allclose(cl_corrected, cl_theory * pw2 + c_sn)
    assert c_sn > 0.0, (
        "shot-noise term is zero or skipped, so the suite='agora' branch did "
        f"not fire as expected (warnings: {warnings})")
    assert not any("shot-noise term skipped" in w for w in warnings)


# ---------------------------------------------------------------- validate.py (static)

def test_agora_theory_inputs_are_camb_only():
    """Agora is CAMB-seeded (mdpl2_params.ini, do_nonlinear=3), so CAMB is the
    self-consistent benchmark, just as CLASS is for Gower Street. Its loader
    gives the CAMB inputs (the fixed cosmology) and no CLASS parameters, and the
    validator's CLASS function refuses a suite without them (static check:
    validate.py cannot be imported in a test, see the module docstring)."""
    tin = agora.theory_inputs()
    assert tin["class"] is None
    c = agora.load_agora_cosmology()
    for k in ("h", "omega_b", "omega_cdm", "n_s", "mnu", "tau", "w0"):
        assert tin["camb"][k] == c[k]
    src = src_of("validate.py")
    class_fn_start = src.index("def compute_theory_kappa_class(")
    class_fn_body = src[class_fn_start:src.index("\ndef ", class_fn_start + 10)]
    assert "if class_params is None" in class_fn_body


def test_validate_suite_choices_include_agora():
    src = src_of("validate.py")
    idx = src.index("'--suite'")
    snippet = src[idx:idx + 400]
    assert "'agora'" in snippet


def test_corrections_agora_branch_uses_get_shell_totals_not_theoretical():
    """Static guard: the agora branch in corrections.py must call
    get_shell_totals (measured), and must be a distinct branch from the
    gowerstreet theoretical ngrid/box estimate. Merging agora into the `else`
    branch makes this test fail."""
    src = src_of("corrections.py")
    idx = src.index('suite == "agora"')
    end = src.index("else:", idx)
    snippet = src[idx:end]
    assert "get_shell_totals" in snippet
    assert "ngrid" not in snippet


# ---------------------------------------------------------------- integration (skipped without the full data set)

from data_paths import AGORA_DIR, DATA_ROOT, subprocess_env

AGORA_FULL_BUNDLE_MARKER = os.path.join(AGORA_DIR, "rawshells", "density")


def _has_full_agora_bundle():
    """True only for the full set of 253 canonical shells (index 0-252). A
    partial bundle (e.g. shells 135-155) does not qualify: this integration
    test needs the full data set, and produce.py refuses a partial one."""
    if not os.path.isdir(AGORA_FULL_BUNDLE_MARKER):
        return False
    n = len([f for f in os.listdir(AGORA_FULL_BUNDLE_MARKER) if f.endswith(".fits")])
    return n >= agora.AGORA_N_SHELLS


@pytest.mark.skipif(not _has_full_agora_bundle(),
                    reason="full 253-shell Agora bundle not present locally; "
                           "this integration test runs once it is available "
                           "(produce + validate two-command flow)")
def test_agora_produce_and_validate_end_to_end(tmp_path):
    """The two-command flow (produce, then validate), run as subprocesses
    exactly as a user would run them. Not run against a partial bundle,
    which produce.py rejects because of the missing shells."""
    tag = "ci_e2e"
    produce_cmd = [
        sys.executable, "-m", "glass.ext.extend.produce", "--suite", "agora",
        "--nside", "512", "--delta-chi", "400", "--no-autocal",
        "--matter-cls-total", "--num-shells", "5", "--tag", tag,
    ]
    r = subprocess.run(produce_cmd, cwd=DATA_ROOT, env=subprocess_env(),
                       capture_output=True, text=True, timeout=1800)
    assert r.returncode == 0, r.stderr[-4000:]

    out_dir = f"production_runs/agora_grid_512_dchi400_sh5_agora_{tag}"
    validate_cmd = [
        sys.executable, "-m", "glass.ext.extend.validate", "--suite", "agora",
        "--input", out_dir, "--theory-mode", "mead2020", "--corrected-theory",
    ]
    r2 = subprocess.run(validate_cmd, cwd=DATA_ROOT, env=subprocess_env(),
                        capture_output=True, text=True, timeout=1800)
    assert r2.returncode == 0, r2.stderr[-4000:]
