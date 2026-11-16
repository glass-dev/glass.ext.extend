"""Tests for the Agora loader.

The tests need no real Agora data (and fetch none). Every test runs against the
hardcoded MDPL2/Agora cosmology and, for load_shells, synthetic RING-ordered
particle-count FITS fixtures at a tiny Nside built with healpy. As in
test_loaders_cosmogrid.py, every unknown or unsupported input must raise
(NotImplementedError / FileNotFoundError / ValueError), never silently return a
guess.
"""

import os
import sys

import healpy as hp
import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from glass.ext.extend.loaders import agora

NSIDE_TINY = 4
NPIX_TINY = 12 * NSIDE_TINY ** 2


# ---------------------------------------------------------------- shells fixture

def make_agora_dir(tmp_path, indices, nside=NSIDE_TINY, counts=None, name="agora_data"):
    """Build a synthetic Agora-like data dir: a redshift table (only the rows
    needed; the full 253-row table is not required, since
    load_shell_redshift_table accepts partial tables) plus canonical density
    FITS files for `indices`, at `nside`, as RING-ordered float32 particle
    counts. This matches the real format (BinTableHDU, RING, float32).

    counts: optional {index: array} to control per-shell pixel values; defaults to
    np.linspace(1.0, 5.0, npix) per shell. This is a fixed, non-constant
    distribution whose mean is exactly 3.0 for any npix (linspace endpoints are
    symmetric), so the empirical-nbar conversion is easy to check by hand
    (see expected_delta / DEFAULT_COUNTS_MEAN below) while still exercising
    per-pixel variation rather than a degenerate all-pixels-equal case.
    """
    d = tmp_path / name
    (d / "misc" / "redshifts").mkdir(parents=True)
    lines = []
    for idx in indices:
        chi_low_mpch = idx * agora.AGORA_SHELL_THICKNESS_MPC_H
        chi_up_mpch = (idx + 1) * agora.AGORA_SHELL_THICKNESS_MPC_H
        chi_mid_mpch = (chi_low_mpch + chi_up_mpch) / 2
        # redshifts.txt is in Mpc (no h), unlike the Mpc/h shell grid; convert for the fixture
        chi_low_mpc = chi_low_mpch / agora.AGORA_H
        chi_mid_mpc = chi_mid_mpch / agora.AGORA_H
        chi_up_mpc = chi_up_mpch / agora.AGORA_H
        z_low, z_up = idx * 0.01, (idx + 1) * 0.01
        z_mid = (z_low + z_up) / 2
        lines.append(f"{idx} {chi_low_mpc:.6f} {chi_mid_mpc:.6f} {chi_up_mpc:.6f} "
                     f"{z_low:.6f} {z_mid:.6f} {z_up:.6f}")
    (d / agora.AGORA_REDSHIFTS_FILE).write_text("\n".join(lines) + "\n")

    density_dir = d / os.path.dirname(agora.AGORA_DENSITY_TAR_PATH)
    density_dir.mkdir(parents=True)
    npix = 12 * nside ** 2
    for idx in indices:
        chi_low_mpch = idx * agora.AGORA_SHELL_THICKNESS_MPC_H
        chi_up_mpch = (idx + 1) * agora.AGORA_SHELL_THICKNESS_MPC_H
        filename = agora.AGORA_DENSITY_FILENAME_TEMPLATE.format(
            index=idx, chi_low_mpch=round(chi_low_mpch), chi_up_mpch=round(chi_up_mpch))
        vals = (counts[idx] if counts and idx in counts
               else np.linspace(1.0, 5.0, npix, dtype=np.float32))
        hp.write_map(str(density_dir / filename), vals, nest=False,
                    dtype=np.float32, overwrite=True)
    return d


DEFAULT_COUNTS_MEAN = 3.0   # mean of np.linspace(1.0, 5.0, npix) for any npix


def expected_delta(counts_array, nbar=DEFAULT_COUNTS_MEAN):
    """Independent computation of load_shells' empirical nbar conversion
    (nbar = counts.mean(), delta = counts/nbar - 1). It is written separately
    from the implementation and uses the known fixture mean directly, so the
    tests check the conversion arithmetic rather than repeating the same
    counts.mean() call."""
    return counts_array.astype(np.float64) / nbar - 1.0


# ---------------------------------------------------------------- cosmology

def test_cosmology_happy_path():
    c = agora.load_agora_cosmology()
    assert c["h"] == pytest.approx(0.6777)
    # Omega_b/Omega_cdm are derived from ombh2/omch2 in the Agora release's
    # mdpl2_params.ini. Check against the module's own derivation so this test
    # tracks the module constants rather than duplicating the arithmetic.
    assert c["omega_b"] == pytest.approx(agora.AGORA_OMEGA_B)
    assert c["omega_cdm"] == pytest.approx(agora.AGORA_OMEGA_CDM)
    assert c["omega_b"] == pytest.approx(0.048206, abs=1e-6)
    assert c["omega_b"] + c["omega_cdm"] == pytest.approx(0.307115, abs=1e-5)
    assert c["n_s"] == pytest.approx(0.96)
    assert c["A_s"] == pytest.approx(2.0983651e-9)
    assert c["sigma8"] == pytest.approx(0.818)
    assert c["w0"] == pytest.approx(-1.0)
    assert c["wa"] == pytest.approx(0.0)
    assert c["mnu"] == pytest.approx(0.0)
    assert c["N_eff"] == pytest.approx(3.046)
    assert c["box_size"] == pytest.approx(1000.0)
    assert c["z_initial"] == pytest.approx(120.0)
    assert c["n_grid"] is None


def test_omega_m_matches_confirmed_raytrace_log_value():
    """omegam=0.307115 is printed directly by the Agora release's
    raytrace/fullcmbkappa/raytrace16384_ip20_cmbkappa.log and independently by
    Klypin et al. 2016. The derived Omega_b + Omega_cdm must reproduce it
    exactly, not approximately from rounded Table 1 values."""
    c = agora.load_agora_cosmology()
    assert c["omega_b"] + c["omega_cdm"] == pytest.approx(0.307115, abs=1e-6)


def test_a_s_is_confirmed_not_a_fallback_guess():
    """A_s is taken from the release's misc/camb/mdpl2_params.ini:
    scalar_amp = 2.0983651e-9 at pivot_scalar = 0.05 Mpc^-1 (the same as CAMB's
    default pivot, so no correction is needed). The loader must return this
    sourced value, not a placeholder."""
    c = agora.load_agora_cosmology()
    assert c["A_s"] == pytest.approx(2.0983651e-9)
    assert agora.AGORA_PIVOT_SCALAR == pytest.approx(0.05)


def test_n_s_a_s_pivot_sourced_from_confirmed_ini():
    """Both scalar_amp and scalar_spectral_index came from the same
    mdpl2_params.ini. Pin the exact values so a later edit to the module
    constants cannot silently drift from the release file."""
    assert agora.AGORA_N_S == pytest.approx(0.96)
    assert agora.AGORA_A_S == pytest.approx(2.0983651e-9)


def test_all_contract_keys_present():
    """Same dict contract as load_gowerstreet_cosmology / load_cosmogrid_cosmology.
    Downstream code (produce.py step 1) indexes these keys unconditionally."""
    c = agora.load_agora_cosmology()
    expected_keys = {
        "h", "omega_b", "omega_cdm", "A_s", "n_s", "sigma8", "N_eff", "mnu",
        "tau", "w0", "box_size", "n_grid", "z_initial",
    }
    assert expected_keys.issubset(c.keys())


def test_get_target_sigma8_matches_cosmology_dict():
    """Mirrors cosmogrid.get_target_sigma8's contract: the calibration target must
    equal the sigma8 already carried in the cosmology dict, not drift from it."""
    c = agora.load_agora_cosmology()
    assert agora.get_target_sigma8() == pytest.approx(c["sigma8"])
    assert agora.get_target_sigma8() == pytest.approx(0.818)


# ---------------------------------------------------------------- metadata hook

def test_metadata_path_missing_halts(tmp_path):
    missing = str(tmp_path / "does_not_exist.yml")
    with pytest.raises(FileNotFoundError, match="not found"):
        agora.load_agora_cosmology(metadata_path=missing)


def test_metadata_path_present_raises_not_implemented(tmp_path):
    """No metadata file format is supported yet, so the cross-check hook must
    raise NotImplementedError rather than silently skip the verification."""
    present = tmp_path / "some_metadata_file"
    present.write_text("placeholder")
    with pytest.raises(NotImplementedError, match="cross-check not implemented"):
        agora.load_agora_cosmology(metadata_path=str(present))


# ---------------------------------------------------------------- redshift table

def test_redshift_table_parses_partial_range(tmp_path):
    """A local bundle need not carry the full 253-row table; only the requested
    shells' rows need to exist."""
    d = make_agora_dir(tmp_path, indices=[3, 4, 5])
    table = agora.load_shell_redshift_table(str(d))
    assert set(table.keys()) == {3, 4, 5}
    assert table[3]["chi_low_mpc"] == pytest.approx(3 * 25.0 / agora.AGORA_H)


def test_redshift_table_missing_file_halts(tmp_path):
    with pytest.raises(FileNotFoundError, match="not found"):
        agora.load_shell_redshift_table(str(tmp_path))


def test_redshift_table_malformed_row_halts(tmp_path):
    d = tmp_path / "agora_data"
    (d / "misc" / "redshifts").mkdir(parents=True)
    (d / agora.AGORA_REDSHIFTS_FILE).write_text("0 1.0 2.0 3.0 0.1 0.2\n")  # 6 cols, not 7
    with pytest.raises(ValueError, match="expected 7 columns"):
        agora.load_shell_redshift_table(str(d))


# ---------------------------------------------------------------- shells (real)

def test_load_shells_happy_path_partial_range(tmp_path):
    """A mid-lightcone shell range that does not start at shell 0, with 3 shells
    for speed."""
    d = make_agora_dir(tmp_path, indices=[10, 11, 12])
    sim, cosmo, windows, shells, actual_indices = agora.load_shells(
        str(d), z_max=10.0, nside=NSIDE_TINY, shell_range=(10, 12))
    assert sim is None and cosmo is None
    assert len(windows) == 3
    assert len(shells) == 3
    assert actual_indices == [0, 1, 2]     # positions into `windows`, not shell 10/11/12
    npix = 12 * NSIDE_TINY ** 2
    counts_used = np.linspace(1.0, 5.0, npix, dtype=np.float32)   # fixture default
    want = expected_delta(counts_used)
    for i, delta in enumerate(shells):
        assert delta.dtype == np.float32
        assert np.allclose(delta, want, rtol=1e-5)


def test_load_shells_works_on_smoke_test_shaped_range(tmp_path):
    """Exercises the shape of a 21-shell local bundle (shells 135-155, used at
    Nside=512): same index count and non-zero start, at a tiny Nside here for
    test speed."""
    indices = list(range(135, 156))     # 21 shells, as in the local bundle
    assert len(indices) == 21
    d = make_agora_dir(tmp_path, indices=indices)
    sim, cosmo, windows, shells, actual_indices = agora.load_shells(
        str(d), z_max=1e6, nside=NSIDE_TINY, shell_range=(135, 155))
    assert len(shells) == 21
    assert actual_indices == list(range(21))
    assert all(s.dtype == np.float32 for s in shells)


def test_load_shells_z_max_filters(tmp_path):
    """z_max still filters within the requested shell_range, same role as
    cosmogrid.load_simulation's z_max cutoff."""
    d = make_agora_dir(tmp_path, indices=[0, 1, 2, 3])
    # shell z_up values here are idx*0.01 + 0.01 (fixture convention); cut after
    # shell 1 (z_up=0.02) by choosing a z_max between shell 1 and shell 2's zeff
    sim, cosmo, windows, shells, actual_indices = agora.load_shells(
        str(d), z_max=0.02, nside=NSIDE_TINY, shell_range=(0, 3))
    assert len(shells) < 4
    assert all(windows[i].zeff <= 0.02 for i in actual_indices)


def test_load_shells_z_max_5_selects_expected_index_boundary_sweep(tmp_path):
    """Boundary sweep at z=3/4/5 (Agora's N-body extends to z~8.6, unlike Gower
    Street's z=2.0 limit set by shot noise and box repetition). With a full
    253-shell fixture built from the real Agora cosmology's z(chi) relation
    (not the arbitrary idx*0.01 convention of the other tests in this file,
    which would not exercise a realistic boundary), z_max=5.0 must select
    shells up to roughly index 213, as used by produce.py's --z-max-base 5."""
    import camb
    from glass.ext.extend.theory import setup_camb_from_cosmology

    cosmo = agora.load_agora_cosmology()
    pars = setup_camb_from_cosmology(cosmo, 100)
    results = camb.get_results(pars)
    h = cosmo["h"]

    n_shells = agora.AGORA_N_SHELLS
    d = tmp_path / "agora_realistic_253"
    (d / "misc" / "redshifts").mkdir(parents=True)
    lines = []
    for idx in range(n_shells):
        chi_low_mpch = idx * agora.AGORA_SHELL_THICKNESS_MPC_H
        chi_up_mpch = (idx + 1) * agora.AGORA_SHELL_THICKNESS_MPC_H
        chi_mid_mpch = (chi_low_mpch + chi_up_mpch) / 2
        z_low = float(results.redshift_at_comoving_radial_distance(chi_low_mpch / h))
        z_mid = float(results.redshift_at_comoving_radial_distance(chi_mid_mpch / h))
        z_up = float(results.redshift_at_comoving_radial_distance(chi_up_mpch / h))
        lines.append(f"{idx} {chi_low_mpch / h:.6f} {chi_mid_mpch / h:.6f} "
                     f"{chi_up_mpch / h:.6f} {z_low:.6f} {z_mid:.6f} {z_up:.6f}")
    (d / agora.AGORA_REDSHIFTS_FILE).write_text("\n".join(lines) + "\n")

    density_dir = d / os.path.dirname(agora.AGORA_DENSITY_TAR_PATH)
    density_dir.mkdir(parents=True)
    npix = NPIX_TINY
    for idx in range(n_shells):
        chi_low_mpch = idx * agora.AGORA_SHELL_THICKNESS_MPC_H
        chi_up_mpch = (idx + 1) * agora.AGORA_SHELL_THICKNESS_MPC_H
        filename = agora.AGORA_DENSITY_FILENAME_TEMPLATE.format(
            index=idx, chi_low_mpch=round(chi_low_mpch), chi_up_mpch=round(chi_up_mpch))
        hp.write_map(str(density_dir / filename),
                    np.linspace(1.0, 5.0, npix, dtype=np.float32),
                    nest=False, dtype=np.float32, overwrite=True)

    sim, cosmo_ret, windows, shells, actual_indices = agora.load_shells(
        str(d), z_max=5.0, nside=NSIDE_TINY)   # default shell_range: full (0, 252)

    last_selected = max(actual_indices)
    assert 208 <= last_selected <= 218, (
        f"z_max=5.0 selected up to index {last_selected}, expected ~213 "
        "(Agora's real cosmology puts z=5.0 near shell index 214-215)")
    assert all(windows[i].zeff <= 5.0 for i in actual_indices)


def test_load_shells_missing_shell_file_halts(tmp_path):
    """Shell 2's redshift row exists (so the range validates) but its FITS file
    was never written. This must fail on the missing file, not the missing row."""
    d = make_agora_dir(tmp_path, indices=[0, 1, 2])
    os.remove(d / os.path.dirname(agora.AGORA_DENSITY_TAR_PATH) /
              agora.AGORA_DENSITY_FILENAME_TEMPLATE.format(
                  index=2, chi_low_mpch=50, chi_up_mpch=75))
    with pytest.raises(FileNotFoundError, match="No Agora shell file found"):
        agora.load_shells(str(d), z_max=10.0, nside=NSIDE_TINY, shell_range=(0, 2))


def test_load_shells_off_grid_chi_halts(tmp_path):
    """A row whose chi boundaries do not land on the 25 Mpc/h grid (like the real
    anomalous shell 1, 10-20 instead of 25-50) must raise, not silently load."""
    d = make_agora_dir(tmp_path, indices=[0])
    # corrupt the redshift table's chi_up for shell 0 so it no longer matches the
    # canonical grid (expected chi_up=25 Mpc/h -> 10 Mpc/h in Mpc/h terms)
    bad_chi_up_mpc = 10.0 / agora.AGORA_H
    (d / agora.AGORA_REDSHIFTS_FILE).write_text(
        f"0 0.0 {bad_chi_up_mpc / 2:.6f} {bad_chi_up_mpc:.6f} 0.0 0.005 0.01\n")
    with pytest.raises(ValueError, match="do not match the canonical"):
        agora.load_shells(str(d), z_max=10.0, nside=NSIDE_TINY, shell_range=(0, 0))


def test_load_shells_shell_range_out_of_bounds_halts(tmp_path):
    d = make_agora_dir(tmp_path, indices=[0])
    with pytest.raises(ValueError, match="out of bounds"):
        agora.load_shells(str(d), z_max=10.0, nside=NSIDE_TINY, shell_range=(-1, 0))
    with pytest.raises(ValueError, match="out of bounds"):
        agora.load_shells(str(d), z_max=10.0, nside=NSIDE_TINY,
                          shell_range=(0, agora.AGORA_N_SHELLS))


def test_load_shells_prefers_pregraded_file_over_runtime_degrade(tmp_path, monkeypatch):
    """A local bundle may ship a pre-degraded "_ns{nside}.fits" copy (e.g. at
    Nside=512) instead of the native-resolution canonical file. load_shells
    must use it directly and must not call hp.ud_grade at all in that case,
    since no runtime degrade is needed."""
    d = make_agora_dir(tmp_path, indices=[0], nside=8)   # writes the "native" file
    density_dir = d / os.path.dirname(agora.AGORA_DENSITY_TAR_PATH)
    native_name = agora.AGORA_DENSITY_FILENAME_TEMPLATE.format(
        index=0, chi_low_mpch=0, chi_up_mpch=25)
    pregraded_vals = np.linspace(10.0, 20.0, 12 * 4 ** 2, dtype=np.float32)
    hp.write_map(str(density_dir / native_name.replace(".fits", "_ns4.fits")),
                pregraded_vals, nest=False, dtype=np.float32, overwrite=True)

    called = []
    monkeypatch.setattr(hp, "ud_grade", lambda *a, **k: called.append(1) or None)

    sim, cosmo, windows, shells, actual_indices = agora.load_shells(
        str(d), z_max=10.0, nside=4, shell_range=(0, 0))
    assert called == [], "hp.ud_grade must not be called when a pre-degraded file exists"
    want = expected_delta(pregraded_vals, nbar=float(pregraded_vals.mean()))
    assert np.allclose(shells[0], want, rtol=1e-5)


def test_load_shells_upgrade_nside_refused(tmp_path):
    d = make_agora_dir(tmp_path, indices=[0], nside=NSIDE_TINY)
    with pytest.raises(ValueError, match="Cannot upgrade"):
        agora.load_shells(str(d), z_max=10.0, nside=NSIDE_TINY * 4, shell_range=(0, 0))


def test_load_shells_downgrade_uses_count_conserving_power(tmp_path, monkeypatch):
    """ud_grade must be called with the count-conserving convention (power=-2),
    as in glass.ext.pkdgrav.read_gowerst and cosmogrid.build_shells_file, not
    the density-preserving default (power=None).

    Why this is a spy test rather than a reconstruct-and-compare test: under
    the empirical nbar convention (nbar = counts.mean(), see load_shells'
    docstring), the returned delta is invariant to any uniform rescaling of
    the degraded counts (delta = counts/mean(counts) - 1 is scale-free). A
    wrong `power` choice that only rescales every output pixel by the same
    constant would give an identical delta, so the output alone cannot reveal
    it. Spying on the `power=` kwarg passed to hp.ud_grade is the reliable
    way to test this under the current conversion convention. The separate
    in-loader RuntimeError guard (comparing raw total_before vs total_after,
    before normalisation) protects production runs against a real
    count-conservation error; see the next test.
    """
    calls = []
    real_ud_grade = hp.ud_grade

    def spy_ud_grade(*args, **kwargs):
        calls.append(kwargs.get("power"))
        return real_ud_grade(*args, **kwargs)

    monkeypatch.setattr(hp, "ud_grade", spy_ud_grade)

    d = make_agora_dir(tmp_path, indices=[0], nside=8)
    agora.load_shells(str(d), z_max=10.0, nside=4, shell_range=(0, 0))
    assert calls == [-2], f"hp.ud_grade called with power={calls}, expected [-2]"


def test_load_shells_downgrade_raises_on_conservation_violation(tmp_path, monkeypatch):
    """If ud_grade (for whatever reason) returns a degraded map whose total
    differs from the pre-degrade total, load_shells must raise rather than
    silently accept a lossy resample. This guard is needed because delta
    itself cannot reveal the problem (see the test above)."""
    def broken_ud_grade(m, nside_out, **kwargs):
        return np.asarray(m)[: 12 * nside_out ** 2] * 0.5   # deliberately lossy

    monkeypatch.setattr(hp, "ud_grade", broken_ud_grade)

    d = make_agora_dir(tmp_path, indices=[0], nside=8)
    with pytest.raises(RuntimeError, match="particle count changed on ud_grade"):
        agora.load_shells(str(d), z_max=10.0, nside=4, shell_range=(0, 0))


def test_load_shells_rejects_native_nside_above_release_resolution(tmp_path):
    """A shell file whose native Nside exceeds the known release resolution
    (AGORA_SHELL_NSIDE=8192) cannot be a real Agora product (it is corrupt or
    mislabelled), so loading must raise rather than proceed. Simulated by
    monkeypatching AGORA_SHELL_NSIDE below the fixture's native Nside (the
    reverse of a real corrupt file, but the same code path)."""
    d = make_agora_dir(tmp_path, indices=[0], nside=8)
    orig = agora.AGORA_SHELL_NSIDE
    try:
        agora.AGORA_SHELL_NSIDE = 4   # fixture's native Nside=8 now "exceeds" this
        with pytest.raises(ValueError, match="exceeds the known release resolution"):
            agora.load_shells(str(d), z_max=10.0, nside=4, shell_range=(0, 0))
    finally:
        agora.AGORA_SHELL_NSIDE = orig


def test_density_filename_template_matches_confirmed_convention():
    """Naming convention taken from the release density tar's file listing:
    mdpl2_density_{index}_{chi_low}_{chi_up}.fits with chi in Mpc/h, e.g.
    mdpl2_density_100_2500_2525.fits."""
    name = agora.AGORA_DENSITY_FILENAME_TEMPLATE.format(
        index=100, chi_low_mpch=2500, chi_up_mpch=2525)
    assert name == "mdpl2_density_100_2500_2525.fits"


def test_get_shell_zgrid_returns_boundary_edges(tmp_path):
    """Mirrors cosmogrid.get_shell_zgrid's contract: N shells -> N+1 boundary
    edges, geometry-only (no FITS files needed)."""
    d = make_agora_dir(tmp_path, indices=[5, 6, 7])
    zgrid = agora.get_shell_zgrid(str(d), shell_range=(5, 7))
    assert zgrid.shape == (4,)
    assert zgrid[0] == pytest.approx(5 * 0.01)      # fixture's z_low convention
    assert zgrid[-1] == pytest.approx(8 * 0.01)      # fixture's z_up convention


def test_get_shell_totals_matches_raw_counts_sum(tmp_path):
    """Mirrors cosmogrid.get_shell_totals's contract: exact per-shell totals for
    validate.py's suite-aware shot-noise branch. Must equal the raw counts sum,
    independent of the empirical-nbar overdensity conversion load_shells does."""
    counts_0 = np.linspace(1.0, 5.0, NPIX_TINY, dtype=np.float32)
    counts_1 = np.full(NPIX_TINY, 7.0, dtype=np.float32)
    d = make_agora_dir(tmp_path, indices=[0, 1],
                       counts={0: counts_0, 1: counts_1})
    totals = agora.get_shell_totals(str(d), NSIDE_TINY, shell_range=(0, 1))
    assert totals.shape == (2,)
    assert totals[0] == pytest.approx(float(counts_0.sum()))
    assert totals[1] == pytest.approx(float(counts_1.sum()))


def test_get_shell_totals_missing_file_halts(tmp_path):
    """Shell 1's row exists (fixture built for indices 0-1) but its FITS file is
    removed. This must fail on the missing file, not the missing row."""
    d = make_agora_dir(tmp_path, indices=[0, 1])
    os.remove(d / os.path.dirname(agora.AGORA_DENSITY_TAR_PATH) /
              agora.AGORA_DENSITY_FILENAME_TEMPLATE.format(
                  index=1, chi_low_mpch=25, chi_up_mpch=50))
    with pytest.raises(FileNotFoundError, match="No Agora shell file found"):
        agora.get_shell_totals(str(d), NSIDE_TINY, shell_range=(0, 1))


def test_known_anomalous_filenames_flagged():
    """The duplicated shell 0 and the stray no-index file must be listed as
    known anomalies so load_shells() can filter them out."""
    assert "mdpl2_density_0_0_10.fits" in agora.AGORA_KNOWN_ANOMALOUS_FILENAMES
    assert "mdpl2_density_100Mpch.fits" in agora.AGORA_KNOWN_ANOMALOUS_FILENAMES


def test_shell_count_and_max_z_confirmed():
    """From the tail of the release's misc/redshifts/agora_shell_redshifts.txt:
    253 shells total (index 0..252), last shell's z_up=8.6251,
    chi_up=9333.0382 Mpc = 6325 Mpc/h = 253 x 25 Mpc/h exactly. The grid is
    regular end to end, with no partial final shell."""
    assert agora.AGORA_N_SHELLS == 253
    assert agora.AGORA_Z_MAX_SHELLS == pytest.approx(8.6251)
    assert agora.AGORA_CHI_MAX_MPC_H == pytest.approx(6325.0)
    assert agora.AGORA_CHI_MAX_MPC_H == pytest.approx(
        agora.AGORA_N_SHELLS * agora.AGORA_SHELL_THICKNESS_MPC_H)


def test_kappa_source_is_true_cmb_not_z8p6():
    """From the release's raytrace16384_ip20_cmbkappa.log: the released kappa's
    source is zs=1089 (true CMB last scattering), reached via ray-tracing plus
    an analytic k_highzadded correction. It is not truncated at the z=8.6
    limit of the box ray-tracing quoted in the Agora paper."""
    assert agora.AGORA_ZS_SOURCE == pytest.approx(1089.0)
    assert agora.AGORA_DS_SOURCE_MPC_H == pytest.approx(9486.71)
    assert "k_highzadded" in agora.AGORA_KAPPA_RELEASE_PATH


# ---------------------------------------------------------------- resolve

def test_resolve_happy_path(tmp_path):
    d = tmp_path / "agora_data"
    d.mkdir()
    base, name = agora.resolve(str(d))
    assert base == str(d)
    assert name == "agora"


def test_resolve_missing_dir_halts(tmp_path):
    with pytest.raises(FileNotFoundError, match="not found"):
        agora.resolve(str(tmp_path / "not_there"))


def test_resolve_requires_sim_dir_or_local_data_agora(tmp_path, monkeypatch):
    """Chdir into an empty tmp_path first, so the test cannot pass only because
    the repo happens to contain a data_agora/ directory (the result must not
    depend on the environment)."""
    monkeypatch.chdir(tmp_path)
    with pytest.raises(ValueError, match="needs sim_dir"):
        agora.resolve()


def test_resolve_finds_local_data_agora(tmp_path, monkeypatch):
    """Mirrors gowerstreet.resolve's local-directory convention: no sim_dir
    given, but a data_agora/ directory exists in the cwd, so use it."""
    monkeypatch.chdir(tmp_path)
    (tmp_path / agora.AGORA_LOCAL_DIR).mkdir()
    base, name = agora.resolve()
    assert name == "agora"
    assert os.path.basename(os.path.normpath(base)) == agora.AGORA_LOCAL_DIR


def test_resolve_rejects_serial_and_sim_name():
    with pytest.raises(ValueError, match="sim_dir only"):
        agora.resolve(sim_name="agora")
    with pytest.raises(ValueError, match="sim_dir only"):
        agora.resolve(serial=1)


# ------------------------------------------------------------- runner/cli wiring

def test_plan_carries_suite_agora(tmp_path):
    """Mirrors test_loaders_cosmogrid.py's test_plan_carries_suite: agora is
    a --suite choice in the glass-extend runner (cli.py), wired the same way as
    cosmogrid."""
    from glass.ext.extend import cli
    run = tmp_path / "agora_bundle"
    run.mkdir()
    args = cli.build_parser().parse_args(
        ["--sim", str(run), "--suite", "agora", "--nside", "512",
         "--num-shells", "5", "--tag", "agorasmoke"])
    plan = cli.build_plan(args)
    stages = dict(plan)
    assert "--suite" in stages["produce"] and "agora" in stages["produce"]
    n_validate = 0
    for stage, cmd in plan:
        if stage.startswith("validate"):
            n_validate += 1
            assert "--suite" in cmd and "agora" in cmd
            in_dir = cmd[cmd.index("--input") + 1]
            # derive_output_dir must call agora.resolve() for the short name
            # (always 'agora', regardless of the bundle directory's own name)
            # so the validator is pointed at the same directory the producer
            # creates (the same failure mode cosmogrid's analogous test
            # guards against).
            assert "agora_grid_" in in_dir
            assert in_dir.endswith("_agora") or "_agora_" in in_dir
    assert n_validate == 1


def test_plan_agora_output_dir_matches_resolve(tmp_path):
    """derive_output_dir's short name for agora must come from agora.resolve(),
    not os.path.basename(args.sim). The bundle directory can be named
    anything (data_agora, agora_local_bundle, ...) but the producer always
    names its output dir using resolve()'s fixed 'agora' short name."""
    from glass.ext.extend import cli
    from glass.ext.extend.loaders import agora as agora_mod
    run = tmp_path / "some_arbitrary_bundle_name"
    run.mkdir()
    args = cli.build_parser().parse_args(
        ["--sim", str(run), "--suite", "agora", "--nside", "512"])
    out_dir = cli.derive_output_dir(args)
    _, expected_name = agora_mod.resolve(sim_dir=str(run))
    assert out_dir.endswith(expected_name)
    assert "some_arbitrary_bundle_name" not in out_dir


# ---------------------------------------------------------------- documentation guard

def test_module_docstring_states_raytracing_verdict():
    """The key fact about the Agora kappa maps (ray-traced, not Born) must be
    stated in the module docstring, where a reader opening the loader sees it
    immediately."""
    assert "GRayTrix" in agora.__doc__
    assert "not born" in agora.__doc__.lower()
