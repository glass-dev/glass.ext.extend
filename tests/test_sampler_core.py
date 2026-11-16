"""The conditional generation core, tested at toy resolution (nside 32, seconds).

Statistical assertions use 4-sigma tolerances on band means so they are
deterministic-safe (fixed seed) and would only fail on a real defect.
"""

import os
import sys

import healpy as hp
import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from glass.ext.extend.sampler import gaussian_from_shell, generate_next_shell_conditional


def test_gaussian_from_shell_matches_log():
    delta = np.array([-0.5, 0.0, 3.0])
    np.testing.assert_array_equal(gaussian_from_shell(delta, 1.0), np.log(delta + 1.0))


@pytest.mark.parametrize("delta", [np.array([0.1, -0.9]), np.array([0.1, np.nan])])
def test_gaussian_from_shell_refuses_bad_pixels(delta):
    with pytest.raises(ValueError, match="delta \\+ shift <= 0"):
        gaussian_from_shell(delta, 0.8)

NSIDE, LMAX = 32, 64
AUTO, CROSS = 1e-2, 5e-3          # flat toy spectra, r = 0.5 between all pairs


def toy_gls(n):
    """GLASS-ordered triangular list of flat spectra for n shells."""
    gls = []
    for i in range(n):
        for j in range(i, -1, -1):
            gls.append(np.full(LMAX + 1, AUTO if i == j else CROSS))
    return gls


def joint_faithful_shells(n_draw, seed=7):
    """Draw n_draw shells jointly faithful to toy_gls via per-ell Cholesky."""
    rng = np.random.default_rng(seed)
    C = np.full((n_draw, n_draw), CROSS) + np.eye(n_draw) * (AUTO - CROSS)
    L = np.linalg.cholesky(C)
    nalm = hp.Alm.getsize(LMAX)
    alms = np.zeros((n_draw, nalm), dtype=np.complex128)
    for ell in range(2, LMAX + 1):
        idx0 = hp.Alm.getidx(LMAX, ell, 0)
        alms[:, idx0] = L @ rng.standard_normal(n_draw)
        ms = np.arange(1, ell + 1)
        idx = hp.Alm.getidx(LMAX, ell, ms)
        z = (rng.standard_normal((n_draw, ell)) + 1j * rng.standard_normal((n_draw, ell))) / np.sqrt(2)
        alms[:, idx] = L @ z
    return [hp.alm2map(alms[i], nside=NSIDE, lmax=LMAX) for i in range(n_draw)]


def band_mean_ratio(cl, target, lmin=4, lmax=60):
    ells = np.arange(len(cl))
    sel = (ells >= lmin) & (ells <= lmax)
    return float(np.mean(cl[sel] / target))


class TestConditionalCore:
    def test_output_spectrum_matches_target(self):
        np.random.seed(11)
        shells = joint_faithful_shells(2)
        out = generate_next_shell_conditional(shells, toy_gls(3), [0, 1, 2])
        cl = hp.anafast(out, lmax=LMAX)
        # band-mean ratio: ~57 modes-of-ell, 4-sigma tolerance ~ 0.1
        assert band_mean_ratio(cl, AUTO) == pytest.approx(1.0, abs=0.12)

    def test_output_correlates_with_neighbours(self):
        np.random.seed(12)
        shells = joint_faithful_shells(2)
        out = generate_next_shell_conditional(shells, toy_gls(3), [0, 1, 2])
        cross = hp.anafast(out, shells[-1], lmax=LMAX)
        # theoretical r = CROSS/AUTO = 0.5; generous 4-sigma band
        assert band_mean_ratio(cross, CROSS) == pytest.approx(1.0, abs=0.25)

    def test_k0_independent_branch(self):
        np.random.seed(13)
        out = generate_next_shell_conditional([], toy_gls(1), [0], nside=NSIDE)
        cl = hp.anafast(out, lmax=LMAX)
        assert band_mean_ratio(cl, AUTO) == pytest.approx(1.0, abs=0.12)

    def test_wrong_indices_length_raises(self):
        shells = joint_faithful_shells(2)
        with pytest.raises(ValueError, match='length K\\+1'):
            generate_next_shell_conditional(shells, toy_gls(3), [0, 1, 2, 3])

    def test_deterministic_under_seed(self):
        shells = joint_faithful_shells(2)
        np.random.seed(42)
        a = generate_next_shell_conditional(shells, toy_gls(3), [0, 1, 2])
        np.random.seed(42)
        b = generate_next_shell_conditional(shells, toy_gls(3), [0, 1, 2])
        assert np.array_equal(a, b)   # the bit-identity property production relies on
