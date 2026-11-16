"""The array version of the conditional draw against the original loop over every (ell, m).

Same inputs and the same random state must give the same shell, and must consume the same
number of random draws, so that the shells that follow in a run are unchanged too.
"""

import numpy as np
import healpy as hp
import pytest

from glass.ext.extend.sampler import _generate_conditional_shell

from _reference_loop import generate_conditional_shell_loop


def random_gls(n, lmax, rng):
    """GLASS-ordered spectra of n correlated fields with an ell-dependent, positive-definite covariance."""
    ell = np.arange(lmax + 1)
    base = 1e-2 / (1.0 + ell / 20.0) ** 1.5
    L = np.tril(rng.uniform(0.2, 1.0, size=(n, n))) + 2.0 * np.eye(n)
    C = L @ L.T
    d = np.sqrt(np.diag(C))
    R = C / np.outer(d, d)                       # correlation matrix
    amp = rng.uniform(0.5, 2.0, size=n)
    gls = []
    for i in range(n):
        for j in range(i, -1, -1):
            # weaker correlation at high ell, as for shells further apart in units of the wave size
            damp = 1.0 if i == j else np.exp(-ell / (lmax * 0.7))
            gls.append(R[i, j] * np.sqrt(amp[i] * amp[j]) * base * damp)
    return gls


def gaussian_maps(gls, n, nside, lmax, seed):
    np.random.seed(seed)
    return [hp.synfast(gls[i * (i + 1) // 2], nside, lmax=lmax) for i in range(n)]


@pytest.mark.parametrize("K,nside,lmax", [(1, 16, 32), (3, 32, 64), (5, 32, 127), (8, 64, 128)])
def test_array_draw_equals_loop(K, nside, lmax):
    rng = np.random.default_rng(100 + K)
    gls = random_gls(K + 1, lmax, rng)
    shells = gaussian_maps(gls, K, nside, lmax, seed=K)
    idx = list(range(K + 1))

    np.random.seed(2026)
    ref = generate_conditional_shell_loop(shells, gls, idx)
    state_ref = np.random.get_state()

    np.random.seed(2026)
    new = _generate_conditional_shell(shells, gls, idx)
    state_new = np.random.get_state()

    # the same number of random draws were taken: the generator is left in the same state
    assert state_ref[2] == state_new[2] and np.array_equal(state_ref[1], state_new[1])
    assert state_ref[3] == state_new[3] and state_ref[4] == state_new[4]

    # the same shell, to rounding error of the conditional mean
    scale = np.std(ref)
    assert np.max(np.abs(new - ref)) <= 1e-12 * scale


def test_zero_conditional_variance_takes_no_draws():
    """With perfectly correlated spectra the conditional variance clips to zero: no draw, mean only."""
    K, nside, lmax = 1, 16, 32
    flat = np.full(lmax + 1, 1e-2)
    gls = [flat, flat, flat * 1.0101]            # target fully determined by the one conditioning shell (with the ridge)
    shells = gaussian_maps(gls, K, nside, lmax, seed=3)
    np.random.seed(11); ref = generate_conditional_shell_loop(shells, gls, [0, 1]); s1 = np.random.get_state()
    np.random.seed(11); new = _generate_conditional_shell(shells, gls, [0, 1]); s2 = np.random.get_state()
    assert s1[2] == s2[2] and np.array_equal(s1[1], s2[1])
    assert np.max(np.abs(new - ref)) <= 1e-12 * max(np.std(ref), 1e-30)


def test_precomputed_alms_give_the_same_shell():
    """Passing the window harmonics computed once (shell_alm) equals transforming inside the draw, bit for bit."""
    from glass.ext.extend.sampler import generate_next_shell_conditional, shell_alm
    K, nside, lmax = 5, 32, 64
    rng = np.random.default_rng(42)
    gls = random_gls(K + 1, lmax, rng)
    shells = [m.astype(np.float32) for m in gaussian_maps(gls, K, nside, lmax, seed=9)]
    idx = list(range(K + 1))
    np.random.seed(77); a = generate_next_shell_conditional(shells, gls, idx)
    np.random.seed(77); b = generate_next_shell_conditional(shells, gls, idx,
                                                            previous_alms=[shell_alm(s, gls) for s in shells])
    assert np.array_equal(a, b)
    with pytest.raises(ValueError):
        generate_next_shell_conditional(shells, gls, idx, previous_alms=[shell_alm(shells[0], gls)])
