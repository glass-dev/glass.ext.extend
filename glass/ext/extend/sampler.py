# Conditional Gaussian sampling of matter shells in harmonic space.
#
# Implementation notes:
#   - Linear solves instead of an explicit matrix inverse, for numerical stability
#     and fewer negative-variance clips.
#   - lmax = min(4 * NSIDE - 1, lmax_theory), which limits mode loss and cutoff leakage.
#   - Real m=0 means, as required for a real field.
#   - The conditioning operator is computed once per ell and reused for all m.
#   - Input checks on the length of shell_indices and the target position.
#   - Diagnostics: count of clipped conditional variances and median condition number.
#

import numpy as np
import healpy as hp

def get_gl_index(i: int, j: int, n_shells: int) -> int:
    """
    Return the GLASS-list index of spectrum (i, j) with j <= i.
    GLASS order is (0,0), (1,1), (1,0), (2,2), (2,1), (2,0), ...
    Note: n_shells is unused but kept for API compatibility.
    """
    if j > i:
        i, j = j, i
    return i * (i + 1) // 2 + (i - j)

def shell_alm(shell, theoretical_gls):
    """
    Harmonic coefficients of one window shell, at the lmax the conditional draw uses.
    A shell stays in the window for several draws; computing this once and passing it back
    through `previous_alms` gives the same numbers as recomputing it for every draw.
    """
    nside = hp.get_nside(shell)
    lmax_safe = min(4 * nside - 1, len(theoretical_gls[0]) - 1)
    return hp.map2alm(shell, lmax=lmax_safe)


def generate_next_shell_conditional(previous_k_shells, theoretical_gls, shell_indices, nside=None,
                                    previous_alms=None):
    """
    K=0: Independent Gaussian (no conditioning)
    K>0: Multivariate conditional sampling

    previous_alms (optional): the result of `shell_alm` for each shell of previous_k_shells,
    in the same order. When given, the shells are not transformed again.
    """
    K = len(previous_k_shells)
    
    if K == 0:
        return _generate_independent_shell(theoretical_gls, shell_indices, nside)
    else:
        return _generate_conditional_shell(previous_k_shells, theoretical_gls, shell_indices,
                                           previous_alms=previous_alms)

def _generate_independent_shell(theoretical_gls, shell_indices, nside):
    """Generate uncorrelated Gaussian shell (K=0 baseline)."""
    if len(shell_indices) != 1:
        raise ValueError("K=0 requires shell_indices=[target_idx]")
    
    target_idx = shell_indices[0]
    lmax_theory = len(theoretical_gls[0]) - 1
    
    if nside is None:
        nside = 1024  # default
    lmax_safe = min(4 * nside - 1, lmax_theory)
    
    gl_idx = get_gl_index(target_idx, target_idx, None)
    cl_theory = theoretical_gls[gl_idx][:lmax_safe+1]
    
    # Independent Gaussian realization
    alm = hp.synalm(cl_theory, lmax=lmax_safe, new=True)
    shell = hp.alm2map(alm, nside=nside, lmax=lmax_safe)
    shell = shell - np.mean(shell)  # zero mean
    
    print(f"Generated independent shell (K=0): lmax={lmax_safe}, no conditioning")
    return shell

def _A_dot(A, x_n):
    """Conditional mean for every m at once: sum over the K shells of A[k] * x_n[k, :]."""
    mu = A[0] * x_n[0]
    for k in range(1, len(A)):
        mu = mu + A[k] * x_n[k]
    return mu


def _generate_conditional_shell(previous_k_shells, theoretical_gls, shell_indices, previous_alms=None):
    """
    Generates the next shell conditionally based on the previous k shells.
    Implements multivariate normal conditioning (GLASS Appendix B) with:
      - Stable linear solves instead of explicit matrix inversion
      - Real m=0 handling
      - Input checks and light diagnostics

    Inputs:
      previous_k_shells : list[ndarray]  length K, HEALPix maps (same NSIDE)
      theoretical_gls   : list[ndarray]  GLASS triangular list of C_ell arrays
      shell_indices     : list[int]      length K+1, last index is the target shell

    Output:
      new_shell : ndarray  HEALPix map of the new shell
    """

    # Basic input checks
    if not previous_k_shells:
        raise ValueError("previous_k_shells cannot be empty.")
    K = len(previous_k_shells)
    if len(shell_indices) != K + 1:
        raise ValueError("shell_indices must have length K+1 with the target as the last element.")
    target_idx = shell_indices[-1]

    nside = hp.get_nside(previous_k_shells[0])
    # Robust lmax: match maps and theory
    lmax_theory = len(theoretical_gls[0]) - 1
    lmax_safe = min(4 * nside - 1, lmax_theory)

    # Precompute a_lm for input shells at the chosen lmax
    if previous_alms is None:
        previous_alms = [hp.map2alm(shell, lmax=lmax_safe) for shell in previous_k_shells]
    elif len(previous_alms) != K or any(len(a) != hp.Alm.getsize(lmax_safe) for a in previous_alms):
        raise ValueError("previous_alms must hold one shell_alm() result per conditioning shell.")
    new_shell_alm = np.zeros_like(previous_alms[0], dtype=np.complex128)
    alm_stack = np.asarray(previous_alms, dtype=np.complex128)   # shape (K, n_alm)
    m_all = np.arange(lmax_safe + 1)

    # Diagnostics
    neg_var_count = 0
    cond_nums = []

    # Loop over multipoles
    for ell in range(2, lmax_safe + 1):  # skip ell=0,1
        # Build Sigma_n (KxK) and Sigma_12 (K,) at this ell using theory
        Sigma_n = np.empty((K, K), dtype=float)
        for i in range(K):
            ii = shell_indices[i]
            for j in range(i, K):
                jj = shell_indices[j]
                cov_ell = theoretical_gls[get_gl_index(ii, jj, None)][ell]
                Sigma_n[i, j] = Sigma_n[j, i] = cov_ell

        Sigma_12 = np.empty(K, dtype=float)
        for i in range(K):
            ii = shell_indices[i]
            Sigma_12[i] = theoretical_gls[get_gl_index(target_idx, ii, None)][ell]

        Sigma_c_ell = theoretical_gls[get_gl_index(target_idx, target_idx, None)][ell]

        # Numerical stabilizer (ridge). Scale by average variance at this ell.
        eps = 1e-2 * np.trace(Sigma_n) / max(K, 1)
        Sigma = Sigma_n + eps * np.eye(K)

        # Condition number for diagnostics
        try:
            cond_nums.append(np.linalg.cond(Sigma))
        except Exception:
            cond_nums.append(np.inf)

        # Compute A = Sigma_12 Σ^{-1} via a solve on Σ^T y = Sigma_12
        # This avoids explicit inversion and preserves symmetry.
        A = np.linalg.solve(Sigma.T, Sigma_12).astype(float)  # shape (K,)

        # Conditional variance: C_yy - Sigma_12 Σ^{-1} Sigma_12^T = C_yy - Sigma_12 @ A
        Sigma_c_cond = float(Sigma_c_ell - Sigma_12 @ A)
        if Sigma_c_cond < 0.0:
            neg_var_count += 1
            Sigma_c_cond = 0.0  # clip small negatives from FP/PSD drift

        # Draw for all m at this ell in one array operation, with the same mean operator A.
        # The random numbers are taken in the same order as a loop over m would take them:
        # one for m = 0, then (real, imaginary) for m = 1, 2, ..., ell.
        alm_index = hp.Alm.getidx(lmax_safe, ell, m_all[:ell + 1])
        x_n = alm_stack[:, alm_index]                 # shape (K, ell + 1)

        # Conditional mean μ = A · x_n for every m
        mu = _A_dot(A, x_n)
        values = mu.copy()
        values[0] = mu[0].real                        # real m = 0 for a real field

        if Sigma_c_cond > 0.0:
            z = np.random.standard_normal(2 * ell + 1)
            s = np.sqrt(Sigma_c_cond / 2.0)
            values[0] = mu[0].real + (0.0 + np.sqrt(Sigma_c_cond) * z[0])
            values[1:] = mu[1:] + ((0.0 + s * z[1::2]) + 1j * (0.0 + s * z[2::2]))
        new_shell_alm[alm_index] = values

    print(f"Conditional Sampling: finished. lmax={lmax_safe}, neg-var clips={neg_var_count}, "
          f"median cond(Sigma)≈{np.median(cond_nums):.2e}")

    # Back to map space
    new_shell = hp.alm2map(new_shell_alm, nside=nside, lmax=lmax_safe)

    return new_shell

def scale_factor_grid(zmin: float, zmax: float, *, num: int) -> np.ndarray:
    """Creates a redshift grid with uniform spacing in scale factor a = 1 / (1 + z).

    This function takes a redshift range and the desired number of shells (num)
    and returns an array of redshift bin edges.

    Args:
        zmin: The minimum redshift of the grid.
        zmax: The maximum redshift of the grid.
        num: The number of shells (intervals) to create.

    Returns:
        An array of `num + 1` redshift values representing the bin edges.
    """
    # Convert redshift bounds to scale factor bounds
    # Note the inverse relationship: zmin -> a_max, zmax -> a_min
    a_max = 1. / (1. + zmin)
    a_min = 1. / (1. + zmax)

    # Create a uniformly spaced grid in the scale factor `a`
    # We need `num + 1` points to define `num` shells
    a_grid = np.linspace(a_min, a_max, num + 1)

    # Convert the scale factor grid back to a redshift grid
    z_grid = 1. / a_grid - 1.

    # The grid is currently decreasing in z, so we reverse it to be increasing
    return z_grid[::-1]


def gaussian_from_shell(delta: np.ndarray, shift: float) -> np.ndarray:
    """Maps a shell's density contrast to the Gaussian field of the lognormal model.

    Returns g = log(delta + shift). The log is undefined where delta + shift <= 0,
    so such pixels (and non-finite ones) raise an error instead of silently
    filling the map with NaN.
    """
    x = delta + shift
    ok = x > 0
    if not np.all(ok):
        raise ValueError(
            f"{np.count_nonzero(~ok)} pixels have delta + shift <= 0 or are not finite "
            f"(min delta {np.nanmin(delta):.3f}, shift {shift}); the lognormal model "
            "needs delta > -shift in every pixel. Use a larger --shift.")
    return np.log(x)