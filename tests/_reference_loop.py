"""Reference implementation of the conditional draw: the original loop over every (ell, m).

Kept only for tests. `glass.ext.extend.sampler._generate_conditional_shell` handles all the m of one ell in a
single array operation and must give the same shell from the same random state
(tests/test_sampler_vectorised.py).
"""

import numpy as np
import healpy as hp

from glass.ext.extend.sampler import get_gl_index


def generate_conditional_shell_loop(previous_k_shells, theoretical_gls, shell_indices):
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
    previous_alms = [hp.map2alm(shell, lmax=lmax_safe) for shell in previous_k_shells]
    new_shell_alm = np.zeros_like(previous_alms[0], dtype=np.complex128)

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

        # Draw for all m at this ell using the same mean operator A
        for m in range(ell + 1):
            alm_index = hp.Alm.getidx(lmax_safe, ell, m)
            x_n = np.array([alm[alm_index] for alm in previous_alms])  # shape (K,)

            # Conditional mean μ = A · x_n
            mu = np.dot(A, x_n)

            # Draw the conditional sample
            if m == 0:
                # Enforce real m=0 for a real field
                mu = float(mu.real)
                if Sigma_c_cond > 0.0:
                    rand = np.random.normal(loc=0.0, scale=np.sqrt(Sigma_c_cond))
                    new_shell_alm[alm_index] = mu + rand
                else:
                    new_shell_alm[alm_index] = mu
            else:
                if Sigma_c_cond > 0.0:
                    s = np.sqrt(Sigma_c_cond / 2.0)
                    rand = np.random.normal(0.0, s) + 1j * np.random.normal(0.0, s)
                    new_shell_alm[alm_index] = mu + rand
                else:
                    new_shell_alm[alm_index] = mu

    print(f"Conditional Sampling: finished. lmax={lmax_safe}, neg-var clips={neg_var_count}, "
          f"median cond(Sigma)≈{np.median(cond_nums):.2e}")

    # Back to map space
    new_shell = hp.alm2map(new_shell_alm, nside=nside, lmax=lmax_safe)

    return new_shell
