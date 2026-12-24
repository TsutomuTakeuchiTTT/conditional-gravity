#!/usr/bin/env python3
"""Finite-cell algebraic audit of the level-transport information model.

Run: python level_dual_contact_audit.py --output level_dual_contact_audit.json
Requires Python 3.10+, NumPy, and SciPy.

Checks one finite KKT example, not a self-consistent gravitational equilibrium.
No continuum-convergence experiment is performed by this script.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
from numpy.typing import NDArray
from scipy.optimize import root, brentq
from scipy.special import softmax

Array = NDArray[np.float64]


def covariance(p: Array) -> Array:
    return np.diag(p) - np.outer(p, p)


def mass_tangent(s: Array) -> Array:
    out = np.zeros((s.size, s.size - 1))
    out[:-1] = np.eye(s.size - 1)
    out[-1] = -s[:-1] / s[-1]
    return out


def relative_error(a: Array, b: Array) -> float:
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))


def fisher_pullback(e: Array, gamma: Array, kernel: Array, s: Array,
                    sampling: str, active: tuple[int, ...] = ()) -> Array:
    """Minimize the full kernel Fisher quadratic subject to linear constraints.

    V includes all levels. N includes only positive levels; increments of
    empty-level weights at free cells are determined by volume constraints.
    Coordinates are d[0:n-1], with the final density increment fixed by mass.
    """
    m, n = kernel.shape
    mu = float(gamma @ e)
    if sampling == 'V':
        weights = gamma
        volume_indices = tuple(range(n - 1))
    elif sampling == 'N':
        if np.any(e <= 0):
            raise ValueError('N pullback requires positive levels only.')
        weights = gamma * e / mu
        volume_indices = active
    else:
        raise ValueError('sampling must be V or N')
    if np.any(kernel <= 0) or np.any(weights <= 0):
        raise ValueError('The Fisher audit requires strictly positive entries.')
    rows = []
    for a in range(m):
        row = np.zeros((m, n)); row[a, :] = 1.0
        rows.append(row.ravel())
    for i in volume_indices:
        row = np.zeros((m, n)); row[:, i] = gamma
        rows.append(row.ravel())
    for i in range(n - 1):
        row = np.zeros((m, n)); row[:, i] = gamma * e
        rows.append(row.ravel())
    B = np.asarray(rows)
    inverse_diagonal = (kernel / weights[:, None]).ravel()
    gram = (B * inverse_diagonal[None, :]) @ B.T
    target = np.zeros((len(rows), n - 1))
    target[-(n - 1):] = np.diag(s[:-1])
    return target.T @ np.linalg.solve(gram, target)


def n_dual_hessian(e: Array, gamma: Array, kernel: Array,
                   s: Array) -> Array:
    """Density Hessian for the face with cell 0 active and final cell free."""
    mu = float(gamma @ e)
    aa = sum(mu*g/x * covariance(k)[0:1, 0:1]
             for g, x, k in zip(gamma, e, kernel))
    ab = sum(mu*g * covariance(k)[0:1, :-1]
             for g, k in zip(gamma, kernel))
    bb = sum(mu*g*x * covariance(k)[:-1, :-1]
             for g, x, k in zip(gamma, e, kernel))
    schur = bb - ab.T @ np.linalg.solve(aa, ab)
    D = np.diag(s[:-1])
    return D @ np.linalg.solve(schur, D)


def particle_correction(e: Array, gamma: Array, kernel: Array,
                        s: Array) -> tuple[float, Array]:
    mu = float(gamma @ e)
    p = ((gamma * e) @ kernel) / mu
    cost = np.sum((gamma * e / mu)[:, None] * kernel * np.log(kernel / s))
    bg = np.sum(p * np.log(p / s))
    return float(cost - bg), p


def run_audit() -> dict:
    s = np.array([.12, .23, .31, .34])
    e = np.array([0., 1., 2.7, 4.2])
    gamma = np.array([.35, .18, .25, .22])
    mu = float(gamma @ e)
    T = mass_tangent(s)
    D = np.diag(s[:-1])

    # V: enforce volume marginals by solving the finite dual equations.
    theta_v = np.array([.45, -.2, .1, 0.])
    def kernel_v(lam: Array) -> Array:
        return softmax(np.log(s)[None, :] + lam[None, :]
                       + e[:, None] * theta_v[None, :], axis=1)
    solved = root(lambda x: (gamma @ kernel_v(np.r_[x, 0.]) - s)[:-1],
                  np.zeros(s.size - 1), tol=1e-12)
    kv = kernel_v(np.r_[solved.x, 0.])
    volume_residual = float(np.max(np.abs(gamma @ kv - s)))
    if volume_residual > 1e-11:
        raise RuntimeError(f'V volume marginal solve failed: {solved.message}')
    moments = [sum(g*x**r * covariance(k)[:-1, :-1]
                   for g, x, k in zip(gamma, e, kv)) for r in range(3)]
    schur_v = moments[2] - moments[1] @ np.linalg.solve(moments[0], moments[1])
    hv = D @ np.linalg.solve(schur_v, D)
    hv_fisher = fisher_pullback(e, gamma, kv, s, 'V')

    # N: construct a strict single-active KKT point.
    ep, gp = e[1:], gamma[1:]
    g = float(gp.sum())
    theta_n = np.array([.8, 0., 0., 0.])
    def kernel_n(lam0: float) -> Array:
        lam = np.array([lam0, 0., 0., 0.])
        return softmax(np.log(s)[None, :] + mu*lam[None, :]/ep[:, None]
                       + mu*theta_n[None, :], axis=1)
    lam0 = brentq(lambda x: float((gp @ kernel_n(x))[0] - s[0]),
                 -3., 0., xtol=1e-14)
    kn = kernel_n(lam0)
    rho = (s - gp @ kn) / gamma[0]
    if lam0 >= 0 or np.min(rho[1:]) <= 0:
        raise RuntimeError('Strict single-active complementarity did not hold.')
    hn = n_dual_hessian(ep, gp, kn, s)
    hn_fisher = fisher_pullback(ep, gp, kn, s, 'N', active=(0,))

    # First contact: independent covariance-matrix check of kappa.
    cap = mu/g
    p_contact = np.r_[s[0]/g, (1-s[0]/g)*s[1:]/(1-s[0])]
    u_contact = mu*p_contact/s
    k_contact = np.broadcast_to(p_contact, (ep.size, s.size))
    h_contact = n_dual_hessian(ep, gp, k_contact, s)
    h_bg = T.T @ np.diag(s/(mu*u_contact)) @ T
    inverse_moment = float(gp @ (1/ep) / g)
    chi = cap*inverse_moment - 1
    sf = float(s[1:] @ u_contact[1:])
    kappa = s[0]/(cap*chi*sf)
    c = T[0]
    expected_contact = h_bg + kappa*np.outer(c, c)

    # Exact free-cell aggregation: change only the free-cell mass shares.
    changed_shares = np.array([.30, .33, .37])
    kn2 = kn.copy()
    kn2[:, 1:] = (1-kn[:, 0])[:, None]*changed_shares[None, :]
    if np.min((s - gp @ kn2)[1:]) <= 0:
        raise RuntimeError('Changed free-cell configuration lost its slack.')
    j1, p1 = particle_correction(ep, gp, kn, s)
    j2, p2 = particle_correction(ep, gp, kn2, s)
    ua = mu*p1/s
    hj = hn - T.T @ np.diag(s/(mu*ua)) @ T
    one_entry = np.zeros_like(hj); one_entry[0, 0] = hj[0, 0]

    checks = {
        'V_dual_vs_full_fisher_relative_error': relative_error(hv, hv_fisher),
        'N_dual_vs_full_fisher_relative_error': relative_error(hn, hn_fisher),
        'contact_rank_one_relative_error': relative_error(h_contact, expected_contact),
        'free_cell_aggregation_J_absolute_difference': abs(j1-j2),
        'single_active_J_hessian_off_entry_norm': float(np.linalg.norm(hj-one_entry)),
    }
    if max(checks.values()) > 1e-11:
        raise RuntimeError(f'A matrix identity check failed: {checks}')
    return {
        'scope': 'One finite N_c=4, m=4 conditional KKT audit. No gravitational equilibrium or continuum experiment.',
        'parameters': {'cell_weights': s.tolist(), 'levels': e.tolist(),
                       'level_weights': gamma.tolist(), 'mu': mu},
        'checks': checks,
        'contact': {'u': u_contact.tolist(), 'u_cap': cap,
                    'A_cap': inverse_moment, 'chi': chi, 'kappa': float(kappa)},
        'single_active_example': {'lambda_0': float(lam0), 'empty_kernel': rho.tolist(),
                                 'u_first': (mu*p1/s).tolist(),
                                 'u_changed_free_cells': (mu*p2/s).tolist(),
                                 'J_first': j1, 'J_changed': j2},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path,
                        default=Path(__file__).with_suffix('.json'))
    args = parser.parse_args()
    report = run_audit()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False)
    args.output.write_text(text + '\n', encoding='utf-8')
    print(text)


if __name__ == '__main__':
    main()
