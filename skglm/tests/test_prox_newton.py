import warnings

import pytest
import numpy as np
from scipy import sparse
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression

from skglm.penalties import L1, L0_5, L2_3, MCPenalty, SCAD, WeightedL1
from skglm.datafits import Gamma, Logistic, Quadratic
from skglm.solvers.prox_newton import ProxNewton

from skglm.utils.data import make_correlated_data


@pytest.mark.parametrize("X_density", [1., 0.5])
@pytest.mark.parametrize("fit_intercept", [True, False])
@pytest.mark.parametrize("ws_strategy", ["subdiff", "fixpoint"])
def test_pn_vs_sklearn(X_density, fit_intercept, ws_strategy):
    n_samples, n_features = 12, 25
    rho = 1e-1

    X, y, _ = make_correlated_data(n_samples, n_features, random_state=0,
                                   X_density=X_density)
    y = np.sign(y)

    alpha_max = np.linalg.norm(X.T @ y, ord=np.inf) / (2 * n_samples)
    alpha = rho * alpha_max

    sk_log_reg = LogisticRegression(penalty='l1', C=1/(n_samples * alpha),
                                    fit_intercept=fit_intercept, random_state=0,
                                    tol=1e-12, solver='saga', max_iter=1_000_000)
    sk_log_reg.fit(X, y)

    log_datafit = Logistic()
    l1_penalty = L1(alpha)
    prox_solver = ProxNewton(
        fit_intercept=fit_intercept, tol=1e-12, ws_strategy=ws_strategy)
    w = prox_solver.solve(X, y, log_datafit, l1_penalty)[0]

    np.testing.assert_allclose(w[:n_features], sk_log_reg.coef_.flatten())
    if fit_intercept:
        np.testing.assert_allclose(w[-1], sk_log_reg.intercept_)


@pytest.mark.parametrize("is_sparse", [False, True])
@pytest.mark.parametrize("fit_intercept", [False, True])
def test_pn_l0_5_convergence_and_monotonicity(is_sparse, fit_intercept):
    # Regression test for issue #261: ProxNewton line search must handle
    # non-convex penalties such as L0_5 without getting stuck or increasing
    # the objective.
    X, y, _ = make_correlated_data(50, 100, random_state=0)
    y = np.abs(y) // 1
    if is_sparse:
        X = sparse.csc_matrix(X)

    datafit = Quadratic()
    grad0 = X.T @ (-y) / len(y)
    alpha = L1(alpha=1.).alpha_max(grad0) / 10.
    penalty = L0_5(alpha=alpha)

    tol = 1e-4
    solver = ProxNewton(
        max_iter=20, max_pn_iter=20, tol=tol, p0=10,
        fit_intercept=fit_intercept, ws_strategy="fixpoint"
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        w, p_objs, stop_crit = solver.solve(X, y, datafit, penalty)

    assert stop_crit <= tol
    assert len(p_objs) > 1
    assert np.all(np.diff(p_objs) <= 1e-12)
    assert np.any(w[:X.shape[1]] != 0)


@pytest.mark.parametrize(
    "datafit, penalty_cls, penalty_kwargs",
    [
        (Quadratic(), L2_3, {}),
        (Quadratic(), MCPenalty, {"gamma": 3.0}),
        (Quadratic(), SCAD, {"gamma": 3.7}),
        (Gamma(), L0_5, {}),
    ],
)
def test_pn_nonconvex_penalties(datafit, penalty_cls, penalty_kwargs):
    X, y, _ = make_correlated_data(50, 100, random_state=0)
    if isinstance(datafit, Gamma):
        y = np.abs(y) + 0.5
        grad0 = X.T @ (1. - y) / len(y)
    else:
        y = np.abs(y) // 1
        grad0 = X.T @ (-y) / len(y)

    alpha = L1(alpha=1.).alpha_max(grad0) / 10.
    penalty = penalty_cls(alpha=alpha, **penalty_kwargs)

    tol = 1e-4
    solver = ProxNewton(
        max_iter=20, max_pn_iter=20, tol=tol, p0=10,
        fit_intercept=False, ws_strategy="fixpoint"
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        _, p_objs, stop_crit = solver.solve(X, y, datafit, penalty)

    assert stop_crit <= tol
    assert np.all(np.diff(p_objs) <= 1e-12)


def test_pn_weighted_l1_fit_intercept():
    X, y, _ = make_correlated_data(20, 30, random_state=0)
    y = np.sign(y)
    weights = np.linspace(0.5, 1.5, X.shape[1])
    alpha = 0.1 * np.max(np.abs(X.T @ y) / (2 * len(y) * weights))

    solver = ProxNewton(fit_intercept=True, tol=1e-8)
    w, p_objs, stop_crit = solver.solve(X, y, Logistic(), WeightedL1(alpha, weights))

    assert stop_crit <= 1e-8
    assert np.all(np.diff(p_objs) <= 1e-12)
    assert len(w) == X.shape[1] + 1


if __name__ == '__main__':
    pass
