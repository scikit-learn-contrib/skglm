import numpy as np
import scipy.optimize
import pytest

from sklearn.linear_model import HuberRegressor
from numpy.testing import assert_allclose, assert_array_less
from scipy.sparse import csc_matrix

from skglm.datafits import (Huber, Logistic, Poisson, Gamma, Cox, WeightedQuadratic,
                            Quadratic, QuadraticHessian)
from skglm.penalties import L1, WeightedL1
from skglm.solvers import AndersonCD, FISTA, ProxNewton
from skglm import GeneralizedLinearEstimator
from skglm.utils.data import make_correlated_data
from skglm.utils.data import make_dummy_survival_data


@pytest.mark.parametrize('fit_intercept', [False, True])
def test_huber_datafit(fit_intercept):
    # test only datafit: there does not exist other implems with sparse penalty
    X, y, _ = make_correlated_data(n_samples=20, n_features=10, random_state=0)
    # disable L2^2 regularization (alpha=0)
    their = HuberRegressor(
        fit_intercept=fit_intercept, alpha=0, tol=1e-12, epsilon=1.35
    ).fit(X, y)

    # sklearn optimizes over a scale, we must match delta:
    delta = their.epsilon * their.scale_

    # TODO we should have an unpenalized solver
    ours = GeneralizedLinearEstimator(
        datafit=Huber(delta),
        penalty=WeightedL1(1, np.zeros(X.shape[1])),
        solver=AndersonCD(tol=1e-14, fit_intercept=fit_intercept),
    ).fit(X, y)

    assert_allclose(ours.coef_, their.coef_, rtol=1e-3)
    assert_allclose(ours.intercept_, their.intercept_, rtol=1e-4)
    assert_array_less(ours.stop_crit_, ours.solver.tol)


def test_log_datafit():
    n_samples, n_features = 10, 20

    w = np.ones(n_features)
    X, y, _ = make_correlated_data(n_samples, n_features)
    y = np.sign(y)
    Xw = X @ w

    log_datafit = Logistic()
    grad = log_datafit.raw_grad(y, Xw)
    hess = log_datafit.raw_hessian(y, Xw)

    np.testing.assert_equal(grad.shape, (n_samples,))
    np.testing.assert_equal(hess.shape, (n_samples,))

    exp_minus_yXw = np.exp(-y * Xw)
    np.testing.assert_almost_equal(
        exp_minus_yXw / (1 + exp_minus_yXw) ** 2 / len(y), hess)
    np.testing.assert_almost_equal(-grad * (y + n_samples * grad), hess)


def test_logistic_intercept_newton_step():
    # The intercept update is a 1D Newton step on
    #     beta_0 -> F(beta_0, beta) = mean log(1 + exp(-y(X beta + beta_0))).
    # Check (a) the closed-form matches sum(raw_grad)/sum(raw_hessian), and
    # (b) iterating the update converges quadratically to the analytic
    # optimizer log(p/(1-p)) when beta = 0.
    rng = np.random.RandomState(0)
    n_samples = 200
    y = np.where(rng.random(n_samples) < 0.95, 1.0, -1.0)  # mu_0 ~= 0.95
    p_hat = (y == 1).mean()

    df = Logistic()
    Xw = np.zeros(n_samples)  # beta = 0, beta_0 = 0

    step = df.intercept_update_step(y, Xw)
    expected = np.sum(df.raw_grad(y, Xw)) / np.sum(df.raw_hessian(y, Xw))
    np.testing.assert_allclose(step, expected)

    intercept = 0.0
    for _ in range(10):
        intercept -= df.intercept_update_step(y, Xw + intercept)
    np.testing.assert_allclose(intercept, np.log(p_hat / (1 - p_hat)), rtol=1e-8)


def test_logistic_intercept_imbalanced_converges():
    # Regression test for the Newton intercept update: on a strongly imbalanced
    # logistic problem the previous gradient-strategy update (step 1/(4n)
    # scaled gradient) stalled and failed to reach the tolerance within the
    # default iteration budget. The Newton step converges quickly.
    from skglm import SparseLogisticRegression

    rng = np.random.RandomState(0)
    n_samples, n_features = 300, 100
    X = rng.randn(n_samples, n_features)
    # mu_0 ~ 0.97
    y = np.where(rng.random(n_samples) < 0.97, 1.0, -1.0)

    tol = 1e-8
    est = SparseLogisticRegression(
        alpha=0.05, tol=tol, fit_intercept=True, max_iter=50,
    ).fit(X, y)
    assert est.stop_crit_ < tol


def test_poisson():
    try:
        from statsmodels.discrete.discrete_model import Poisson as PoissonRegressor  # noqa
    except ImportError:
        pytest.xfail("`statsmodels` not found. `Poisson` datafit can't be tested.")

    n_samples, n_features = 10, 22
    tol = 1e-14
    X, y, _ = make_correlated_data(n_samples, n_features, random_state=0)
    y = np.abs(y)

    alpha_max = np.linalg.norm(X.T @ (np.ones(n_samples) - y), ord=np.inf) / n_samples
    alpha = alpha_max * 0.1

    df = Poisson()
    pen = L1(alpha)

    solver = ProxNewton(tol=tol, fit_intercept=False)
    model = GeneralizedLinearEstimator(df, pen, solver).fit(X, y)

    poisson_regressor = PoissonRegressor(y, X, offset=None)
    res = poisson_regressor.fit_regularized(
        method="l1", size_trim_tol=tol, alpha=alpha * n_samples, trim_mode="size")
    w_statsmodels = res.params

    assert_allclose(model.coef_, w_statsmodels, rtol=1e-4)


def test_gamma():
    try:
        import statsmodels.api as sm
    except ImportError:
        pytest.xfail("`statsmodels` not found. `Gamma` datafit can't be tested.")

    # When n_samples < n_features, the unregularized Gamma objective does not have a
    # unique minimizer.
    rho = 1e-2
    n_samples, n_features = 100, 10
    X, y, _ = make_correlated_data(n_samples, n_features, random_state=0)
    y[y <= 0] = 0.1
    tol = 1e-14

    alpha_max = np.linalg.norm(X.T @ (1 - y), ord=np.inf) / n_samples
    alpha = rho * alpha_max

    gamma_model = sm.GLM(y, X, family=sm.families.Gamma(sm.families.links.Log()))
    gamma_results = gamma_model.fit_regularized(
        method="elastic_net", L1_wt=1, cnvrg_tol=tol, alpha=alpha)

    clf = GeneralizedLinearEstimator(
        datafit=Gamma(),
        penalty=L1(alpha),
        solver=ProxNewton(fit_intercept=False, tol=tol)
    ).fit(X, y)

    np.testing.assert_allclose(clf.coef_, gamma_results.params, rtol=1e-6)


@pytest.mark.parametrize("use_efron", [True, False])
def test_cox(use_efron):
    rng = np.random.RandomState(1265)
    n_samples, n_features = 10, 30

    # generate data
    X, y = make_dummy_survival_data(n_samples, n_features, normalize=True,
                                    with_ties=use_efron, random_state=0)

    # generate dummy w, Xw
    w = rng.randn(n_features)
    Xw = X @ w

    # check datafit
    cox_df = Cox(use_efron)

    cox_df.initialize(X, y)
    cox_df.value(y, w, Xw)

    # perform test 10 times to consider truncation errors
    # due to usage of finite differences to evaluate grad and Hessian
    for _ in range(10):

        # generate dummy w, Xw
        w = rng.randn(n_features)
        Xw = X @ w

        # check gradient
        np.testing.assert_allclose(
            scipy.optimize.check_grad(
                lambda x: cox_df.value(y, w, x),
                lambda x: cox_df.raw_grad(y, x),
                x0=Xw,
                seed=rng
            ),
            0., atol=1e-6
        )

        # check hessian upper bound
        # Hessian minus its upper bound must be negative semi definite
        hess_upper_bound = np.diag(cox_df.raw_hessian(y, Xw))
        hess = scipy.optimize.approx_fprime(
            xk=Xw,
            f=lambda x: cox_df.raw_grad(y, x),
        )

        positive_eig = np.linalg.eigh(hess - hess_upper_bound)[0]
        positive_eig = positive_eig[positive_eig >= 0.]

        np.testing.assert_allclose(positive_eig, 0., atol=1e-6)


@pytest.mark.parametrize("fit_intercept", [True, False])
def test_sample_weights(fit_intercept):
    """Test that integers sample weights give same result as duplicating rows."""

    rng = np.random.RandomState(0)

    n_samples = 20
    n_features = 100
    X, y, _ = make_correlated_data(
        n_samples=n_samples, n_features=n_features, random_state=0)

    indices = rng.choice(n_samples, 3 * n_samples)

    sample_weights = np.zeros(n_samples)
    for i in indices:
        sample_weights[i] += 1

    X_overs, y_overs = X[indices], y[indices]

    df_weight = WeightedQuadratic(sample_weights=sample_weights)
    df_overs = Quadratic()

    # same df value
    w = np.random.randn(n_features)
    val_overs = df_overs.value(y_overs, X_overs, X_overs @ w)
    val_weight = df_weight.value(y, X, X @ w)
    np.testing.assert_allclose(val_overs, val_weight)

    pen = L1(alpha=1)
    alpha_max = pen.alpha_max(df_weight.gradient(X, y, np.zeros(X.shape[0])))
    pen.alpha = alpha_max / 10
    solver = AndersonCD(tol=1e-12, verbose=10, fit_intercept=fit_intercept)

    model_weight = GeneralizedLinearEstimator(df_weight, pen, solver)
    model_weight.fit(X, y)
    print("#" * 80)
    res = model_weight.coef_
    model = GeneralizedLinearEstimator(df_overs, pen, solver)
    model.fit(X_overs, y_overs)
    res_overs = model.coef_

    np.testing.assert_allclose(res, res_overs)
    # n_iter = model.n_iter_
    # n_iter_overs = model.n_iter_
    # due to numerical errors the assert fails, but (inspecting the verbose output)
    # everything matches up to numerical precision errors in tol:
    # np.testing.assert_equal(n_iter, n_iter_overs)


@pytest.mark.parametrize("sparse", [False, True])
def test_weighted_quadratic_fista(sparse):
    # X.T @ sqrt(weights) vanishes, but the weighted Gram matrix is 16 * I.
    X = np.array([[2., -2.], [-1., 1.], [1., 1.], [-1., -1.], [30., 12.]])
    y = np.array([1., -4., -2., 2., -8.])
    weights = np.array([1., 4., 4., 4., 0.])
    datafit = WeightedQuadratic(weights)
    if sparse:
        X = csc_matrix(X)
    else:
        assert_allclose(datafit.get_global_lipschitz(X, y), 16 / 13)

    # X.T @ (weights * y) = [2, -34]. Soft-threshold at alpha * sum(weights).
    w, _, stop_crit = FISTA(tol=1e-10).solve(X, y, datafit, L1(4 / 13))
    assert stop_crit < 1e-10
    assert_allclose(w, [0., -30 / 16], atol=1e-10)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_weighted_quadratic_sparse_residual(dtype):
    # Subtracting two weighted dot products would lose the unit residual.
    X = csc_matrix([[1., 1.], [1., 0.]], dtype=dtype)
    y = np.array([1e16, 1.], dtype=dtype)
    Xw = X @ np.array([0., 1e16], dtype=dtype)
    datafit = WeightedQuadratic(np.array([1., 3.], dtype=dtype))
    args = X.data, X.indptr, X.indices, y
    datafit.initialize_sparse(*args)
    assert_allclose(datafit.full_grad_sparse(*args, Xw), [-0.75, 0.])
    assert_allclose(datafit.gradient_scalar_sparse(*args, Xw, 0), -0.75)


def test_weighted_quadratic_sparse_cd():
    # Integer weights must agree with explicit row repetition, including
    # an ignored observation and a column with no nonzero entries.
    X = np.array([[1., 0., 3.], [2., 0., 0.], [0., 0., 1.], [-3., 0., 0.]])
    y = np.array([1., 9., -2., 2.])
    weights = np.array([3., 0., 1., 2.])
    rows = np.repeat(np.arange(len(y)), weights.astype(int))
    solver = AndersonCD(fit_intercept=False, tol=1e-10)
    penalty = L1(0.05)
    expected = solver.solve(X[rows], y[rows], Quadratic(), penalty)[0]
    datafit = WeightedQuadratic(weights)
    w, _, stop_crit = solver.solve(csc_matrix(X), y, datafit, penalty)
    assert stop_crit < 1e-10
    assert_allclose(w, expected, atol=1e-9)


def test_HessianQuadratic():
    n_samples = 20
    n_features = 10
    X, y, _ = make_correlated_data(
        n_samples=n_samples, n_features=n_features, random_state=0)
    A = X.T @ X / n_samples
    b = -X.T @ y / n_samples
    alpha = np.max(np.abs(b)) / 10

    pen = L1(alpha)
    solv = AndersonCD(warm_start=False, verbose=2, fit_intercept=False)
    lasso = GeneralizedLinearEstimator(Quadratic(), pen, solv).fit(X, y)
    qpl1 = GeneralizedLinearEstimator(QuadraticHessian(), pen, solv).fit(A, b)

    np.testing.assert_allclose(lasso.coef_, qpl1.coef_)
    # check that it's not just because we got alpha too high and thus 0 coef
    np.testing.assert_array_less(0.1, np.max(np.abs(qpl1.coef_)))


if __name__ == '__main__':
    pass
