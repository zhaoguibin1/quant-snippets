import numpy as np
import pytest

from quant_snippets.ewma_volatility import ewma_vol


def _var_from_sigma(sigma):
    return np.square(sigma)


def test_empty_and_single():
    assert ewma_vol(np.array([], dtype=np.float64)).shape == (0,)
    r = np.array([0.02], dtype=np.float64)
    np.testing.assert_allclose(ewma_vol(r), np.array([0.02]))


def test_recursion_matches_closed_form():
    r = np.array([0.01, -0.02, 0.015, 0.0, 0.03], dtype=np.float64)
    lam = 0.94
    sigma = ewma_vol(r, lam)
    var = _var_from_sigma(sigma)
    assert var[0] == pytest.approx(r[0] ** 2)
    for t in range(1, len(r)):
        expected = lam * var[t - 1] + (1 - lam) * r[t - 1] ** 2
        assert var[t] == pytest.approx(expected)


def test_no_lookahead_last_return_does_not_enter_sigma():
    r = np.array([0.01, -0.02, 0.015, 0.03], dtype=np.float64)
    sigma = ewma_vol(r, 0.94)
    # Appending a huge return must not change any earlier sigma, including the last.
    sigma_ext = ewma_vol(np.append(r, 0.99), 0.94)
    np.testing.assert_allclose(sigma_ext[:-1], sigma)
    # sigma[t] is a function of r[:t] only, so it matches a prefix run.
    for t in range(len(r)):
        prefix = ewma_vol(r[: t + 1], 0.94)
        assert prefix[t] == pytest.approx(sigma[t])


def test_lambda_boundaries():
    r = np.array([0.05, -0.01, 0.02], dtype=np.float64)
    # lam=1 freezes the initial variance
    sig = ewma_vol(r, 1.0)
    np.testing.assert_allclose(sig, np.full(3, abs(r[0])))
    # lam=0 sets sigma[t] = |r[t-1]| for t>=1
    sig0 = ewma_vol(r, 0.0)
    assert sig0[0] == pytest.approx(abs(r[0]))
    np.testing.assert_allclose(sig0[1:], np.abs(r[:-1]))


def test_invalid_lambda_raises():
    r = np.array([0.01, 0.02], dtype=np.float64)
    with pytest.raises(ValueError):
        ewma_vol(r, -0.01)
    with pytest.raises(ValueError):
        ewma_vol(r, 1.01)
