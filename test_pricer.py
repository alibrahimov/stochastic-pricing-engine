import numpy as np
import pytest

from monte_carlo_pricer import CPP_AVAILABLE, MonteCarloPricingEngine

needs_cpp = pytest.mark.skipif(not CPP_AVAILABLE, reason="C++ module not compiled")


@pytest.fixture(scope="module")
def engine():
    return MonteCarloPricingEngine(S0=100, K=100, T=1, r=0.05, sigma=0.2, simulations=50000, steps=50)


def test_black_scholes_call(engine):
    assert abs(engine.black_scholes_call() - 10.4506) < 1e-4


def test_monte_carlo_call_agrees_with_black_scholes(engine):
    price, error = engine.monte_carlo_call()
    assert abs(price - engine.black_scholes_call()) < 4 * error


def test_simulated_paths_are_a_martingale_after_discounting(engine):
    final = engine.discount * engine.simulate_gbm_paths()[:, -1]
    assert abs(final.mean() - engine.S0) < 4 * final.std() / np.sqrt(len(final))


def test_geometric_asian_formula_agrees_with_simulation(engine):
    paths = engine.simulate_gbm_paths()[:, 1:]
    payoff = engine.discount * np.maximum(np.exp(np.log(paths).mean(axis=1)) - engine.K, 0)
    assert abs(payoff.mean() - engine.geometric_asian_call()) < 4 * payoff.std() / np.sqrt(len(payoff))


def test_asian_call_with_one_step_is_a_european_call():
    one_step = MonteCarloPricingEngine(S0=100, K=100, T=1, r=0.05, sigma=0.2, steps=1)
    assert abs(one_step.geometric_asian_call() - one_step.black_scholes_call()) < 1e-9


def test_control_variate_keeps_the_price_and_cuts_the_error(engine):
    plain, plain_error = engine.monte_carlo_asian_call(control_variate=False)
    control, control_error = engine.monte_carlo_asian_call()
    assert abs(plain - control) < 4 * plain_error
    assert control_error < plain_error / 10


@needs_cpp
@pytest.mark.parametrize("threads", [1, 2])
def test_cpp_call_agrees_with_black_scholes(engine, threads):
    price, error = engine.monte_carlo_call_cpp(threads)
    assert abs(price - engine.black_scholes_call()) < 4 * error


@needs_cpp
@pytest.mark.parametrize("threads", [1, 2])
def test_cpp_asian_call_agrees_with_python(engine, threads):
    price, error = engine.monte_carlo_asian_call()
    cpp_price, cpp_error = engine.monte_carlo_asian_call_cpp(threads)
    assert abs(price - cpp_price) < 4 * np.hypot(error, cpp_error)
    assert abs(cpp_error / error - 1) < 0.1


@needs_cpp
def test_cpp_is_reproducible(engine):
    assert engine.monte_carlo_call_cpp() == engine.monte_carlo_call_cpp()
