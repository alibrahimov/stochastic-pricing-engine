import logging
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import norm

try:
    import mc_pricer_cpp
    CPP_AVAILABLE = True
except ImportError:
    CPP_AVAILABLE = False

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")


class MonteCarloPricingEngine:
    """Prices calls under geometric Brownian motion. Simulated prices come with their standard error."""

    def __init__(self, S0: float, K: float, T: float, r: float, sigma: float,
                 simulations: int = 50000, steps: int = 252, seed: int = 42):
        self.S0 = S0
        self.K = K
        self.T = T
        self.r = r
        self.sigma = sigma
        self.simulations = simulations
        self.steps = steps
        self.seed = seed
        self.discount = np.exp(-r * T)

    # ---------- Closed-form prices ----------

    def black_scholes_call(self) -> float:
        d1 = (np.log(self.S0 / self.K) + (self.r + 0.5 * self.sigma ** 2) * self.T) / (self.sigma * np.sqrt(self.T))
        d2 = d1 - self.sigma * np.sqrt(self.T)
        return self.S0 * norm.cdf(d1) - self.K * self.discount * norm.cdf(d2)

    def geometric_asian_call(self) -> float:
        """The geometric average of a GBM is lognormal, so this Asian call has an exact price."""
        n = self.steps
        mean = np.log(self.S0) + (self.r - 0.5 * self.sigma ** 2) * self.T * (n + 1) / (2 * n)
        variance = self.sigma ** 2 * self.T * (n + 1) * (2 * n + 1) / (6 * n ** 2)
        d1 = (mean - np.log(self.K) + variance) / np.sqrt(variance)
        d2 = d1 - np.sqrt(variance)
        return self.discount * (np.exp(mean + variance / 2) * norm.cdf(d1) - self.K * norm.cdf(d2))

    # ---------- Simulation ----------

    def simulate_gbm_paths(self) -> np.ndarray:
        """Price paths with shape (simulations, steps + 1). The first column is S0."""
        rng = np.random.default_rng(self.seed)
        dt = self.T / self.steps
        Z = rng.standard_normal((self.simulations, self.steps))
        log_returns = (self.r - 0.5 * self.sigma ** 2) * dt + self.sigma * np.sqrt(dt) * Z
        log_paths = np.column_stack([np.zeros(self.simulations), np.cumsum(log_returns, axis=1)])
        return self.S0 * np.exp(log_paths)

    @staticmethod
    def _mean_and_error(x: np.ndarray) -> tuple:
        return x.mean(), x.std(ddof=1) / np.sqrt(len(x))

    def monte_carlo_call(self, paths: np.ndarray = None) -> tuple:
        """European call: (price, standard error)."""
        paths = self.simulate_gbm_paths() if paths is None else paths
        return self._mean_and_error(self.discount * np.maximum(paths[:, -1] - self.K, 0))

    def monte_carlo_asian_call(self, control_variate: bool = True, paths: np.ndarray = None) -> tuple:
        """Call on the arithmetic average price: (price, standard error).
        There is no closed form, but the geometric Asian call is almost perfectly correlated with it and has one,
        so its known pricing error on the same paths is used to correct the estimate."""
        paths = self.simulate_gbm_paths() if paths is None else paths
        arithmetic = self.discount * np.maximum(paths[:, 1:].mean(axis=1) - self.K, 0)
        if not control_variate:
            return self._mean_and_error(arithmetic)
        geometric = self.discount * np.maximum(np.exp(np.log(paths[:, 1:]).mean(axis=1)) - self.K, 0)
        cov = np.cov(arithmetic, geometric)
        beta = cov[0, 1] / cov[1, 1]
        return self._mean_and_error(arithmetic - beta * (geometric - self.geometric_asian_call()))

    # ---------- C++ versions ----------

    def _parameters(self) -> tuple:
        if not CPP_AVAILABLE:
            raise RuntimeError("C++ module not compiled. Run: python setup.py build_ext --inplace")
        return self.S0, self.K, self.T, self.r, self.sigma

    def monte_carlo_call_cpp(self, threads: int = 1) -> tuple:
        return mc_pricer_cpp.european_call(*self._parameters(), self.simulations, self.steps, self.seed, threads)

    def monte_carlo_asian_call_cpp(self, threads: int = 1) -> tuple:
        return mc_pricer_cpp.asian_call(*self._parameters(), self.geometric_asian_call(), self.simulations,
                                        self.steps, self.seed, threads)


def plot_convergence(engine: MonteCarloPricingEngine, paths: np.ndarray, path: str) -> None:
    """Left: European estimate against Black-Scholes. Right: standard error of the Asian call with and without control."""
    sizes = np.unique(np.logspace(2, np.log10(engine.simulations), 25).astype(int))
    european = np.array([engine.monte_carlo_call(paths[:n]) for n in sizes])
    plain = np.array([engine.monte_carlo_asian_call(False, paths[:n]) for n in sizes])
    control = np.array([engine.monte_carlo_asian_call(True, paths[:n]) for n in sizes])

    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 4.5))
    left.plot(sizes, european[:, 0], label="Monte Carlo")
    left.fill_between(sizes, european[:, 0] - 1.96 * european[:, 1], european[:, 0] + 1.96 * european[:, 1],
                      alpha=0.2, label="95% confidence interval")
    left.axhline(engine.black_scholes_call(), color="black", linestyle="--", label="Black-Scholes")
    left.set_xscale("log")
    left.set_title("European call")
    left.set_ylabel("Price")
    right.loglog(sizes, plain[:, 1], label="Plain Monte Carlo")
    right.loglog(sizes, control[:, 1], label="With control variate")
    right.set_title("Arithmetic Asian call")
    right.set_ylabel("Standard error")
    for ax in (left, right):
        ax.set_xlabel("Number of paths")
        ax.grid(True, alpha=0.3)
        ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.show()


def main() -> None:
    os.makedirs("results", exist_ok=True)
    engine = MonteCarloPricingEngine(S0=100, K=100, T=1, r=0.05, sigma=0.2)
    logging.info(f"Simulating {engine.simulations} paths with {engine.steps} steps...")
    paths = engine.simulate_gbm_paths()

    rows = [
        ("European call", "Black-Scholes", engine.black_scholes_call(), np.nan),
        ("European call", "Monte Carlo", *engine.monte_carlo_call(paths)),
        ("Arithmetic Asian call", "Monte Carlo", *engine.monte_carlo_asian_call(False, paths)),
        ("Arithmetic Asian call", "Monte Carlo + control variate", *engine.monte_carlo_asian_call(True, paths)),
    ]
    if CPP_AVAILABLE:
        rows.insert(2, ("European call", "Monte Carlo, C++", *engine.monte_carlo_call_cpp()))
        rows.append(("Arithmetic Asian call", "Monte Carlo + control variate, C++", *engine.monte_carlo_asian_call_cpp()))
    else:
        logging.warning("C++ module not found, skipping it. Run: python setup.py build_ext --inplace")

    table = pd.DataFrame(rows, columns=["Option", "Method", "Price", "Standard error"])
    print(table.round(4).to_string(index=False))
    table.round(6).to_csv("results/prices.csv", index=False)
    plot_convergence(engine, paths, "results/convergence.png")


if __name__ == "__main__":
    main()
