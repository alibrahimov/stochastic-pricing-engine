# Stochastic Pricing Engine: European and Asian Calls by Monte Carlo
![CI](https://github.com/alibrahimov/stochastic-pricing-engine/actions/workflows/ci.yml/badge.svg)

## Overview
Prices two call options by simulating the underlying price with Geometric Brownian Motion (GBM):
- a **European call**, where Black-Scholes gives the exact answer, so it shows whether the simulation is right;
- an **arithmetic Asian call** (payoff on the average price over the year), which has no closed form, so simulation is actually needed.

The simulation is written twice, in NumPy and in C++ (pybind11), and the two are compared on price, error and speed.

## Method

### Price paths
Under the risk-neutral measure the price follows
$$dS_t = r S_t dt + \sigma S_t dW_t$$
and Ito's Lemma gives the exact solution, which is simulated on a daily grid without discretisation error:
$$S_t = S_0 \exp\left( \left( r - \frac{\sigma^2}{2} \right)t + \sigma W_t \right)$$

### Prices
The price is the discounted average payoff over the simulated paths, reported with its standard error:
$$C = e^{-rT} \mathbb{E}^{\mathbb{Q}}[\max(S_T - K, 0)] \qquad C_{Asian} = e^{-rT} \mathbb{E}^{\mathbb{Q}}\left[\max\left(\frac{1}{n}\sum_{i=1}^{n} S_{t_i} - K, 0\right)\right]$$

### Control variate
The geometric average of a GBM is lognormal, so a call on the geometric average has an exact price. On the same paths it moves almost one to one with the arithmetic Asian call. The simulated geometric price is off by a known amount, and that amount is used to correct the arithmetic price.

## Results
S₀ = 100, K = 100, T = 1 year, r = 5%, σ = 20%, 252 steps, 50,000 paths:

| Option | Method | Price | Standard error |
| :--- | :--- | ---: | ---: |
| European call | Black-Scholes | 10.4506 | – |
| European call | Monte Carlo | 10.4526 | 0.0660 |
| European call | Monte Carlo, C++ | 10.4437 | 0.0660 |
| Arithmetic Asian call | Monte Carlo | 5.7740 | 0.0358 |
| Arithmetic Asian call | Monte Carlo + control variate | 5.7828 | 0.0010 |
| Arithmetic Asian call | Monte Carlo + control variate, C++ | 5.7831 | 0.0010 |

![Convergence](results/convergence.png)

The control variate makes the standard error about 36 times smaller. Plain Monte Carlo would need roughly 1,300 times more paths for the same accuracy, because the error only falls with the square root of the number of paths.

### NumPy vs C++
Best of three runs on a 2-core Linux machine:

| Option | Paths | NumPy | C++, 1 thread | C++, 2 threads |
| :--- | ---: | ---: | ---: | ---: |
| European call | 50,000 | 0.31 s | 0.22 s | 0.11 s |
| European call | 200,000 | 1.25 s | 0.78 s | 0.43 s |
| Arithmetic Asian call | 50,000 | 0.37 s | 0.24 s | 0.15 s |
| Arithmetic Asian call | 200,000 | 1.49 s | 0.96 s | 0.61 s |

On one thread C++ is only about 1.4 to 1.6 times faster, because NumPy already runs its array operations in compiled code and most of the time goes into drawing normal random numbers. The larger gains are the second thread and memory: NumPy keeps every path in memory (about 2 GB for 200,000 paths), while the C++ loop holds one path at a time.

## Tests
`test_pricer.py` checks the simulated prices against Black-Scholes and the exact geometric Asian price (within four standard errors), that discounted prices average back to S₀, that the control variate keeps the price and cuts the error, and that the C++ results match the Python ones. CI compiles the C++ module before running the tests.

## Limitations
- Volatility and the interest rate are constant, so there is no volatility smile.
- Calls only, and no early exercise.

## How to Run
```bash
git clone https://github.com/alibrahimov/stochastic-pricing-engine.git
cd stochastic-pricing-engine
pip install -r requirements.txt
python setup.py build_ext --inplace    # optional: compiles the C++ version (needs a C++ compiler)
python monte_carlo_pricer.py
python benchmark.py                    # speed comparison, needs the C++ version
python -m pytest -q
```
