// Monte Carlo prices of European and arithmetic Asian calls under geometric Brownian motion.
// Same algorithm as monte_carlo_pricer.py, but one path at a time, so memory use does not grow with the paths.
#include <pybind11/pybind11.h>

#include <algorithm>
#include <cmath>
#include <random>
#include <thread>
#include <utility>
#include <vector>

namespace py = pybind11;

struct Sums {
    double y = 0, yy = 0, x = 0, xx = 0, xy = 0;   // y: payoff, x: control variate
};

struct Option {
    double S0, K, T, r, sigma;
    int steps;
};

static void run_paths(const Option& o, bool asian, long paths, unsigned seed, Sums& out) {
    std::mt19937_64 generator(seed);
    std::normal_distribution<double> normal(0.0, 1.0);
    const double dt = o.T / o.steps;
    const double drift = (o.r - 0.5 * o.sigma * o.sigma) * dt;
    const double vol = o.sigma * std::sqrt(dt);
    Sums s;

    for (long i = 0; i < paths; ++i) {
        double log_s = 0.0, sum_s = 0.0, sum_log = 0.0;
        for (int j = 0; j < o.steps; ++j) {
            log_s += drift + vol * normal(generator);
            if (asian) {
                sum_s += std::exp(log_s);
                sum_log += log_s;
            }
        }
        double y, x = 0.0;
        if (asian) {
            y = std::max(o.S0 * sum_s / o.steps - o.K, 0.0);
            x = std::max(o.S0 * std::exp(sum_log / o.steps) - o.K, 0.0);
        } else {
            y = std::max(o.S0 * std::exp(log_s) - o.K, 0.0);
        }
        s.y += y; s.yy += y * y; s.x += x; s.xx += x * x; s.xy += x * y;
    }
    out = s;
}

static Sums simulate(const Option& o, bool asian, long paths, unsigned seed, int threads) {
    std::vector<Sums> parts(threads);
    std::vector<std::thread> pool;
    for (int t = 0; t < threads; ++t) {
        const long share = paths / threads + (t < paths % threads ? 1 : 0);
        pool.emplace_back(run_paths, std::cref(o), asian, share, seed + t, std::ref(parts[t]));
    }
    for (auto& t : pool) t.join();

    Sums total;
    for (const auto& p : parts) {
        total.y += p.y; total.yy += p.yy; total.x += p.x; total.xx += p.xx; total.xy += p.xy;
    }
    return total;
}

// Both functions return (price, standard error).
std::pair<double, double> european_call(double S0, double K, double T, double r, double sigma,
                                        long simulations, int steps, unsigned seed, int threads) {
    const Sums s = simulate({S0, K, T, r, sigma, steps}, false, simulations, seed, threads);
    const double n = static_cast<double>(simulations), discount = std::exp(-r * T);
    const double mean = s.y / n, variance = (s.yy / n - mean * mean) * n / (n - 1);
    return {discount * mean, discount * std::sqrt(variance / n)};
}

// geometric_price is the closed-form price of the geometric Asian call, used as the control variate.
std::pair<double, double> asian_call(double S0, double K, double T, double r, double sigma, double geometric_price,
                                     long simulations, int steps, unsigned seed, int threads) {
    const Sums s = simulate({S0, K, T, r, sigma, steps}, true, simulations, seed, threads);
    const double n = static_cast<double>(simulations), discount = std::exp(-r * T);
    const double my = s.y / n, mx = s.x / n;
    const double vy = s.yy / n - my * my, vx = s.xx / n - mx * mx, cov = s.xy / n - mx * my;
    const double beta = cov / vx;
    const double residual = std::max(vy - beta * cov, 0.0) * n / (n - 2);
    return {discount * my - beta * (discount * mx - geometric_price), discount * std::sqrt(residual / n)};
}

PYBIND11_MODULE(mc_pricer_cpp, m) {
    m.doc() = "Monte Carlo option prices under geometric Brownian motion";
    m.def("european_call", &european_call, py::arg("S0"), py::arg("K"), py::arg("T"), py::arg("r"), py::arg("sigma"),
          py::arg("simulations"), py::arg("steps"), py::arg("seed") = 42, py::arg("threads") = 1,
          py::call_guard<py::gil_scoped_release>());
    m.def("asian_call", &asian_call, py::arg("S0"), py::arg("K"), py::arg("T"), py::arg("r"), py::arg("sigma"),
          py::arg("geometric_price"), py::arg("simulations"), py::arg("steps"), py::arg("seed") = 42,
          py::arg("threads") = 1, py::call_guard<py::gil_scoped_release>());
}
