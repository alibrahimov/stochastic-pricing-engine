"""Times the NumPy and C++ versions on the same problem. Needs the compiled module."""
import os
import time

import pandas as pd

from monte_carlo_pricer import MonteCarloPricingEngine

REPEATS = 3
THREADS = os.cpu_count()


def best_time(function) -> float:
    times = []
    for _ in range(REPEATS):
        start = time.perf_counter()
        function()
        times.append(time.perf_counter() - start)
    return min(times)


def main() -> None:
    os.makedirs("results", exist_ok=True)
    rows = []
    for simulations in (10_000, 50_000, 200_000):
        engine = MonteCarloPricingEngine(S0=100, K=100, T=1, r=0.05, sigma=0.2, simulations=simulations)
        for option, python, cpp in (
            ("European call", engine.monte_carlo_call, engine.monte_carlo_call_cpp),
            ("Arithmetic Asian call", engine.monte_carlo_asian_call, engine.monte_carlo_asian_call_cpp),
        ):
            numpy_time, single, multi = best_time(python), best_time(cpp), best_time(lambda: cpp(THREADS))
            rows.append({
                "Option": option,
                "Paths": simulations,
                "NumPy (s)": numpy_time,
                "C++, 1 thread (s)": single,
                f"C++, {THREADS} threads (s)": multi,
                "Speed-up, 1 thread": numpy_time / single,
                f"Speed-up, {THREADS} threads": numpy_time / multi,
            })
    table = pd.DataFrame(rows).sort_values(["Option", "Paths"], ascending=[False, True])
    print(table.round(3).to_string(index=False))
    table.round(4).to_csv("results/benchmark.csv", index=False)


if __name__ == "__main__":
    main()
