import unittest
from monte_carlo_pricer import MonteCarloPricingEngine

class TestOptionsPricing(unittest.TestCase):
    def test_black_scholes_call(self):
        engine = MonteCarloPricingEngine(
            S0=100.0, K=100.0, T=1.0, r=0.05, sigma=0.2, simulations=100, steps=252
        )
        
        calculated_price = engine.black_scholes_call()
        
        self.assertAlmostEqual(calculated_price, 10.4506, places=3, msg="Black-Scholes math is broken!")

    def test_monte_carlo_converges_to_black_scholes(self):
        engine = MonteCarloPricingEngine(
            S0=100.0, K=100.0, T=1.0, r=0.05, sigma=0.2, simulations=50000, steps=50
        )
        mc_price = engine.monte_carlo_call()
        bs_price = engine.black_scholes_call()
        # 50,000 paths give a standard error of about 0.07, so 0.25 is a safe tolerance
        self.assertLess(abs(mc_price - bs_price), 0.25)

if __name__ == '__main__':
    unittest.main()