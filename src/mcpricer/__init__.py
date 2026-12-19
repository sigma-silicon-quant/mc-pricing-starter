"""mcpricer: a Monte Carlo option pricing library.

Any :class:`~mcpricer.models.base.Model` can be priced against any
:class:`~mcpricer.payoffs.base.Payoff` through :class:`~mcpricer.engine.MonteCarloEngine`.
"""

from mcpricer.engine import MonteCarloEngine, PricingResult
from mcpricer.models import GBM, Model
from mcpricer.payoffs import (
    ArithmeticAsianCall,
    CashOrNothingCall,
    EuropeanCall,
    EuropeanPut,
    GeometricAsianCall,
    Payoff,
    UpAndOutCall,
)

__version__ = "0.1.0"

__all__ = [
    "GBM",
    "ArithmeticAsianCall",
    "CashOrNothingCall",
    "EuropeanCall",
    "EuropeanPut",
    "GeometricAsianCall",
    "Model",
    "MonteCarloEngine",
    "Payoff",
    "PricingResult",
    "UpAndOutCall",
]
