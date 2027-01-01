"""Continuous-Time Dynamic Contract Theory & Moral Hazard Engine."""

from ._cpp_bridge import CPP_AVAILABLE, LIB_PATH
from .analytical import (
    ds06_first_best_value,
    ds06_security_terms,
    hm_principal_profit_given_beta,
    holmstrom_milgrom_exact,
    sannikov_first_best,
    sannikov_retirement_value,
)
from .solvers import (
    simulate_ds06,
    simulate_sannikov,
    solve_ds06,
    solve_sannikov_1d,
    solve_stoch_vol_2d,
)
from .types import (
    DSParams,
    DSResult,
    HMParams,
    SannikovParams,
    SannikovResult,
    SimSummary,
    StochVolParams,
    StochVolResult,
)

__all__ = [
    "CPP_AVAILABLE",
    "LIB_PATH",
    "HMParams",
    "DSParams",
    "SannikovParams",
    "StochVolParams",
    "DSResult",
    "SannikovResult",
    "StochVolResult",
    "SimSummary",
    "holmstrom_milgrom_exact",
    "hm_principal_profit_given_beta",
    "sannikov_retirement_value",
    "sannikov_first_best",
    "ds06_first_best_value",
    "ds06_security_terms",
    "solve_ds06",
    "solve_sannikov_1d",
    "solve_stoch_vol_2d",
    "simulate_sannikov",
    "simulate_ds06",
]
