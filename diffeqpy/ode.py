import sys
from . import load_julia_packages, _ode_solver_packages

solver_packages = _ode_solver_packages()
load_julia_packages(*solver_packages)
from juliacall import Main
from ._ode_sublibraries import solver_module

ode = Main.seval(
    "module _diffeqpy_ode; using "
    + ", ".join(solver_packages)
    + "; using OrdinaryDiffEqCore: CompositeAlgorithm, AutoSwitch, "
    "IController, PIController, PIDController, "
    "Sequential, BaseThreads, PolyesterThreads"
    + "; using OrdinaryDiffEqNonlinearSolve: NLNewton, NLAnderson, "
    "NLFunctional, NonlinearSolveAlg"
    + "; end; _diffeqpy_ode"
)
sys.modules[__name__] = solver_module(ode)
