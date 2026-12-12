import sys
from . import load_julia_packages, _declared_julia_packages
solver_packages = _declared_julia_packages()
load_julia_packages(*solver_packages)
from juliacall import Main
from ._ode_sublibraries import solver_module

# `using` alone does not bind names that are public but not exported.
de = Main.seval(
    "module _diffeqpy_de; using "
    + ", ".join(solver_packages)
    + "; using OrdinaryDiffEqCore: CompositeAlgorithm, "
    "IController, PIController, PIDController, "
    "Sequential, BaseThreads, PolyesterThreads"
    + "; using OrdinaryDiffEqNonlinearSolve: NLNewton, NLAnderson, "
    "NLFunctional, NonlinearSolveAlg"
    + "; using StochasticDiffEq: AutoSwitch"
    + "; end; _diffeqpy_de"
)
de.seval("jit(x) = typeof(x).name.wrapper(ModelingToolkit.complete(ModelingToolkit.modelingtoolkitize(x); split = false), [], x.tspan)") # kinda hackey
de.seval("""
                      function jit(x)
                          prob = typeof(x).name.wrapper(ModelingToolkit.complete(ModelingToolkit.modelingtoolkitize(x); split = false), [], Float32.(x.tspan))
                          ModelingToolkit.remake(prob; u0 = Float32.(prob.u0), p = Float32.(prob.p))
                      end
                      """) # kinda hackey
sys.modules[__name__] = solver_module(de)
