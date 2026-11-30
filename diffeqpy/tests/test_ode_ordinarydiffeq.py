from math import exp

from diffeqpy import ode
import pytest


def test_ode_preserves_ordinarydiffeq_bindings():
    from juliacall import Main as jl

    legacy_names = jl.seval(
        """
        [String(name) for name in union(names(OrdinaryDiffEq; all = true, imported = true),
             (:ADTypes, :OrdinaryDiffEqCore, :Sequential, :BaseThreads, :PolyesterThreads))
         if Base.isidentifier(name) && !startswith(String(name), "#") &&
            !startswith(String(name), "_") && isdefined(OrdinaryDiffEq, name) &&
            name ∉ (:eval, :include, nameof(OrdinaryDiffEq))]
        """
    )
    same_binding = jl.seval(
        "(facade, name) -> getfield(facade, Symbol(name)) === "
        "getfield(OrdinaryDiffEq, Symbol(name))"
    )

    missing = []
    different = []
    for name in legacy_names:
        if not hasattr(ode, name):
            missing.append(name)
        elif not same_binding(ode, name):
            different.append(name)
    assert not (missing or different), f"Missing bindings {missing}\nDifferent bindings {different}"


def test_ode_adtypes():
    from juliacall import Main as jl

    upstream = jl.OrdinaryDiffEq
    if not jl.isdefined(upstream, jl.Symbol("ADTypes")):
        pytest.skip("OrdinaryDiffEq does not define ADTypes")

    autodiff = ode.ADTypes.AutoFiniteDiff()
    assert jl.isa(autodiff, upstream.ADTypes.AutoFiniteDiff)


def test_ode_ordinarydiffeq_core():
    from juliacall import Main as jl

    upstream = jl.seval("import OrdinaryDiffEq; OrdinaryDiffEq")
    core = ode.OrdinaryDiffEqCore
    assert jl.seval("===")(core, upstream.OrdinaryDiffEqCore)

    controller = core.PIController(0.5, 0.4)
    assert (controller.beta1, controller.beta2) == (0.5, 0.4)


@pytest.fixture(params=("Sequential", "BaseThreads", "PolyesterThreads"))
def threading_option(request):
    from juliacall import Main as jl

    option_name = request.param
    upstream = jl.seval("import OrdinaryDiffEq; OrdinaryDiffEq")
    if not jl.isdefined(upstream, jl.Symbol(option_name)):
        pytest.skip(f"OrdinaryDiffEq does not define {option_name}")
    return option_name, getattr(ode, option_name), getattr(upstream, option_name)


def test_ode_threading_options(threading_option):
    from juliacall import Main as jl

    _, constructor, upstream_constructor = threading_option
    identical = jl.seval("===")
    assert identical(constructor, upstream_constructor)

    algorithm = ode.ExtrapolationMidpointDeuflhard(threading=constructor())
    assert identical(algorithm.threading, upstream_constructor())


def test_ode_threading_solve(threading_option):
    from juliacall import Main as jl

    option_name, constructor, _ = threading_option
    if option_name == "PolyesterThreads" and jl.seval(
        "Base.get_extension(OrdinaryDiffEq.OrdinaryDiffEqCore, :OrdinaryDiffEqCorePolyesterExt)"
    ) is None:
        pytest.skip("The OrdinaryDiffEqCore Polyester extension is not loaded")

    # Keep the RHS in Julia so worker threads can evaluate it directly.
    rhs = jl.seval("(du, u, p, t) -> (du[1] = -u[1]; nothing)")
    problem = ode.ODEProblem(rhs, jl.seval("[1.0]"), (0.0, 1.0))
    algorithm = ode.ExtrapolationMidpointDeuflhard(threading=constructor())
    solution = ode.solve(problem, algorithm, abstol=1e-8, reltol=1e-8)
    assert ode.SciMLBase.successful_retcode(solution)
    assert solution.t[-1] == 1.0
    assert solution.u[-1][0] == pytest.approx(exp(-1), rel=1e-6)


def test_ode_sublibrary_solvers():
    def f(u,p,t):
        return -u

    u0 = 0.5
    tspan = (0., 1.)
    prob = ode.ODEProblem(f, u0, tspan)
    for alg in (ode.RadauIIA5, ode.KenCarp4, ode.Rodas5, ode.Vern7):
        sol = ode.solve(prob, alg())
        assert abs(sol.u[-1] - 0.5 * 2.718281828459045**-1) < 1e-3

    sol = ode.solve(prob, ode.KenCarp4(nlsolve=ode.NLNewton()))
    assert abs(sol.u[-1] - 0.5 * 2.718281828459045**-1) < 1e-3
    sol = ode.solve(prob, ode.Tsit5(), controller=ode.PIController(0.5, 0.4))
    assert abs(sol.u[-1] - 0.5 * 2.718281828459045**-1) < 1e-3


def test_ode_sol_ordinarydiffeq():
    numba = pytest.importorskip('numba')

    def f(u,p,t):
        return -u

    u0 = 0.5
    tspan = (0., 1.)
    prob = ode.ODEProblem(f, u0, tspan)
    sol = ode.solve(prob)
    assert len(sol.t) < 10

    numba_f = numba.jit(f)
    prob = ode.ODEProblem(numba_f, u0, tspan)
    sol2 = ode.solve(prob)
    assert len(sol.t) == len(sol2.t)


def test_lorenz_sol_ordinarydiffeq():
    numba = pytest.importorskip('numba')

    def f(u,p,t):
        x, y, z = u
        sigma, rho, beta = p
        return [sigma * (y - x), x * (rho - z) - y, x * y - beta * z]

    u0 = [1.0,0.0,0.0]
    tspan = (0., 100.)
    p = [10.0,28.0,8/3]
    prob = ode.ODEProblem(f, u0, tspan, p)
    sol = ode.solve(prob)

    def f(du,u,p,t):
        x, y, z = u
        sigma, rho, beta = p
        du[0] = sigma * (y - x)
        du[1] = x * (rho - z) - y
        du[2] = x * y - beta * z

    u0 = [1.0,0.0,0.0]
    tspan = (0., 100.)
    p = [10.0,28.0,2.66]
    prob = ode.ODEProblem(f, u0, tspan, p)
    sol = ode.solve(prob)

    numba_f = numba.jit(f)
    prob = ode.ODEProblem(numba_f, u0, tspan, p)
    sol2 = ode.solve(prob)
    assert len(sol.t) == len(sol2.t)
