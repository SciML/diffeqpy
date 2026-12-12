import subprocess
import sys
from textwrap import dedent

from diffeqpy import ode
from juliacall import Main as jl
import pytest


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


@pytest.mark.parametrize('name', ['Sequential', 'BaseThreads', 'PolyesterThreads'])
def test_ode_threading_options(name):
    assert jl.isa(getattr(ode, name)(), getattr(jl.OrdinaryDiffEqCore, name))


def test_ode_threaded_solve():
    prob = ode.ODEProblem(jl.seval("(u, p, t) -> -u"), 0.5, (0., 1.))
    alg = ode.ExtrapolationMidpointDeuflhard(threading=ode.BaseThreads())
    sol = ode.solve(prob, alg)
    assert sol.retcode == ode.ReturnCode.Success
    assert abs(sol.u[-1] - 0.5 * 2.718281828459045**-1) < 1e-3


def test_ode_keeps_ordinarydiffeq_public_names():
    missing = jl.seval(
        "m -> [n for n in names(OrdinaryDiffEq) if isdefined(OrdinaryDiffEq, n) && "
        "!(isdefined(m, n) && getfield(m, n) === getfield(OrdinaryDiffEq, n))]"
    )(ode)
    assert len(missing) == 0, missing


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


def test_ode_sublibraries_load_on_demand():
    subprocess.run(
        [sys.executable, "-c", dedent("""
            from math import exp
            from diffeqpy import ode
            from juliacall import Main as jl

            v7 = jl.seval("Base.pkgversion(OrdinaryDiffEq).major") == 7
            def loaded(name):
                return jl.seval(f'any(id -> id.name == "{name}", keys(Base.loaded_modules))')

            if v7:
                assert not loaded("OrdinaryDiffEqFIRK")
                assert not loaded("OrdinaryDiffEqExtrapolation")
                assert not jl.isdefined(ode, jl.Symbol("KenCarp4"))

            prob = ode.ODEProblem(lambda u, p, t: -u, 0.5, (0.0, 1.0))

            def check(algorithm):
                sol = ode.solve(prob, algorithm)
                assert sol.retcode == ode.ReturnCode.Success
                assert sol.t[-1] == 1.0
                assert abs(sol.u[-1] - 0.5 * exp(-1)) < 1e-3

            check(ode.Tsit5())
            if v7:
                assert not loaded("OrdinaryDiffEqFIRK")
                assert not loaded("OrdinaryDiffEqExtrapolation")

            check(ode.RadauIIA5())
            assert loaded("OrdinaryDiffEqFIRK")
            if v7:
                assert not loaded("OrdinaryDiffEqExtrapolation")
            check(ode.KenCarp4())
            assert loaded("OrdinaryDiffEqSDIRK")
        """)],
        check=True,
        timeout=3600,
    )
