from .. import de
from juliacall import Main as jl
import pytest


def test_ode_sublibrary_solvers():
    def f(u,p,t):
        return -u

    u0 = 0.5
    tspan = (0., 1.)
    prob = de.ODEProblem(f, u0, tspan)
    for alg in (de.RadauIIA5, de.KenCarp4, de.Rodas5, de.Vern7):
        sol = de.solve(prob, alg())
        assert abs(sol.u[-1] - 0.5 * 2.718281828459045**-1) < 1e-3

    sol = de.solve(prob, de.KenCarp4(nlsolve=de.NLNewton()))
    assert abs(sol.u[-1] - 0.5 * 2.718281828459045**-1) < 1e-3
    sol = de.solve(prob, de.Tsit5(), controller=de.PIController(0.5, 0.4))
    assert abs(sol.u[-1] - 0.5 * 2.718281828459045**-1) < 1e-3


@pytest.mark.parametrize('name', ['Sequential', 'BaseThreads', 'PolyesterThreads'])
def test_de_threading_options(name):
    assert jl.isa(getattr(de, name)(), getattr(jl.OrdinaryDiffEqCore, name))


def test_ode_sol():
    numba = pytest.importorskip('numba')

    def f(u,p,t):
        return -u

    u0 = 0.5
    tspan = (0., 1.)
    prob = de.ODEProblem(f, u0, tspan)
    sol = de.solve(prob)
    assert len(sol.t) < 10

    numba_f = numba.jit(f)
    prob = de.ODEProblem(numba_f, u0, tspan)
    sol2 = de.solve(prob)
    assert len(sol.t) == len(sol2.t)


def test_lorenz_sol():
    numba = pytest.importorskip('numba')

    def f(u,p,t):
        x, y, z = u
        sigma, rho, beta = p
        return [sigma * (y - x), x * (rho - z) - y, x * y - beta * z]

    u0 = [1.0,0.0,0.0]
    tspan = (0., 100.)
    p = [10.0,28.0,8/3]
    prob = de.ODEProblem(f, u0, tspan, p)
    sol = de.solve(prob)

    def f(du,u,p,t):
        x, y, z = u
        sigma, rho, beta = p
        du[0] = sigma * (y - x)
        du[1] = x * (rho - z) - y
        du[2] = x * y - beta * z

    u0 = [1.0,0.0,0.0]
    tspan = (0., 100.)
    p = [10.0,28.0,2.66]
    prob = de.ODEProblem(f, u0, tspan, p)
    sol = de.solve(prob)

    numba_f = numba.jit(f)
    prob = de.ODEProblem(numba_f, u0, tspan, p)
    sol2 = de.solve(prob)


def test_issue73():
    class potclass:
        def __init__(self):
            self.f_eval = 0
        def get_negative_grad(self, u, p, t):
            self.f_eval += 1
            return -2*u

    u0 = 0.5
    pot = potclass()
    tspan = (0, 1.0)
    print(pot.get_negative_grad(1, 1, 1))
    prob = de.ODEProblem(pot.get_negative_grad,u0, tspan)
    de.init(prob, de.Tsit5())
