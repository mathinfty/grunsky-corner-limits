"""Independent checks of Sections 6 and 8 using NumPy and SciPy.

The rounded-sector model is tested in both directions of opening.
Its Dirichlet and cross terms are integrated on the boundary by an ODE.
For a regular polygon the closed expression for the smooth energy is
tested against direct Grunsky coefficient recursion and a matrix determinant.
"""
from jv_corner_check import regular_polygon, polygon_data, continuum
from math import pi, log, sin, cosh, tanh, exp
import numpy as np
from scipy.integrate import solve_ivp
from scipy.special import beta


def model(g):
    a, alpha, nu = 1/g, 2-g, g-1
    A = 2/beta(a,a)
    lam = 2*a-1
    # With tan(theta/2)=sinh(v) solve for the bounded quantity
    # Z=(2 sech v)^lambda Im J on the upper arc of the circle.
    def rhs(v, state):
        Z, D, X = state
        sech = 1/cosh(v)
        L = log(2*sech)
        W = exp(lam*L)
        U = .5*log(W*W+Z*Z)
        diffarg = -sech+A*W/(W*W+Z*Z)
        return [A-lam*tanh(v)*Z, 2/pi*U*diffarg, 2/pi*L*diffarg]
    T = 43/min(1,lam)
    sol = solve_ivp(rhs, [0,T], [0,0,0], method='DOP853',
                    rtol=2e-13, atol=1e-14)
    assert sol.success
    zend, D, X = sol.y[:,-1]
    assert abs(zend-A/lam) < 2e-10
    assert abs(D-(lam*log(alpha)+log(2)-log(A/a))) < 2e-10
    assert abs(X-log(alpha)) < 2e-10
    measured = nu*nu*(D+2*X-g/alpha*log(zend))
    predicted = nu*nu*(log(2)+2/(alpha*g)*(2*log(alpha)-g*log(A/a)))
    assert abs(measured-predicted)<1e-8
    print(f'{g:5.2f}   {D: .11f}   {X: .11f}   {predicted: .11f}   {measured-predicted:.2e}')


def polygon(m):
    nu, a, g = 2/m, 1-2/m, 1+2/m
    R = 2**nu*beta(.5,g/2)/(m*sin(pi/m))
    ri = R*m/beta(1/m,a)
    Rg = (2*g/beta(1/g,1/g))**g
    closed = (4*log(ri)+m*nu**2*(
        log(ri*g/(a*m**(2*nu)))/a+2/(a*g)*log(a*a/Rg)-2*log(m)))/12
    diff = continuum(m)[1]
    predicted_hard = closed-diff
    print('regular polygon, sides',m)
    print(f'closed smooth {closed:.11f}, predicted hard {predicted_hard:.11f}')
    print('n    smooth gap      hard gap (inner cut 10n)')
    table, d = regular_polygon(m,1440)
    for n in (24,48,96,144):
        data = polygon_data(m,table,d,n)
        print(f'{n:3d}  {data[3]-closed:.10f}    {data[2]-predicted_hard:.10f}')
    assert abs(data[3]-closed)<.02
    assert abs(data[2]-predicted_hard)<.005


if __name__ == '__main__':
    print('gamma   Dirichlet U      cross L,U          model prediction    ODE gap')
    for g in (.2,.4,.5,.8,.99,1.,1.01,1.3,1.5,1.7,1.85):
        model(g)
    for m in (4,6):
        polygon(m)
