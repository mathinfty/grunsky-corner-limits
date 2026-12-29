"""One-dimensional formula versus the cutoff difference in logarithmic coordinates.

Requires NumPy and SciPy. In this file the Fourier variable in the
Meixner-Pollaczek formula is dual to x, with spectral density 2x/sinh(pi*x).
The parameter g denotes the exterior angle divided by pi.
"""
from jv_corner_check import logdet_pos
from math import pi, sin, cos, log, log1p, exp, tanh
from scipy.special import digamma, betaln, roots_legendre
from scipy.integrate import quad
import numpy as np


def integral(f):
    return quad(f, 0., np.inf, epsabs=4e-12, epsrel=4e-12, limit=200)[0]


def physical_term(a, g, sign):
    c, s = cos(pi*a/2), sin(pi*a/2)
    corner = (1-a)*log(2)+log(g)
    v0 = (a-1)*log(2) - (log(a) if sign < 0 else 0.)
    def energy(x):
        y = exp(-a*x)
        den = 1+2*sign*c*y+y*y
        v = v0+.5*log(den)-a/2*log1p(exp(-2*x))
        return v*2*y/den
    e = -2*sign*a*s/pi*integral(energy)
    return (a-1)**2*(2/a*corner-2*log(2))+8*(a-1)*v0+4*e


def equipotential(g):
    a = 2-g
    base = 4*log(g*a)+physical_term(a,g,1)+physical_term(g,g,-1)
    rounded = g*(log(2*g)-betaln(1/g,1/g))
    ext = (1-g)*log(2)+log(g)
    base += 4*(g-1)**2/(g*a)*(2*log(a)-ext-rounded)
    return base/12


def mp(g):
    a = 2-g
    def linear(x):
        u = pi*x/g
        r = exp(-(1-abs(g-1))*u)*np.expm1(-2*abs(g-1)*u)/np.expm1(-2*u)
        return log1p(-r*r)*(log(2)-digamma(1+1j*x).real)
    def quadratic(t):
        u, v, w = t*g/(2*a), t/2, t*g/2
        # The polar terms cancel. Keep enough terms for very small t.
        if max(u,v,w)<.005:
            def ct(x):
                return x*(1/3-x*x/45+2*x**4/945)
        else:
            def ct(x):
                return 1/tanh(x)
        return (ct(u)+ct(v)-2*ct(w))**2/t
    return 2/pi*integral(linear)+.25*integral(quadratic)


def angular_difference(g):
    return (-mp(g)-equipotential(g))/2


def operator_shift(g, span, step, order):
    # A single corner. The common left endpoint cancels in the difference.
    count = int(np.ceil(span/step))
    h = span/count
    x, w = roots_legendre(order)
    y = (np.arange(-count, count)[:,None]*h + (1+x[None,:])*h/2).ravel()
    r = np.sqrt(np.tile(w*h/2, 2*count))
    k = -g*sin(pi*g)/(2*pi)*np.outer(r,r)/(np.cosh(g*(y[:,None]-y[None,:]))-cos(pi*g))
    hard = k[:count*order,:]
    filt = np.exp(-np.exp(y))
    smooth = k*filt[:,None]*filt[None,:]
    def ld(m):
        return logdet_pos(np.eye(m.shape[0])-m@m.T)
    return ld(smooth)-ld(hard)


def main():
    print('gamma   lens hard     lens smooth    half-difference    operator     gap')
    for g in (.35,.5,2/3,.93,1.0,1.2,4/3,1.5,1.7,1.85):
        v = angular_difference(g)
        length = max(19.,16./g)
        a = operator_shift(g,length,min(1.3,3.8*(2-g)),12)
        b = operator_shift(g,1.15*length,min(1.2,3.2*(2-g)),14)
        print(f'{g:5.2f}  {-mp(g):13.9f}  {equipotential(g):13.9f}  {v:13.9f}  {b:13.9f}  {v-b:.3g}')
        assert abs(a-b)<5.e-7
        assert abs(v-b)<2.e-7


if __name__ == '__main__':
    main()
