"""Independent tests of the Meixner-Pollaczek limit and lens compression.

Compute Gram matrices both by recurrence plus quadrature and by integrating
ordinary area moments on the two boundary arcs. Separately test the constant
for a nonsymmetric Schwartz perturbation of four Meixner-Pollaczek weights.
"""
from jv_corner_check import logdet_pos
from jv_angle_check import mp
from math import pi, sin, cos, log, sqrt, exp
import numpy as np
from scipy.special import digamma, loggamma, roots_legendre
from scipy.integrate import quad


def gauss(a,b,step,order):
    panels = int(np.ceil((b-a)/step))
    r = (b-a)/(2*panels)
    v,w = roots_legendre(order)
    return (a+(np.arange(panels)[:,None]*2+1+v)*r).ravel(), np.tile(r*w,panels)


def basis(lam,x,dx,n):
    logw = ((2*lam-1)*log(2)-log(pi)-loggamma(2*lam)
            +2*loggamma(lam+1j*x).real)
    p = np.empty((n,len(x)))
    p[0] = np.sqrt(np.exp(logw)*dx)
    p[1] = 2*x*p[0]/sqrt(2*lam)
    for i in range(1,n-1):
        p[i+1] = (2*x*p[i]-sqrt(i*(i+2*lam-1))*p[i-1])/sqrt((i+1)*(i+2*lam))
    return p


def area(g,n):
    # Positive orientation traverses the upper arc from right to left.
    a, b = g*pi/2, (2-g)*pi/2
    r = g/sin(a)
    t,dt = gauss(-b,b,.2,16)
    z = r*(np.sin(t)+1j*(np.cos(t)+cos(a)))
    dz = dt*r*np.exp(-1j*t)
    z = np.r_[z,np.conj(z)]
    dz = np.r_[-dz,np.conj(dz)]
    j = np.arange(1,n+1)[:,None]
    U = np.sqrt(j)*z**(j-1)
    V = z**j/np.sqrt(j)
    gram = ((U*dz)@V.conj().T)/(2j*pi)
    assert np.max(abs(gram-gram.T.conj())) < 3e-11
    return -logdet_pos(gram.real)


def lens(g):
    x,w = gauss(0,30,.32,16)
    n = 256
    V = basis(1.,x,w,n)
    y = pi*x/g
    Y = V*(np.sinh((g-1)*y)/np.sinh(y))[None,:]*sqrt(2)
    def hard(k):
        return -sum(logdet_pos(np.eye(len(S))-S@S.T) for S in [Y[::2][:((k+1)//2)],Y[1::2][:(k//2)]])
    err = max(abs(area(g,m)-hard(m)) for m in (2,4,6))
    alpha = 2-g
    def gap(k):
        return hard(k)-(alpha+1/alpha-2)/3*log(k)+mp(g)
    print(f'{g:5.2f}  {err:.2e}  {gap(32): .6g}   {gap(256): .6g}')
    assert err < 5.e-8
    assert abs(gap(n))<.005


def test_perturbation(lam):
    # A pair of translated Gaussians of opposite signs.
    x,w = gauss(-9,9,.27,18)
    def h(t):
        return .8*np.exp(-(t-.6)**2)-.35*np.exp(-(t+1.1)**2)
    def integrand(y):
        return (log(2)-digamma(lam+1j*y).real)*h(y)/pi
    def spectral(t):
        return t*exp(-.5*t*t)*(.8**2+.35**2-.56*cos(1.7*t))/(4*pi)
    linear = quad(integrand,-np.inf,np.inf,epsabs=2.e-12)[0]
    quadratic = quad(spectral,0,np.inf,epsabs=2.e-12)[0]
    V = basis(lam,x,w,512)
    def gap(n):
        U = V[:n]
        ld = logdet_pos(np.eye(n)+(U*np.expm1(h(x))[None,:])@U.T)
        return ld-.45*log(n)/sqrt(pi)-linear-quadratic
    print(f'{lam:5.2f}  {linear+quadratic:.10f}  {gap(32): .5g}  {gap(128): .5g}  {gap(512): .5g}')
    assert abs(gap(512))<.002


if __name__=='__main__':
    print('gamma   area gap    n=32 residual   n=256 residual')
    for g in (.4,.5,.83,1.25,1.5,1.65):
        lens(g)
    print('lambda  constant      n=32 gap   n=128 gap   n=512 gap')
    for lam in (.17,.5,1.,2.4):
        test_perturbation(lam)
