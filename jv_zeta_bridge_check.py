"""Check the determinant constant against exactly solvable spectra.

Requires mpmath. Unit sectors and the disk use (3.4)-(3.5) of
Aldana, Kirsten and Rowlett, arXiv:2010.02776. For the square and
equilateral triangle the left side comes independently from their
Dirichlet spectra. Each polygon has exterior logarithmic capacity one.
"""
import mpmath as mp

mp.mp.dps = 55
pi, zeta, log = mp.pi, mp.zeta, mp.log


def dz(s,x=1):
    if s == 0:
        return mp.loggamma(x)-log(2*pi)/2
    return zeta(s,x,derivative=1)


def sector_derivative(p,q):
    a = mp.mpf(p)/q
    # Decompose the Barnes double zeta into finitely many Hurwitz zetas.
    barnes = mp.mpf(0)
    for i in range(p):
        for j in range(q):
            x = mp.mpf(1+i)/p+mp.mpf(j)/q
            barnes += (dz(-1,x)+(1-x)*dz(0,x)
                       -log(p)*(zeta(-1,x)+(1-x)*zeta(0,x)))
    return (barnes+log(a/2)*(a+1/a)/12+log(a)/4
            +log(2*pi)/2+5*a/24)


def spectral_derivative(m,L):
    # Gaussian quadrant, respectively Eisenstein sextant, excluding axes.
    # With q=m and r=L/pi or 3L/(4pi), the spectral zeta equals
    # r^{2s} [Z(s) q^{-s} (Z(s,1/q)-Z(s,1-1/q))-Z(2s)].
    # Differentiate explicitly via the Hurwitz derivative at zero.
    x=mp.mpf(1)/m
    r=L/pi if m == 4 else 3*L/(4*pi)
    value=1-2*x
    deriv=dz(0,x)-dz(0,1-x)-log(m)*value
    return 2*x*log(r)+dz(0)*(value-2)-deriv/2


def check(m):
    a=1-mp.mpf(2)/m
    g,nu=2-a,1-a
    cap_radius=2**nu*mp.beta(mp.mpf(1)/2,g/2)/(m*mp.sin(pi/m))
    L=2*cap_radius*mp.sin(pi/m)
    conformal_radius=m*cap_radius/mp.beta(mp.mpf(1)/m,a)
    B=conformal_radius*m**(-nu)/a
    E=m*nu**2*(log(B)/a-log(m))
    dS1=sector_derivative(1,1)
    disk=2*dS1-log(2*pi)/2
    dS=sector_derivative(1,round(1/a))
    K=-5*log(a)+12*(dS-dS1)
    rhs=E+4*log(conformal_radius)+m*K
    lhs=12*(spectral_derivative(m,L)-disk)
    print("sides",m)
    print("spectral",mp.nstr(lhs,44))
    print("formula ",mp.nstr(rhs,44))
    print("gap     ",mp.nstr(rhs-lhs,6))
    assert abs(rhs-lhs)<mp.mpf("1e-45")


if __name__=='__main__':
    check(4)
    check(3)
