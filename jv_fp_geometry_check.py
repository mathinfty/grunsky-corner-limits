"""Independent check of the Section 7 formula on exterior equipotentials.

Run with Python 3, NumPy and SciPy. For a regular m-gon of capacity 1
the exterior derivative is (1-z^{-m})^{2/m}. Both interior and exterior
arclength parameters are incomplete beta functions. FFTs of the two
boundary traces give the ordinary Dirichlet integral in the formula.
The comparison uses exact Taylor recursions for the Grunsky matrix.
"""
from jv_corner_check import regular_polygon, polygon_data
import numpy as np
from scipy.special import beta, betainc, betaincinv


def geometric(m, count):
    alpha, gamma = 1-2/m, 1+2/m
    q = 1/gamma-1
    # Exterior corner expansion and circumradius of the physical polygon.
    A = m**(2/m)/gamma
    R = 2**(2/m)*beta(.5, gamma/2)/(m*np.sin(np.pi/m))
    # The product of distances to all the other vertices is m R^{m-1}.
    others = np.log(m)+(m-1)*np.log(R)
    Rgamma = (2*gamma/beta(1/gamma, 1/gamma))**gamma
    # Midpoints of an evenly spaced mesh on the sector of length 2pi/m.
    # By reflection, only its first half needs to be evaluated.
    x = np.sin((np.arange(count//2)+.5)*np.pi/(2*count))**2
    edge = np.expm1(2j*np.pi/m)
    ordinary = 0.
    for angle in (alpha, gamma):
        # u is fractional arclength toward the next corner.
        u = betainc(angle/2, angle/2, x)
        xe = betaincinv(gamma/2, gamma/2, u) if angle == alpha else x
        # |1-z^{-m}|=4 sqrt(xe(1-xe)), w=R(1+u*edge).
        logder = 2/m*(np.log(4)+.5*np.log(xe*(1-xe)))
        prod = m*np.log(R)+np.log(abs(np.expm1(m*np.log1p(u*edge))))
        H = -logder-q*prod
        vals = np.r_[H,H[::-1]]
        fourier = np.fft.rfft(vals)/count
        if angle == gamma:
            assert abs(fourier[0]) < 2e-8
        ordinary += 2*m*np.dot(np.arange(fourier.size), abs(fourier)**2)
    local = m*(2*q*np.log(gamma)+(1/gamma**2-1)*np.log(A)-q*q*np.log(Rgamma))
    interactions = m*q*q*others
    return np.asarray([ordinary, local, interactions, ordinary+local+interactions])


def main():
    for m in (4,6):
        print('regular polygon, sides',m)
        print('mesh    ordinary     local   interactions    predicted constant')
        for count in (2**12,2**15,2**18):
            ans = geometric(m,count)
            print(f'{count:6d}', ' '.join(f'{x:.10f}' for x in ans))
        table, d = regular_polygon(m,1440)
        print('n      finite FP constant     gap')
        for n in (24,48,96,144):
            fp = polygon_data(m,table,d,n)[-1]
            print(f'{n:3d}    {fp:.10f}    {fp-ans[-1]:.10f}')
        assert 0 < fp-ans[-1] < .01


if __name__ == '__main__':
    main()
