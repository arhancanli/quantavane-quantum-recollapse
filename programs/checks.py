# Numerical tests for "Quantum recollapse with probability one in homogeneous Wheeler-DeWitt cosmology with a scalar field as clock".
# Needs Python 3.9 or newer and numpy. Floating-point tests, not proofs. Part 5 uses exact fractions.
# Every part contains controls: false statements that the same test has to reject.
# The last line is "RESULT ALL CHECKS PASSED" only if every check succeeded.
import sys
from fractions import Fraction as Fr
import numpy as np

bad = 0


def check(name, ok, info=""):
    global bad
    bad += not ok
    print("  %-7s %s  %s" % ("ok" if ok else "FAILED", name, info), flush=True)


# ---------------------------------------------------------------------------------------------------------------------
print("Part 1. The commutator in closed form (Lemma 7, Remark 8), Gaussian states, one value of p' at a time")
# PV int e^{-x^2} sin(Kx) coth(pi(x-y)/k) dx = k e^{-y^2} cos(Ky) - (k/2pi) e^{-K^2/4} int r(xi) e^{-(y+xi)^2} dxi,
# r = Fourier transform of sinh((k-K)v/2)/sinh(kv/2). For K = k the last term is absent.
GX, GW = np.polynomial.legendre.leggauss(24)


def gauss(f, a, b, n):
    e = np.linspace(a, b, n + 1)
    m, h = (e[1:] + e[:-1]) / 2, (e[1:] - e[:-1]) / 2
    return float((h[:, None] * GW * f(m[:, None] + h[:, None] * GX)).sum())


def left(K, k, y, n, period=1.0):
    g = lambda x: np.exp(-x * x) * np.sin(K * x)
    return gauss(lambda r: (g(y + r) - g(y - r)) / np.tanh(period * np.pi * r / k), 0.0, 12 + abs(y), n)


def rterm(K, k, y):
    if K == k:
        return 0.0
    if K == 0:
        return k * np.exp(-y * y)
    if K == 2 * k:
        return -k * np.exp(-K * K / 4 - y * y)
    al = (k - K) / k
    r = lambda x: 2 * np.pi / k * np.sin(np.pi * al) / (np.cosh(2 * np.pi * x / k) + np.cos(np.pi * al))
    return k / (2 * np.pi) * np.exp(-K * K / 4) * gauss(lambda x: r(x) * np.exp(-(y + x) ** 2), -14.0, 14.0, 80)


worst, signs = 0.0, True
for k, K, y in [(1, 1, .3), (4, 4, .7), (1.3, 1.3, -1.1), (4, 0, .6), (4, 2, .4), (4, 6, .4), (1, 1.5, .9), (2, 4, .5), (2, .6, 1.2)]:
    right = k * np.exp(-y * y) * np.cos(K * y) - rterm(K, k, y)
    worst = max(worst, abs(left(K, k, y, 40) - right))
    signs = signs and rterm(K, k, y) * (k - K) >= 0
check("nine cases, 0 <= K <= 2k", worst < 1e-12, "largest difference %.1e" % worst)
check("the extra term has the sign of k - K", signs)
d = abs(left(1, 1, .3, 40, 1.1) - np.exp(-.09) * np.cos(.3))
check("control: a wrong period of coth is rejected", d > 1e-2, "difference %.1e" % d)
al, x0 = .37, .8  # Fourier transform of sinh(al v)/sinh(v), used for the sign of R_i
ft = 2 * gauss(lambda v: np.sinh(al * v) / np.sinh(v) * np.cos(x0 * v), 1e-12, 60.0, 200)
ex = np.pi * np.sin(np.pi * al) / (np.cosh(np.pi * x0) + np.cos(np.pi * al))
check("Fourier transform of sinh/sinh", abs(ft - ex) < 1e-11 and ex > 0, "difference %.1e" % abs(ft - ex))

# ---------------------------------------------------------------------------------------------------------------------
print("Part 2. The commutator (Lemma 7) for a smeared multiplier and coupled shapes (|q|^2, W: matrices that do not commute)")
P0, kk = 0.8, 1.3


def sg(p):  # sigma, not normalised
    x = np.asarray(p, float) / P0
    o = np.zeros(x.shape)
    i = abs(x) < 1
    o[i] = np.exp(-1 / (1 - x[i] ** 2))
    return o


def Ffun(p, nr, K):  # principal value as int_0^inf K(r)(sigma(p-r)-sigma(p+r))dr, midpoint rule
    h = (abs(p).max() + P0) / nr
    r = (np.arange(nr) + .5) * h
    Kr = K(r)
    return np.array([h * np.dot(Kr, sg(x - r) - sg(x + r)) for x in p])


coth = lambda r: 1 / np.tanh(np.pi * r / kk)


def hat(C, g, p, kap):  # Fourier transform of e^{kap a}u for u = sum of Gaussians exp(-(a-c)^2/2w^2+iqa) with coefficients C
    z = p + 1j * kap
    G = np.array([w * np.sqrt(2 * np.pi) * np.exp(-1j * (z - q) * c - w * w * (z - q) ** 2 / 2) for c, w, q in g])
    return C @ G


def two_sides(C, g, B, W, ex, n, K=coth):
    dp = 12.0 / n
    p = np.arange(-n, n + 1) * dp
    ip = lambda f, h: (f.conj() * h).sum() * dp / (2 * np.pi)
    u = hat(C, g, p, 0)
    Th = p ** 2 * u - B @ u - W @ hat(C, g, p, kk)
    for kj, cj in ex:
        Th = Th - cj * hat(C, g, p, kj)
    F, s = Ffun(p, 2 * n, K), sg(p)
    lhs = (1j * (ip(Th, F * u) - ip(F * u, Th))).real
    main = -2 * kk * (ip(s * u, B @ u) - ip(s * u, p ** 2 * u) + ip(s * u, Th)).real
    t = np.arange(-n, n + 1) * P0 / n
    R = 0.0
    for kj, cj in ex:
        be, al = kk / 2, (kk - kj) / 2
        th = np.pi * al / be
        if abs(abs(al) - be) < 1e-12:
            m = np.sign(al) * 2 * np.pi * s
        else:
            m = np.array([(sg(t) * (np.pi / be) * np.sin(th) / (np.cosh(np.pi * (x - t) / be) + np.cos(th))).sum() * P0 / n for x in p])
        R += kk / np.pi * cj * ((abs(hat(C, g, p, kj / 2)) ** 2).sum(0) * m).sum() * dp / (2 * np.pi)
    return lhs, main - R, R


one = np.ones((1, 1))
rng = np.random.default_rng(5)
rm = lambda m: rng.normal(size=(m, m)) + 1j * rng.normal(size=(m, m))
X = rm(3)
B3 = X @ X.conj().T
Y = rm(3)
W3 = Y + Y.conj().T
g1, g2, g3 = [(0., 1., 0.)], [(.3, 1., .5)], [(-1., 1.4, .2), (.8, 1.1, -.6), (0., .9, .4)]
zero = 0 * one
cases = [("U = e^{ka}", one, g1, zero, one, []), ("U = -e^{ka}", one, g2, zero, -one, []),
         ("U = -e^{ka}+2e^{ka/2}", one, g2, zero, -one, [(.5 * kk, 2.)]),
         ("U = e^{ka}-e^{3ka/2}", one, g2, zero, one, [(1.5 * kk, -1.)]),
         ("U = e^{ka}+1-e^{2ka}/2", one, g2, zero, one, [(0., 1.), (2 * kk, -.5)]),
         ("three shapes", rm(3), g3, B3, W3, []), ("three shapes and .7e^{.4ka}", rm(3), g3, B3, W3, [(.4 * kk, .7)])]
errs = []
for name, C, g, B, W, ex in cases:
    e = []
    for n in (240, 480, 960):
        l, r, R = two_sides(C, g, B, W, ex, n)
        e.append(abs(l - r) / abs(r))
    errs.append(e)
    check(name, e[2] < 1e-8 and e[2] < e[0], "relative difference %.1e %.1e %.1e, sum of R_i %.4f" % (*e, R))
    if ex:
        check("  the R_i are not negative", R > 0)
for nm, K in (("tanh in place of coth", lambda r: np.tanh(np.pi * r / kk)), ("coth with twice the period", lambda r: 1 / np.tanh(np.pi * r / (2 * kk)))):
    v = [(lambda q: abs(q[0] - q[1]) / abs(q[1]))(two_sides(*cases[i][1:], 240, K)) for i in (0, 1, 5)]
    check("control: %s is rejected" % nm, min(v) > .1, "smallest relative difference %.2f" % min(v))
v = [(lambda q: abs(q[0] - q[1] - q[2]) / abs(q[1]))(two_sides(*cases[i][1:], 240)) for i in (2, 3)]
check("control: leaving out R_i is rejected", min(v) > .1, "smallest relative difference %.2f" % min(v))

# ---------------------------------------------------------------------------------------------------------------------
print("Part 3. Theorem 2 as a bound on a reflection amplitude: |R| <= exp(-2 pi sqrt(E)/k), from large to large volume")
# Shape space replaced by 2 or 3 points: Theta = p^2 - B + e^{ka}T, B >= 0, T >= 0 with a kernel (one channel stays open).
# At one energy Q_+ and Q_- project on one vector each, and |R| is the modulus of their scalar product.


def cheb(N):
    x = np.cos(np.pi * np.arange(N + 1) / N)
    c = np.hstack([2, np.ones(N - 1), 2]) * (-1) ** np.arange(N + 1)
    dX = np.subtract.outer(x, x)
    D = np.outer(c, 1 / c) / (dX + np.eye(N + 1))
    return D - np.diag(D.sum(1)), x


def refl(E, B, T, k, N, lo=-26., extra=None, z=11.):
    m, aR, aL = len(B), z / k, lo / k
    D, x = cheb(N)
    a = (aR - aL) / 2 * (x + 1) + aL
    D = D * 2 / (aR - aL)
    n = N + 1
    A = np.kron(np.eye(m), D @ D).astype(complex)
    for i in range(m):
        for j in range(m):
            v = (E * (i == j) + B[i, j]) - np.exp(k * a) * T[i, j]
            if extra is not None and i == j == m - 1:
                v = v - extra(a)
            A[i * n + np.arange(n), j * n + np.arange(n)] += v
    b = np.zeros(m * n, complex)
    be, O = np.linalg.eigh(B)
    S = O @ np.diag(1j * np.sqrt(E + be)) @ O.T
    for i in range(m):  # small volume: only waves that move to smaller volume
        r = i * n + N
        A[r] = 0
        A[r, i * n:(i + 1) * n] = D[N]
        for j in range(m):
            A[r, j * n + N] += S[i, j]
    P = np.sqrt(E + B[-1, -1])  # large volume: closed channels follow the open one, open channel: f_- + R f_+
    ez, t, b12 = np.exp(k * aR), np.diag(T)[:-1], B[-1, :-1]
    cp = -(b12 ** 2 / t).sum() / ez / (k * k - 2j * P * k)
    cm = np.conj(cp)
    for i in range(m - 1):
        r = i * n
        A[r] = 0
        A[r, r] = 1
        A[r, (m - 1) * n] = -B[i, -1] / (t[i] * ez)
    r = (m - 1) * n
    fp, fm = np.exp(1j * P * aR) * (1 + cp), np.exp(-1j * P * aR) * (1 + cm)
    dfp, dfm = np.exp(1j * P * aR) * (1j * P * (1 + cp) - k * cp), np.exp(-1j * P * aR) * (-1j * P * (1 + cm) - k * cm)
    A[r] = 0
    A[r, r:r + n] = D[0] * fp
    A[r, r] -= dfp
    b[r] = dfm * fp - fm * dfp
    s = np.linalg.solve(A, b).reshape(m, n)
    R = (s[-1, 0] - fm) / fp
    v = O.T @ s[:, N]
    return abs(R), abs(R) ** 2 + (np.sqrt(E + be) * abs(v) ** 2).sum() / P - 1


def rot(th, b0, b1):
    O = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    return O @ np.diag([b0, b1]) @ O.T


T2 = np.diag([1., 0.])
c3 = [refl(.09, rot(.8, 0, 1.), T2, 1., N)[0] for N in (240, 340)]
check("the solver has converged", abs(c3[0] - c3[1]) < 1e-9, "|R| = %.10f, %.10f" % tuple(c3))
ratio, flux, worstE = 0., 0., 0.
for E in (.0025, .01, .04, .09, .16, .25, .5):
    for th in (.2, .5, .8, 1.1, 1.4):
        for b1 in (.1, .5, 2., 8.):
            R, un = refl(E, rot(th, 0., b1), T2, 1., 240)
            q = R / np.exp(-2 * np.pi * np.sqrt(E))
            ratio, worstE, flux = max(ratio, q), E if q > ratio else worstE, max(flux, abs(un))
check("140 cases with two channels", ratio <= 1 and flux < 1e-6, "largest |R|/bound %.3f, flux error %.1e" % (ratio, flux))
rng = np.random.default_rng(3)
ratio = flux = 0.
for t in range(25):
    G = rng.normal(size=(3, 3))
    B = G @ G.T * rng.uniform(.1, 2)
    B -= np.eye(3) * np.linalg.eigvalsh(B)[0]
    E = rng.uniform(.01, .3)
    R, un = refl(E, B, np.diag([rng.uniform(.2, 3), rng.uniform(.2, 3), 0]), 1., 200)
    ratio, flux = max(ratio, R / np.exp(-2 * np.pi * np.sqrt(E))), max(flux, abs(un))
check("25 random cases with three channels", ratio <= 1 and flux < 1e-6, "largest |R|/bound %.3f, flux error %.1e" % (ratio, flux))
R, un = refl(.25, rot(.8, 0, 1.), T2, 1., 340, extra=lambda a: 1.5 / np.cosh(a) ** 2)
check("control: a barrier outside the class (S) breaks the bound", R > np.exp(-np.pi) and abs(un) < 1e-6, "|R| = %.3f, bound %.3f" % (R, np.exp(-np.pi)))

# ---------------------------------------------------------------------------------------------------------------------
print("Part 4. Evolution of a closed universe with two coupled shapes, Theta = p^2 - B + e^{ka}T, T > 0")
Z = sg(np.arange(-4000, 4001) * P0 / 4000).sum() * P0 / 4000
xg = np.linspace(0, 6, 1201)
fx = Ffun(xg, 3000, coth) / Z
supF = fx.max()
check("F has the sign of p, F >= 1 for p >= P0", fx[1:].min() > 0 and fx[xg >= P0].min() > 1 - 1e-6, "sup F = %.4f" % supF)
rng = np.random.default_rng(1)
T = rng.normal(size=(2, 2))
T = T @ T.T + .3 * np.eye(2)
B2 = np.diag([0., 1.])
N2, La, Lb = 800, -90., 5.
hh = (Lb - La) / (N2 + 1)
grid = La + hh * np.arange(1, N2 + 1)
nn = np.arange(1, N2 + 1)
S = np.sqrt(2 / (N2 + 1)) * np.sin(np.pi * np.outer(nn, nn) / (N2 + 1))
H = np.kron((S * (np.pi * nn / (Lb - La)) ** 2) @ S, np.eye(2)) - np.kron(np.eye(N2), B2) + np.kron(np.diag(np.exp(kk * grid)), T)
en, V = np.linalg.eigh(H)
start = np.kron(np.exp(-((grid + 12) / 3) ** 2 + 1.5j * grid), np.array([1, .6]))
pq = 2 * np.pi * np.fft.fftfreq(2 * N2, hh)
Fq = np.sign(pq) * np.interp(abs(pq), xg, fx)
root = np.sqrt(np.maximum(en, 0))
for lo, hi, span in ((1.5, 3.5, 48.), (2.0, 2.6, 24.)):
    c = V.T @ start
    c = c * ((en > lo) & (en < hi))
    c /= np.linalg.norm(c)
    ph, Fs, big = np.arange(-span, span + .1, .5), [], []
    for f in ph:
        ps = (V @ (c * np.exp(-1j * f * root))).reshape(N2, 2)
        wt = (abs(np.fft.fft(np.vstack([ps, 0 * ps]), axis=0)) ** 2).sum(1)
        Fs.append(wt @ Fq / wt.sum())
        big.append((abs(ps) ** 2).sum(1)[grid > -12].sum())
    Fs = np.array(Fs)
    rise = (Fs - np.minimum.accumulate(Fs)).max()
    E, de = (lo + hi) / 2, (hi - lo) / 2
    et = E - P0 ** 2
    bound = supF * de ** 2 / (2 * et * (et - de)) * np.sqrt((E + de) / (E - de))
    check("p_phi^2 in (%.1f, %.1f): <F> rises by less than (5.6) allows" % (lo, hi), rise <= bound, "rise %.1e, bound %.3f" % (rise, bound))
    check("  and falls from the past to the future", Fs[0] > .5 and Fs[-1] < -.5, "<F> from %.3f to %.3f" % (Fs[0], Fs[-1]))
    if span > 40:
        check("  P(a > -12) is small at both ends", max(big[0], big[-1]) < .12 and max(big) > .8,
              "%.3f at phi = %.0f, at most %.3f, %.3f at phi = %.0f" % (big[0], -span, max(big), big[-1], span))
        check("  control: with the sign of F reversed the test fails", (-Fs - np.minimum.accumulate(-Fs)).max() > bound)

# ---------------------------------------------------------------------------------------------------------------------
print("Part 5. Exact linear algebra of Sections 7 and 8 (fractions)")


def ip(v, w, d):
    return sum(v) * sum(w) / Fr(d - 1) - sum(x * y for x, y in zip(v, w))


def torus(dims, dT):  # curved factors of dimensions dims and a flat torus of dimension dT
    d, D0 = sum(dims) + dT, sum(dims)
    sig = [Fr(1)] * d
    e, pos = [], 0
    for n in dims:
        e.append([Fr(1, n) if pos <= i < pos + n else Fr(0) for i in range(d)])
        pos += n
    w = [[2 * s - 2 * x for s, x in zip(sig, ej)] for ej in e]
    L = [sum(Fr(n, D0) * wj[i] for n, wj in zip(dims, w)) for i in range(d)]
    k2 = Fr(4 * (D0 - 1), D0)
    ok = all(ip(wj, sig, d) == 2 and ip(wj, L, d) == k2 for wj in w) and ip(L, L, d) == k2 and ip(sig, sig, d) == Fr(d, d - 1)
    mu1sq, mu2sq = 4 / k2, 4 / k2 - Fr(d, d - 1)
    return ok and mu2sq >= 0 and (mu2sq == 0) == (dT == 0) and mu1sq == ip(L, sig, d) ** 2 / k2


check("products with a torus, equations (8.3) and (8.4)", all(torus(*q) for q in (((2,), 1), ((3,), 0), ((2, 2), 0), ((2, 3), 2), ((2, 2, 5), 1), ((4, 3), 3))))
l = [(1, 0), (0, 1), (-1, -1)]  # l_1, l_2, l_3 in terms of l_1, l_2
nine = [(4, -8 * x, -8 * y) for x, y in l] + [(4, 4 * x, 4 * y) for x, y in l]
check("type IX: six different exponents, the mean of the first three is 4 alpha", len(set(nine)) == 6 and tuple(Fr(sum(v), 3) for v in zip(*nine[:3])) == (4, 0, 0))
check("control: two equal exponents are noticed", len(set(nine + [(4, 4, 0)])) == 6)

print("RESULT ALL CHECKS PASSED" if bad == 0 else "RESULT %d CHECKS FAILED" % bad)
sys.exit(bad != 0)
