"""Expression nodes used by the native replay."""

# Dimensionless multipliers of the 2 deg/s initial yaw-rate scale.
S_LADDER = [0.0, 0.00078125, 0.0018457494805275633, 0.0043606926654307454, 0.010302395164107714, 0.02434001986859712, 0.05750474115647193, 0.13585836303031043, 0.32097344382530646, 0.7583188060207393, 1.7915731741274392]


class Dual:
    """Pair a value with its directional derivative, using TM or float scalars."""
    __slots__ = ('a', 'b')

    def __init__(self, a, b=0.0):
        self.a, self.b = a, b

    @staticmethod
    def lift(o):
        return o if isinstance(o, Dual) else Dual(o, 0.0)

    def __add__(self, o):
        if isinstance(o, np.ndarray):
            return NotImplemented
        o = Dual.lift(o); return Dual(self.a + o.a, self.b + o.b)
    __radd__ = __add__

    def __neg__(self):
        return Dual(-self.a, -self.b)

    def __sub__(self, o):
        if isinstance(o, np.ndarray):
            return NotImplemented
        o = Dual.lift(o); return Dual(self.a - o.a, self.b - o.b)

    def __rsub__(self, o):
        return Dual.lift(o) - self

    def __mul__(self, o):
        if isinstance(o, np.ndarray):
            return NotImplemented
        o = Dual.lift(o); return Dual(self.a * o.a, self.a * o.b + self.b * o.a)
    __rmul__ = __mul__

    def reciprocal(self):
        ia = _f('reciprocal', self.a)
        return Dual(ia, -(ia * ia) * self.b)

    def __truediv__(self, o):
        return self * Dual.lift(o).reciprocal()

    def sin(self):
        return Dual(_f('sin', self.a), _f('cos', self.a) * self.b)

    def cos(self):
        return Dual(_f('cos', self.a), -_f('sin', self.a) * self.b)

    def sqrt(self):
        s = _f('sqrt', self.a)
        return Dual(s, self.b * (0.5 * _f('reciprocal', s)))

    def tan(self):
        t = _f('tan', self.a)
        return Dual(t, self.b * (1.0 + t * t))


def _f(name, a):
    if hasattr(a, name) and not isinstance(a, (float, np.floating)):
        return getattr(a, name)()
    return {'reciprocal': lambda v: 1.0 / v, 'sqrt': np.sqrt, 'sin': np.sin, 'cos': np.cos, 'tan': np.tan}[name](a)


def oarr(lst):
    a = np.empty(len(lst), dtype=object)
    for i, v in enumerate(lst):
        a[i] = v
    return a


def mat(rows):
    M = np.empty((len(rows), len(rows[0])), dtype=object)
    for i, r in enumerate(rows):
        for j, v in enumerate(r):
            M[i, j] = v
    return M


def cross(a, b):
    return vec([a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]])


def dot(a, b):
    s = 0.0
    for i in range(len(a)):
        s = s + a[i] * b[i]
    return s


def mv(M, v):
    out = []
    for i in range(M.shape[0]):
        s = 0.0
        for j in range(M.shape[1]):
            mij = M[i, j]
            if isinstance(mij, (float, np.floating, int)) and mij == 0.0:
                continue
            s = s + mij * v[j]
        out.append(s)
    return vec(out)


def mm(A, B):
    C = np.empty((A.shape[0], B.shape[1]), dtype=object)
    for i in range(A.shape[0]):
        for j in range(B.shape[1]):
            s = 0.0
            for k in range(A.shape[1]):
                s = s + A[i, k] * B[k, j]
            C[i, j] = s
    return C


def t_sin(a): return _f('sin', a)


def t_cos(a): return _f('cos', a)


def t_sqrt(a): return _f('sqrt', a)


def t_tan(a): return _f('tan', a)


def t_rec(a): return _f('reciprocal', a)


def t_Emat(eta):
    sp, cp, st, ct = t_sin(eta[0]), t_cos(eta[0]), t_sin(eta[1]), t_cos(eta[1])
    return mat([[1.0, 0.0, -st], [0.0, cp, sp * ct], [0.0, -sp, cp * ct]])


def t_Einv(eta):
    sp, cp, tt, sc = t_sin(eta[0]), t_cos(eta[0]), t_tan(eta[1]), t_rec(t_cos(eta[1]))
    return mat([[1.0, sp * tt, cp * tt], [0.0, cp, -sp], [0.0, sp * sc, cp * sc]])


def t_Edot(eta, etad):
    sp, cp, st, ct = t_sin(eta[0]), t_cos(eta[0]), t_sin(eta[1]), t_cos(eta[1])
    phd, thd = etad[0], etad[1]
    return mat([[0.0, 0.0, -ct * thd],
                [0.0, -sp * phd, cp * ct * phd - sp * st * thd],
                [0.0, -cp * phd, -sp * ct * phd - cp * st * thd]])


def t_Rzyx(eta):
    sp, cp, st, ct, ss, cs = t_sin(eta[0]), t_cos(eta[0]), t_sin(eta[1]), t_cos(eta[1]), t_sin(eta[2]), t_cos(eta[2])
    Rx = mat([[1.0, 0.0, 0.0], [0.0, cp, -sp], [0.0, sp, cp]])
    Ry = mat([[ct, 0.0, st], [0.0, 1.0, 0.0], [-st, 0.0, ct]])
    Rz = mat([[cs, -ss, 0.0], [ss, cs, 0.0], [0.0, 0.0, 1.0]])
    return mm(Rz, mm(Ry, Rx))


def t_vee(M):
    return vec([M[2, 1], M[0, 2], M[1, 0]])


def dpart(v):
    return v.b if isinstance(v, Dual) else 0.0


class TMLoop:
    """Evaluate the continuous native closed-loop terms in Taylor-model arithmetic."""
    def axis(self, i, beta):
        if i == 2:
            return vec([0.0, 0.0, -1.0])
        a = beta if i == self.ifr else float(self.al[i])
        return vec([t_sin(a), 0.0, -t_cos(a)])

    def tau_col(self, i, beta):
        nb = self.axis(i, beta); h = hubs[i]
        return vec([h[1] * nb[2] - h[2] * nb[1], h[2] * nb[0] - h[0] * nb[2], h[0] * nb[1] - h[1] * nb[0]]) + sgn[i] * k_ * nb

    def hD(self, beta):
        s = vec([0.0, 0.0, 0.0])
        for i in range(3):
            s = s + (-sgn[i] * Jr[i] * self.Omst[i]) * self.axis(i, beta)
        return s

    def dhD(self, beta):
        i = self.ifr
        return (-sgn[i] * Jr[i] * self.Omst[i]) * vec([t_cos(beta), 0.0, t_sin(beta)])

    def hP(self, f, beta):
        s = vec([0.0, 0.0, 0.0])
        for i in range(3):
            s = s + ((-sgn[i] * Jr[i] * Om_h[i] / np.sqrt(f_h[i])) * t_sqrt(f[i])) * self.axis(i, beta)
        return s

    def Bf(self, beta, f):
        s = vec([0.0, 0.0, 0.0])
        for i in range(3):
            s = s + f[i] * self.tau_col(i, beta)
        return s

    def Cff(self, beta, f):
        s = vec([0.0, 0.0, 0.0])
        for i in range(3):
            s = s + f[i] * self.axis(i, beta)
        return s

    def fW(self, eta, beta, etad, b):
        E = t_Emat(eta); om = mv(E, etad)
        z = vec(list(mv(self.Vinv, eta - self.etas)) + [self.sg * (beta - self.bst)])
        zd = vec(list(mv(self.Vinv, etad)) + [self.sg * b])
        zdd = -mv(self.Kp, z) - mv(self.Kd, zd)
        tau_des = mv(J, mv(E, mv(self.V, zdd[:3])) + mv(t_Edot(eta, etad), etad)) \
            + cross(om, mv(J, om) + self.hD(beta)) + self.dhD(beta) * b
        fjr = mv(self.Ninv, mv(self.Mp.T, tau_des) - mv(self.Mp.T, self.tau_col(self.ifr, beta)) * self.fs)
        f = [None] * 3
        f[self.ifr] = self.fs + 0.0 * fjr[0]; f[self.ijam] = fjr[0]; f[2] = fjr[1]
        return vec(f), self.sg * zdd[3], tau_des

    def S_of(self, a):
        w = vec([-a[0], -a[1], g0 - a[2]])
        nw = t_sqrt(dot(w, w))
        u = w * t_rec(nw)
        kk = vec([-u[1], u[0], 0.0])
        c = u[2]; ic = t_rec(1.0 + c)
        S = mat([[c + kk[0] * kk[0] * ic, -kk[2] + kk[0] * kk[1] * ic, kk[1] + kk[0] * kk[2] * ic],
                 [kk[2] + kk[1] * kk[0] * ic, c + kk[1] * kk[1] * ic, -kk[0] + kk[1] * kk[2] * ic],
                 [-kk[1] + kk[2] * kk[0] * ic, kk[0] + kk[2] * kk[1] * ic, c + kk[2] * kk[2] * ic]])
        return S, nw * (1.0 / g0)

    def fdes_core(self, eta, beta, etad, b, a):
        S, s = self.S_of(a)
        f0, vb, _ = self.fW(eta, beta, etad, b)
        z3 = vec([0.0 * beta, 0.0 * beta, 0.0 * beta])
        return f0 + (s - 1.0) * self.fW(eta, beta, z3, 0.0 * beta)[0], vb

    def gdiff(self, eta, beta, etadt, b, dw):
        """f_des(omega_t + dw) - f_des(omega_t), exact: tau_des is quadratic in the Euler rates."""
        E = t_Emat(eta); w = mv(t_Einv(eta), dw); omt = mv(E, etadt)
        Ed_w = t_Edot(eta, w)
        tq = mv(J, -mv(E, mv(self.Kdeta, w)) + mv(Ed_w, etadt) + mv(t_Edot(eta, etadt), w) + mv(Ed_w, w)) \
            + cross(dw, mv(J, omt) + self.hD(beta)) + cross(omt, mv(J, dw)) + cross(dw, mv(J, dw))
        return mv(self.GN, tq)

    def evaluate(self, x):
        z, zd, et, r, v = x[0:4], x[4:8], x[8:11], x[11:14], x[14:17]
        a = (-KP) * r + (-KV) * v
        S, s = self.S_of(a)
        eta = self.etas + mv(self.V, z[:3]); beta = self.bst + self.sg * z[3]
        etadt = mv(self.V, zd[:3]); b = self.sg * zd[3]
        E = t_Emat(eta); Ei = t_Einv(eta)
        omt = mv(E, etadt)
        fWt, vbt, tau_t = self.fW(eta, beta, etadt, b)
        z3 = vec([0.0 * beta, 0.0 * beta, 0.0 * beta])
        fW0 = self.fW(eta, beta, z3, 0.0 * beta)[0]
        f = fWt + (s - 1.0) * fW0 + et
        Dhf = self.hP(f, beta) - self.hD(beta)
        Dh = Dhf
        om = omt - mv(Jinv, Dh)
        Re = t_Rzyx(eta); ReT = Re.T.copy()
        R = mm(S, Re)
        vdot = mv(R, self.Cff(beta, f)) * (1.0 / m) + vec([0.0, 0.0, g0])
        adot = (-KP) * v + (-KV) * vdot
        SD, _ = self.S_of(vec([Dual(a[i], adot[i]) for i in range(3)]))
        S_ = mat([[SD[i, j].a for j in range(3)] for i in range(3)])
        Sd = mat([[SD[i, j].b for j in range(3)] for i in range(3)])
        omS = t_vee(mm(S_.T.copy(), Sd))
        mu = self.fs * dot(self.ell, self.tau_col(self.ifr, beta)) - dot(self.ell, tau_t)
        wS = mv(Ei, mv(ReT, omS)); wH = mv(Ei, mv(Jinv, Dh))
        M = lambda vv: mv(self.Vinv, mv(Ei, vv))
        def row(idx, v3):
            o = np.empty(n, dtype=object)
            for i in range(n):
                o[i] = 0.0
            for j, i in enumerate(idx):
                o[i] = v3[j]
            return o
        zi, zdi, ei, vi = [0, 1, 2], [4, 5, 6], [8, 9, 10], [14, 15, 16]
        out = {}
        out['zS'] = row(zi, -mv(self.Vinv, wS))
        out['zH'] = row(zi, -mv(self.Vinv, wH))
        out['mu'] = row(zdi, M(vec(list(self.ell))) * (mu * (1.0 / self.Jl)))
        out['EdS'] = row(zdi, M(mv(t_Edot(eta, wS), etadt)))
        out['EdH'] = row(zdi, M(mv(t_Edot(eta, wH), etadt)))
        out['s1'] = row(zdi, M(mv(Jinv, (s - 1.0) * self.Bf(beta, fW0))))
        out['Be'] = row(zdi, M(mv(Jinv, self.Bf(beta, et))))
        out['gyH'] = row(zdi, M(mv(Jinv, cross(mv(Jinv, Dh), mv(J, omt) + self.hD(beta)))))
        out['bH'] = row([7], [dot(vec(list(self.kb)), wH)])
        dw = -mv(Jinv, Dh)
        w = mv(Ei, dw)
        etadc = etadt + w
        vbm = vbt - self.sg * dot(vec(list(self.kb)), w)
        g = self.gdiff(eta, beta, etadt, b, dw)
        out['eD'] = row(ei, g * (1.0 / TAU_M))
        omd_m = mv(Jinv, self.Bf(beta, f) - cross(om, mv(J, om) + self.hD(beta)) - self.dhD(beta) * b)
        etad_e = mv(Ei, om - mv(ReT, omS))
        Ed_e = t_Edot(eta, etad_e)
        etaD = vec([Dual(eta[i], etad_e[i]) for i in range(3)])
        betaD = Dual(beta, b); bD = Dual(b, vbm)
        etadtD = vec([Dual(etadt[i], mv(Ei, omd_m - mv(Ed_e, etadt))[i]) for i in range(3)])
        gD = self.gdiff(etaD, betaD, etadtD, bD, dw)
        out['eDD'] = row(ei, vec([dpart(gD[i]) for i in range(3)]))
        dw2 = mv(Ei, mv(Jinv, cross(om, Dhf)))
        fd_w = self.fW(vec([Dual(eta[i], 0.0) for i in range(3)]), Dual(beta, 0.0),
                       vec([Dual(etadt[i], dw2[i]) for i in range(3)]), Dual(b, 0.0))[0]
        out['eW'] = row(ei, vec([dpart(fd_w[i]) for i in range(3)]))
        etadcD = vec([Dual(etadc[i], mv(Ei, omd_m - mv(Ed_e, etadc))[i]) for i in range(3)])
        fdD, _ = self.fdes_core(etaD, betaD, etadcD, bD, vec([Dual(a[i], adot[i]) for i in range(3)]))
        dfm = vec([dpart(fdD[i]) for i in range(3)])
        Zv = mv(Re, self.Cff(beta, f)) - s * vec(list(self.RsCsfs))
        out['dv'] = row(vi, mv(S, Zv) * (1.0 / m))
        fc = (f - et) + g + TAU_M * dfm
        bud = dict(f=f, fc=fc, beta=beta, alc=beta + 2 * TAU_S * b + TAU_S**2 * vbm, b=b, bdot=vbm)
        return out, bud, eta, R[2, 0]
