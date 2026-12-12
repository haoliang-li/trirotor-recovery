"""Outward-rounded scalar/matrix primitives; mpmath.iv, no float decision gate."""
from mpmath import iv, mp
iv.dps = 80
mp.dps = 85

def scalar(x):
    # Decimal strings are rational decimals; floats denote their exact binary value.
    if isinstance(x, float):
        n, d = x.as_integer_ratio()
        return iv.mpf(n) / d
    if isinstance(x, str) and "/" in x:
        n, d = x.split("/")
        return iv.mpf(int(n)) / int(d)
    return iv.mpf(x)

def lo(x): return mp.make_mpf(x._mpi_[0])
def hi(x): return mp.make_mpf(x._mpi_[1])
def box(x):
    # Serialize bounds outward, rather than rounding their printed digits to nearest.
    from decimal import Decimal, localcontext, ROUND_FLOOR, ROUND_CEILING
    from fractions import Fraction
    out=[]
    for endpoint,rounding in zip(x._mpi_,[ROUND_FLOOR,ROUND_CEILING]):
        sign,man,exponent,_=endpoint
        f=Fraction((-1 if sign else 1)*man)*Fraction(2)**exponent
        with localcontext() as ctx:
            ctx.prec=85;ctx.rounding=rounding
            out.append(str(Decimal(f.numerator)/Decimal(f.denominator)))
    return out
def matrix(a): return iv.matrix([[scalar(x) for x in row] for row in a])

def ldlt(a):
    """Interval LDL^T. Success proves every symmetric matrix in a is SPD."""
    n=a.rows
    l=iv.eye(n); d=[]
    for i in range(n):
        pivot=a[i,i]-sum((l[i,k]**2*d[k] for k in range(i)),iv.mpf(0))
        if lo(pivot)<=0:
            return False, i, pivot
        d.append(pivot)
        for j in range(i+1,n):
            l[j,i]=(a[j,i]-sum((l[j,k]*l[i,k]*d[k] for k in range(i)),iv.mpf(0)))/pivot
    return True, n, min(d,key=lo)

def spectral_upper(a, iterations=100):
    """For symmetric a, certify a strict eigenvalue upper bound by LDL bisection.

    All candidate bounds are binary rationals. Only successful interval LDL results
    shrink the initial Gershgorin upper bound, so numerical uncertainty never yields
    an unjustified norm bound. Intended a=CYC^T is positive semidefinite.
    """
    n=a.rows
    initial=max(hi(a[i,i]+sum((abs(a[i,j]) for j in range(n) if j!=i),iv.mpf(0))) for i in range(n))
    left=mp.mpf(0); right=mp.mpf(initial)+mp.mpf(2)**(-200)
    # Exact mp binary endpoints are explicitly re-enclosed by iv.
    for _ in range(iterations):
        mid=(left+right)/2
        ok,_,_=ldlt(iv.eye(n)*scalar(mid)-a)
        if ok: right=mid
        else: left=mid
    return scalar(right)

def support(c,y):
    a=c*y*c.T
    if a.rows==1: return iv.sqrt(a[0,0])
    return iv.sqrt(spectral_upper(a))

def self_check():
    # Exact rational 2x2 inverse enclosure and SPD/indefinite discriminator.
    from fractions import Fraction
    a=matrix([[2,1],[1,2]])
    if not (ldlt(a)[0]):
        raise ArithmeticError('interval arithmetic self-check failed')
    if not (not ldlt(matrix([[1,2],[2,1]]))[0]):
        raise ArithmeticError('interval arithmetic self-check failed')
    p=iv.inverse(a)
    def rational_endpoint(t):
        sign,man,exponent,_=t
        return Fraction((-1 if sign else 1)*man)*Fraction(2)**exponent
    if not (rational_endpoint(p[0,0]._mpi_[0])<=Fraction(2,3)<=rational_endpoint(p[0,0]._mpi_[1])):
        raise ArithmeticError('interval arithmetic self-check failed')
    b=spectral_upper(a)
    if not (lo(b)>=3 and hi(b)<mp.mpf('3.0000000001')):
        raise ArithmeticError('interval arithmetic self-check failed')
    if not (rational_endpoint(iv.sqrt(2)._mpi_[0])**2 <=2 <=rational_endpoint(iv.sqrt(2)._mpi_[1])**2):
        raise ArithmeticError('interval arithmetic self-check failed')
    return {'facility':'mpmath.iv','decimal_precision':iv.dps,'sqrt_2':box(iv.sqrt(2)),'ldlt_spd':True,'indefinite_rejected':True,'spectral_upper':box(b)}

if __name__=='__main__':
    import json
    print(json.dumps(self_check(),indent=2))
