"""Binary64 endpoint arithmetic; each elementary operation expands by nextafter.
Dot products use explicit sequential sums, never a BLAS reduction. Transcendentals
use mpmath.iv. Numerical eigensystems propose bases; interval Gram bounds verify.
"""
import numpy as np
from mpmath import iv, mp
iv.dps=80
DOWN=-np.inf; UP=np.inf

def dn(x): return np.nextafter(x,DOWN)
def up(x): return np.nextafter(x,UP)
class I:
    __array_priority__=2000
    def __init__(self,l,u=None):
        self.l=np.asarray(l,dtype=float);self.u=self.l.copy() if u is None else np.asarray(u,dtype=float)
        if not np.all(np.isfinite(self.l) & np.isfinite(self.u) & (self.l <= self.u)):
            raise ArithmeticError('reversed or non-finite interval endpoints')
    @property
    def shape(self): return self.l.shape
    @property
    def T(self): return I(self.l.T,self.u.T)
    def reshape(self,*s): return I(self.l.reshape(*s),self.u.reshape(*s))
    def transpose(self,*p): return I(self.l.transpose(*p),self.u.transpose(*p))
    def __getitem__(self,k):return I(self.l[k],self.u[k])
    def __setitem__(self,k,v):
        v=asI(v);self.l[k]=v.l;self.u[k]=v.u
    def zero(self): return np.all(self.l==0) and np.all(self.u==0)
    def __neg__(self):return I(-self.u,-self.l)
    def __add__(self,b):
        if not isinstance(b,(I,int,float,np.number,np.ndarray)):return NotImplemented
        b=asI(b)
        if self.zero():return b
        if b.zero():return self
        return I(dn(self.l+b.l),up(self.u+b.u))
    __radd__=__add__
    def __sub__(self,b):return self+-asI(b)
    def __rsub__(self,b):return asI(b)+-self
    def __mul__(self,b):
        if not isinstance(b,(I,int,float,np.number,np.ndarray)):return NotImplemented
        b=asI(b)
        if self.zero() or b.zero():return I(np.zeros(np.broadcast_shapes(self.shape,b.shape)))
        p=np.array([self.l*b.l,self.l*b.u,self.u*b.l,self.u*b.u])
        return I(dn(p.min(axis=0)),up(p.max(axis=0)))
    __rmul__=__mul__
    def reciprocal(self):
        if not (np.all((self.l>0)|(self.u<0))):
            raise ArithmeticError('division domain crosses zero')
        return I(dn(1/self.u),up(1/self.l))
    def __truediv__(self,b):return self*asI(b).reciprocal()
    def __rtruediv__(self,b):return asI(b)*self.reciprocal()
    def __pow__(self,k):
        if k==2:
            low=np.where((self.l<=0)&(self.u>=0),0,np.minimum(self.l*self.l,self.u*self.u))
            high=np.maximum(self.l*self.l,self.u*self.u)
            # A rounded zero product may represent a positive exact square.
            # Preserve a zero upper endpoint only for an exactly-zero input.
            exact_zero=(self.l==0)&(self.u==0)
            return I(np.where(low==0,0,dn(low)),np.where(exact_zero,0,up(high)))
        if k<0:return (self**(-k)).reciprocal()
        if k==.5:return self.sqrt()
        if not (int(k)==k):
            raise ArithmeticError('interval exponent must be an integer')
        a=I(1)
        for _ in range(int(k)):a=a*self
        return a
    def __abs__(self):return I(np.where(self.l>0,self.l,np.where(self.u<0,-self.u,0)),np.maximum(abs(self.l),abs(self.u)))
    def sqrt(self):
        if self.zero():return self
        if not (np.all(self.l>=0)):
            raise ArithmeticError('sqrt domain')
        return I(np.maximum(0,dn(np.sqrt(self.l))),up(np.sqrt(self.u)))
    def sin(self):return trans(self,'sin')
    def cos(self):return trans(self,'cos')
    def tan(self):return trans(self,'tan')

def asI(a):return a if isinstance(a,I) else I(a)
def fromiv(a):
    lo,hi=mp.make_mpf(a._mpi_[0]),mp.make_mpf(a._mpi_[1])
    if lo==hi and mp.mpf(float(lo))==lo:return I(float(lo))
    return I(dn(float(lo)),up(float(hi)))
def exactiv(x):
    if isinstance(x,float):
        n,d=x.as_integer_ratio();return iv.mpf(n)/d
    return iv.mpf(x)
def trans(a,name):
    if not (a.shape==()):
        raise ArithmeticError('interval must be scalar')
    b=iv.mpf([exactiv(float(a.l)).a,exactiv(float(a.u)).b])
    return fromiv(getattr(iv,name)(b))
def mag(a):return np.maximum(abs(a.l),abs(a.u))
def upper(a):return I(float(np.max(a.u)))
def total(a,axis=None):
    if axis is None:return total(a.reshape(-1),0)
    v=I(0)
    for k in range(a.shape[axis]):
        idx=[slice(None)]*len(a.shape);idx[axis]=k
        v=v+a[tuple(idx)]
    return v
def dot(a,b):
    a,b=asI(a),asI(b)
    if not (len(a.shape)==len(b.shape)==2 and a.shape[1]==b.shape[0]):
        raise ArithmeticError('incompatible interval matrix dimensions')
    out=I(np.zeros((a.shape[0],b.shape[1])))
    for k in range(a.shape[1]):out=out+a[:,k:k+1]*b[k:k+1,:]
    return out
def sym(a):return (a+a.T)/2

def spectral(a,absolute=True):
    """Enclose a spectral upper bound for symmetric A in a binary basis Q.

    For B = Q' A Q, bound the largest Gershgorin row sum using |B_ii|
    in absolute mode and the signed diagonal B_ii in signed mode.
    Divide a nonnegative row bound by a positive lower bound on
    lambda_min(Q' Q), or a negative row bound by an upper bound on
    lambda_max(Q' Q), rounding the result outward. Absolute mode bounds
    the spectral norm. Signed mode bounds lambda_max(A) and supplies
    the upper eigenvalue bound that the checker negates to obtain alpha_L.
    """
    if not (len(a.shape)==2 and a.shape[0]==a.shape[1]):
        raise ArithmeticError('spectral bound requires a square matrix')
    if a.zero():return I(0)
    mid=a.l/2+a.u/2
    _,q=np.linalg.eigh((mid+mid.T)/2)
    q=I(q);g=dot(q.T,q);b=dot(q.T,dot(a,q));n=a.shape[0]
    gmin=np.inf;gmax=-np.inf;bound=-np.inf
    for i in range(n):
        offg=I(0);offb=I(0)
        for j in range(n):
            if i!=j:offg=offg+abs(g[i,j]);offb=offb+abs(b[i,j])
        gmin=min(gmin,float((g[i,i]-offg).l));gmax=max(gmax,float((g[i,i]+offg).u))
        diag=abs(b[i,i]) if absolute else b[i,i]
        bound=max(bound,float((diag+offb).u))
    if not (gmin>0):
        raise ArithmeticError('basis invertibility unverified')
    return upper(I(bound)/I(gmin if bound>=0 else gmax))
def norm2(a):
    q=total(a**2)
    # Exact squared Euclidean norm is nonnegative; summation of subnormal
    # zero lower endpoints may round the enclosing lower endpoint below zero.
    return upper(I(np.maximum(0,q.l),q.u).sqrt())
def op(a):return upper(spectral(dot(a,a.T),False).sqrt())
def contract(t,L,axis):
    # Replace index i by a in sum_i tensor[...,i,...] L[i,a].
    order=[k for k in range(len(t.shape)) if k!=axis]+[axis]
    a=t.transpose(*order);out=dot(a.reshape(-1,a.shape[-1]),L).reshape(*a.shape[:-1],L.shape[1])
    return out.transpose(*np.argsort(order))
def selfcheck():
    from fractions import Fraction
    def frac(x):return Fraction.from_float(float(x))
    a=I(1)/3
    if not (frac(a.l)<=Fraction(1,3)<=frac(a.u)):
        raise ArithmeticError('interval arithmetic self-check failed')
    x=I(np.array([[2.,1.],[1.,2.]]));b=spectral(x)
    if not (float(b.l)>=3 and float(b.u)<3.000000001):
        raise ArithmeticError('interval arithmetic self-check failed')
    if not (frac(I(2).sqrt().l)**2<=2<=frac(I(2).sqrt().u)**2):
        raise ArithmeticError('interval arithmetic self-check failed')
    tiny=Fraction.from_float(1e-300)
    sq=I(1e-300)**2
    if not (frac(sq.l)<=tiny*tiny<=frac(sq.u)):
        raise ArithmeticError('interval arithmetic self-check failed')
    # norm2 returns an upper bound, so compare its square with the exact sum.
    bound=norm2(I(np.full(17,1e-300)))
    if not (frac(bound.u)>0 and frac(bound.u)**2>=17*tiny*tiny):
        raise ArithmeticError('interval arithmetic self-check failed')
    return {'rational_1_over_3':[float(a.l),float(a.u)],'spectral_upper_2x2':float(b.u),'backend':'binary64-nextafter, explicit reductions; mpmath.iv elementary functions'}
