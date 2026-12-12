"""Outward coefficient Taylor models through degree 3 on fixed E_rho."""
import itertools
import numpy as np
from outward import I,asI,fromiv,iv,upper,mag,total,dot,sym,spectral,norm2,op,contract
N=17
PERMS={k:tuple(itertools.permutations(range(k))) for k in (3,4)}
def sy(t):return sum((t.transpose(*p) for p in PERMS[len(t.shape)]),I(0))/len(PERMS[len(t.shape)])
class TM:
    L=None;rho=None;diagnostics={}
    def __init__(self,c=0,g=None,H=None,T=None,R=0):
        self.c=asI(c);self.g=I(np.zeros(N)) if g is None else asI(g)
        self.H=I(np.zeros((N,N))) if H is None else asI(H)
        self.T=I(np.zeros((N,N,N))) if T is None else asI(T)
        self.R=upper(asI(R));self._cache=None
    def constant(self):return self.g.zero() and self.H.zero() and self.T.zero() and self.R.zero()
    def bounds(self):
        if self._cache is None:
            L,rho=self.L,self.rho
            b1=upper(rho*norm2(dot(self.g.reshape(1,N),L)))
            h=dot(L.T,dot(sym(self.H),L))
            b2=upper(rho**2*spectral(h))
            t=self.T
            for k in range(3):t=contract(t,L,k)
            b3=upper(rho**3*op(sy(t).reshape(N,N*N)))
            self._cache=(b1,b2,b3)
        return self._cache
    def dev(self):return upper(sum(self.bounds(),I(0))+self.R)
    def __add__(self,b):
        if isinstance(b,np.ndarray) or type(b).__name__=='Dual':return NotImplemented
        b=b if isinstance(b,TM) else TM(b)
        return TM(self.c+b.c,self.g+b.g,self.H+b.H,self.T+b.T,self.R+b.R)
    __radd__=__add__
    def __neg__(self):return TM(-self.c,-self.g,-self.H,-self.T,self.R)
    def __sub__(self,b):
        if isinstance(b,np.ndarray) or type(b).__name__=='Dual':return NotImplemented
        return self+-b
    def __rsub__(self,b):return -self+b
    def scale(self,b):
        return TM(self.c*b,self.g*b,self.H*b,self.T*b,upper(self.R*abs(b)))
    def __mul__(self,b):
        if isinstance(b,np.ndarray) or type(b).__name__=='Dual':return NotImplemented
        if not isinstance(b,TM):return self.scale(asI(b))
        if self.constant():return b.scale(self.c)
        if b.constant():return self.scale(b.c)
        outer=self.g.reshape(N,1)*b.g.reshape(1,N)
        h=self.c*b.H+b.c*self.H+(outer+outer.T)/2
        t=self.c*b.T+b.c*self.T+self.g.reshape(N,1,1)*b.H.reshape(1,N,N)+b.g.reshape(N,1,1)*self.H.reshape(1,N,N)
        aa=self.bounds();bb=b.bounds()
        rem=sum((aa[i-1]*bb[j-1] for i in range(1,4) for j in range(1,4) if i+j>=4),I(0))
        rem+=self.R*(abs(b.c)+sum(bb,I(0)))+b.R*(abs(self.c)+sum(aa,I(0)))+self.R*b.R
        return TM(self.c*b.c,self.c*b.g+b.c*self.g,h,t,upper(rem))
    __rmul__=__mul__
    def __truediv__(self,b):return self*(b.reciprocal() if isinstance(b,TM) else asI(b).reciprocal())
    def __rtruediv__(self,b):return self.reciprocal()*b
    def __pow__(self,k):
        if not (int(k)==k and k>=0):
            raise ArithmeticError('Taylor exponent must be a nonnegative integer')
        out=TM(1)
        for _ in range(int(k)):out=out*self
        return out
    def apply(self,co,m4):
        d=TM(0,self.g,self.H,self.T,self.R);d2=d*d
        out=co[1]*d+co[2]*d2+co[3]*(d2*d);out.c=out.c+co[0]
        out.R=upper(out.R+m4*d.dev()**4/24)
        return out
    def sin(self):
        s,c=self.c.sin(),self.c.cos();return self.apply([s,c,-s/2,-c/6],I(1))
    def cos(self):
        s,c=self.c.sin(),self.c.cos();return self.apply([c,-s,-c/2,s/6],I(1))
    def record(self,k,v):
        lower=float(v.l);self.diagnostics[k]=min(self.diagnostics.get(k,np.inf),lower)
        if not (lower>0):
            raise ArithmeticError(k)
    def sqrt(self):
        c=self.c;lo=c-self.dev();self.record('sqrt_lower',lo)
        return self.apply([c.sqrt(),1/(2*c.sqrt()),-1/(8*c*c.sqrt()),1/(16*c*c*c.sqrt())],15/(16*lo**3*lo.sqrt()))
    def reciprocal(self):
        c=self.c;lo=abs(c)-self.dev();self.record('reciprocal_distance',lo)
        return self.apply([1/c,-1/c**2,1/c**3,-1/c**4],24/lo**5)
    def tan(self):
        c=self.c;t=abs(c)+self.dev();self.record('tan_pole_distance',fromiv(iv.pi/2)-t)
        tc=c.tan();sec=1+tc*tc;u=t.tan();secu=1+u*u
        # Conservative upper bound: |tan^(4)(x)| = 8|tan x|sec^2 x(2 sec^2 x + tan^2 x) <= 8 u secu (3 secu + u^2).
        return self.apply([tc,sec,tc*sec,sec*(sec+2*tc*tc)/3],8*u*secu*(3*secu+u*u))
