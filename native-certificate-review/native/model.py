"""Trim and exact controller coefficients for the native replay."""
from interval_core import iv, scalar as s, lo, hi, matrix, support, spectral_upper


def vec(a): return iv.matrix([s(x) for x in a])
def cat(*mats):
    out=iv.zeros(mats[0].rows,sum(m.cols for m in mats)); col=0
    for m in mats:
        out[:,col:col+m.cols]=m; col+=m.cols
    return out

def vcat(*mats): return cat(*(m.T for m in mats)).T

def cross(a,b):
    return vec([a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]])

def norm(v): return iv.sqrt(sum((x*x for x in v),s(0)))
def op(a): return iv.sqrt(spectral_upper(a*a.T))
def dot(a,b): return (a.T*b)[0]
def sign(a):
    if lo(a)>0:return s(1)
    if hi(a)<0:return s(-1)
    raise ArithmeticError('indeterminate sign')

D2R=iv.pi/180
J=matrix([[5,0,0],[0,6,0],[0,0,10]])
LARM,RARM,W0,K=map(s,['.42','1.19','.52','.03992064036'])
M,G0=s(25),s('9.81')
JR=list(map(s,['.00345','.00345','.00167']))
OH=list(map(s,['409.04','408.11','474.81']))
SPIN=[1,-1,-1]
HUBS=[vec([LARM,-W0,0]),vec([LARM,W0,0]),vec([-RARM,0,0])]
HJ=matrix([[1,0,1,0,0],[0,-1,0,-1,-1],[K,W0,-K,-W0,0],[0,LARM,0,LARM,-RARM],[W0,-K,-W0,K,K]])


def baxis(a):return vec([iv.sin(a),0,-iv.cos(a)])
def dbaxis(a):return vec([iv.cos(a),0,iv.sin(a)])
def torque(i,a):
    b=baxis(a) if i<2 else vec([0,0,-1])
    return cross(HUBS[i],b)+SPIN[i]*K*b

def dtorque(i,a):
    b=dbaxis(a)
    return cross(HUBS[i],b)+SPIN[i]*K*b

def polar(x):
    return [iv.sqrt(x[0]**2+x[1]**2),iv.sqrt(x[2]**2+x[3]**2),x[4]], [iv.atan2(x[0],x[1]),iv.atan2(x[2],x[3])]

def model(j,offset):
    fh,ah=polar(iv.inverse(HJ)*vec([0,-M*G0,0,0,0]))
    jam=j-1; free=1-jam
    abar=ah[jam]+s(offset)*D2R; vs=1 if j==1 else -1
    t=iv.tan(abar); b=(W0**2+K**2)/(W0+K*t)
    q=((-vs*t*b*RARM-K*LARM)/(LARM+RARM))/(vs*b)
    fz=-M*G0/iv.sqrt(1+q*q); fx=q*fz
    th=iv.atan2(-q,s(1))
    f,angles=polar(iv.inverse(HJ)*vec([fx,fz,0,0,0])); beta=angles[free]
    ell=cross(torque(jam,abar),torque(2,0));ell=ell/norm(ell);ell*=sign(ell[2])
    jl=dot(ell,J*ell); jell=J*ell
    m1=vec([1,0,0])-jell[0]/jl*ell; m2=vec([0,1,0])-jell[1]/jl*ell
    L=cat(ell,m1,m2); mp=cat(m1,m2)
    es=matrix([[1,0,-iv.sin(th)],[0,1,0],[0,0,iv.cos(th)]])
    esi=iv.inverse(es); V=esi*L; vi=iv.inverse(V)
    om=[OH[i]*iv.sqrt(f[i]/fh[i]) for i in range(3)]
    h=vec([0,0,0])
    for i in range(3): h-=SPIN[i]*JR[i]*om[i]*(baxis(angles[i]) if i<2 else vec([0,0,-1]))
    dh=-SPIN[free]*JR[free]*om[free]*dbaxis(beta)
    gp=dot(ell,dtorque(free,beta));sg=sign(gp); fs=f[free]; bc=fs*abs(gp)/jl
    cz=vcat(L.T*cross(ell,h),vec([-sg*dot(ell,dh)]))
    # Exact quartic (s+3/2)^4.
    a3,a2,a1,a0=map(s,['6','13.5','13.5','5.0625'])
    w12=a1/(bc*a3); w11=(a1*a2/a3-a0)/bc**2
    W=iv.eye(4); W[0,0]=w11; W[0,3]=W[3,0]=w12
    kp=iv.zeros(4);kp[0,3]=-bc;kp[3,0]=a0/bc;kp[3,3]=a2;kp[1,1]=kp[2,2]=9
    psi=iv.inverse(W);nu=psi[:,0];rss=-dot(cz,nu)/jl
    R=iv.zeros(4);R[0,0]=rss;R[1,1]=R[2,2]=s('4.8');R[3,3]=a3
    e=vec([1,0,0,0]);jv=psi*cz/jl+rss*e;jt=e*jv.T-jv*e.T
    kd=-(jt-R)*W
    A=vcat(cat(iv.zeros(4),iv.eye(4)),cat(-kp,-kd))
    cq=iv.zeros(4);cq[:3,:3]=V;cq[3,3]=sg
    cx=vcat(cat(cq,iv.zeros(4)),cat(iv.zeros(4),cq))
    N=mp.T*cat(torque(jam,abar),torque(2,0));G=iv.inverse(N)*mp.T
    return locals()
