"""Evaluate the native closed-loop field using intervals and Taylor models.

Load the shared continuous-time expressions.
The loop instance is populated from the interval trim by loop(). The adapter
replaces float conversions in those definitions with identity calls, so the
fixed rotor-axis angle used during replay retains its interval enclosure.
"""
import ast
from pathlib import Path
import numpy as np
from outward import I,fromiv
from taylor import TM,N
import model as M
from interval_core import iv,scalar as s

def const(a):return TM(fromiv(a))
def arr(a):
    if hasattr(a,'rows'):
        if a.cols==1:return np.array([const(a[i]) for i in range(a.rows)],dtype=object)
        return np.array([[const(a[i,j]) for j in range(a.cols)] for i in range(a.rows)],dtype=object)
    return np.array([const(x) for x in a],dtype=object)

def load_expressions():
    text=(Path(__file__).resolve().parent.parent/'native/inputs/expressions.py').read_text(encoding="utf-8")
    tree=ast.parse(text)
    names={'Dual','_f','oarr','mat','cross','dot','mv','mm','t_sin','t_cos','t_sqrt','t_tan','t_rec','t_Emat','t_Einv','t_Edot','t_Rzyx','t_vee','dpart','TMLoop'}
    nodes=[a for a in tree.body if isinstance(a,(ast.FunctionDef,ast.ClassDef)) and a.name in names]
    class Casts(ast.NodeTransformer):
        def visit_Call(self,node):
            self.generic_visit(node)
            if isinstance(node.func,ast.Name) and node.func.id=='float':node.func.id='identity'
            return node
    module=ast.fix_missing_locations(Casts().visit(ast.Module(body=nodes,type_ignores=[])))
    ns={'np':np,'n':N,'identity':lambda x:x,'J':arr(M.J),'Jinv':arr(iv.inverse(M.J)),
        'Jr':arr(M.JR),'Om_h':arr(M.OH),'sgn':[1,-1,-1],
        'hubs':np.array([arr(x) for x in M.HUBS],dtype=object),'k_':const(M.K),
        'm':const(M.M),'g0':const(M.G0),'KP':const(s('.25')),'KV':const(s('.9')),
        'TAU_M':const(s('.1')),'TAU_S':const(s('.1'))}
    exec(compile(module,'native-expression-adapter','exec'),ns)
    ns['vec']=ns['oarr']
    return ns

def loop(d):
    ns=load_expressions();ns['f_h']=arr(d['fh'])
    # Functions share ns, so f_h resolves to the exact healthy trim.
    t=object.__new__(ns['TMLoop'])
    t.ifr,t.ijam=d['free'],d['jam']
    t.V,t.Vinv,t.sg=arr(d['V']),arr(d['vi']),const(d['sg'])
    t.Kp,t.Kd=arr(d['kp']),arr(d['kd'])
    t.Mp,t.Ninv,t.fs=arr(d['mp']),arr(iv.inverse(d['N'])),const(d['fs'])
    t.etas=arr(M.vec([0,d['th'],0]));t.bst=const(d['beta']);t.fst=arr(d['f']);t.al=arr(d['angles'])
    t.Omst=arr(d['om'])
    t.ell,t.Jl=arr(d['ell']),const(d['jl'])
    t.RsCsfs=arr(M.vec([0,0,-M.M*M.G0])) # exact trim force balance
    t.GN=np.array([[TM(0) for _ in range(3)] for _ in range(3)],dtype=object)
    for i,row in [(t.ijam,0),(2,1)]:
        for k in range(3):t.GN[i,k]=const(d['G'][row,k])
    t.Kdeta=arr(d['V']*d['kd'][:3,:3]*d['vi']);t.kb=arr((d['kd'][3:4,:3]*d['vi']).T)
    return t,ns

def base(d):
    a=iv.zeros(N);a[:8,:8]=d['A']
    for i in range(3):
        a[8+i,8+i]=-10;a[11+i,14+i]=1;a[14+i,11+i]=-s('.25');a[14+i,14+i]=-s('.9')
    return a

def healthy(d,t,ns,scale):
    hp=M.vec([0,0,0])
    # Both momentum models agree at trim, so the trim shift is zero.
    angles=list(d['angles']);angles[d['free']]=d['ah'][d['free']]
    for i in range(3):
        axis=M.baxis(angles[i]) if i<2 else M.vec([0,0,-1])
        hp-=M.SPIN[i]*M.JR[i]*M.OH[i]*axis
    hdt=t.hD(const(d['ah'][d['free']]))
    Dh=arr(hp)-hdt
    om=arr(M.vec([0,0,s(2)*s(float(scale))*iv.pi/180]))+ns['mv'](arr(iv.inverse(M.J)),Dh)
    eta=arr(M.vec([0,0,0]));beta=const(d['ah'][d['free']])
    z=ns['mv'](t.Vinv,eta-t.etas)
    zd=ns['mv'](t.Vinv,om) # E(0)=I
    fdes=t.fW(eta,beta,om,TM(0))[0]
    x=list(z)+[t.sg*(beta-t.bst)]+list(zd)+[TM(0)]+list(arr(d['fh'])-fdes)+[TM(0)]*6
    return x
