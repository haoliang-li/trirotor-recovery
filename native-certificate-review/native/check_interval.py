"""Verify the fixed native witnesses for one tuning using outward arithmetic."""
import argparse,ast,csv,hashlib,json,platform,sys,time
from pathlib import Path
import numpy as np
from interval_core import iv,scalar as s,lo,box,ldlt,matrix
from outward import I,fromiv,dot,sym,spectral,total,contract,selfcheck,upper
from taylor import TM,sy,N
ROOT=Path(__file__).resolve().parent
OBLIGATIONS = ('metric_SPD', 'full_initial_membership', 'chart_domains',
               'decay_remainder', 'whole_set_budgets')

def pack(a):return [float(a.l),float(a.u)]
def enclose_matrix(a):
    l=np.zeros((a.rows,a.cols));u=l.copy()
    for i in range(a.rows):
        for j in range(a.cols):
            q=fromiv(a[i,j]);l[i,j]=q.l;u[i,j]=q.u
    return I(l,u)
def stack(a):return I(np.stack([x.l for x in a]),np.stack([x.u for x in a]))
def chol(a):
    n=a.rows;l=iv.zeros(n)
    for i in range(n):
        for j in range(i+1):
            z=a[i,j]-sum((l[i,k]*l[j,k] for k in range(j)),s(0))
            if i==j:
                if lo(z)<=0:raise ArithmeticError('interval Cholesky pivot')
                l[i,j]=iv.sqrt(z)
            else:l[i,j]=z/l[j,j]
    return l

def variables():return np.array([TM(0,I(np.eye(N)[i])) for i in range(N)],dtype=object)
def load_ladder():
    t=ast.parse((ROOT/'inputs/expressions.py').read_text(encoding="utf-8"))
    return next(ast.literal_eval(n.value) for n in t.body if isinstance(n,ast.Assign) and any(isinstance(a,ast.Name) and a.id=='S_LADDER' for a in n.targets))
def stat(status,**data):return dict(status=status,**data)
class ClosureStop(Exception):pass

def record_stop(result, row, exc):
    import traceback
    result['stop'] = dict(key=row['key'], variant=row['variant'], type=type(exc).__name__,
                          reason=str(exc), obligations={name: detail for name, detail in
                          row['obligations'].items() if detail['status'] != 'PASS'})
    result['traceback'] = traceback.format_exc()
    print(json.dumps({'phase':'STOP', **result['stop']}), flush=True)

def main():
    if sys.flags.optimize:
        raise SystemExit('interval replay requires Python without optimization')
    parser=argparse.ArgumentParser()
    parser.add_argument('--output-dir',type=Path,required=True)
    parser.add_argument('--tuning', choices=('1.5', '2'), default='1.5')
    args=parser.parse_args()
    evidence=args.output_dir
    evidence.mkdir(parents=True,exist_ok=False)
    started=time.monotonic();cpu=time.process_time()
    root = ROOT if args.tuning == '1.5' else ROOT.parent/'lambda2'
    matrix_path = root/'inputs/native/certificates.npz' if args.tuning == '1.5' else root/'certificates.npz'
    cases_path = root/'inputs/cases.csv' if args.tuning == '1.5' else root/'cases.csv'
    freeze_root = ROOT if args.tuning == '1.5' else ROOT.parent
    mf=json.loads((root/'MANIFEST.json').read_text(encoding="utf-8"));freeze=mf.get('sha256')
    if not freeze:raise SystemExit('missing checker dependency checksums')
    for f,digest in freeze.items():
        if hashlib.sha256((freeze_root/f).read_bytes()).hexdigest()!=digest:raise SystemExit('checker dependency SHA-256 mismatch: '+f)
    # Each tuning runs in a fresh process so its adapter imports its own model.
    sys.path.insert(0, str(root))
    import native
    if Path(native.__file__).resolve() != root/'native.py' or Path(native.M.__file__).resolve() != root/'model.py':
        raise SystemExit('prerequisite: native adapter or model resolved to the wrong tuning')
    result={'kernel':selfcheck(),'rows':[],'scope':'Continuous exact-gain field with exact binary matrix and radius inputs','precision_decimal':iv.dps}
    result['lambda_p'] = float(args.tuning)
    data=np.load(matrix_path, allow_pickle=False);ladder=load_ladder();metrics={};models={}
    with cases_path.open(encoding="utf-8") as f:cases=list(csv.DictReader(f))
    assert_inventory(mf['trims'],data.files,cases)
    # Metric + full native membership for every case before nonlinear threshold checks.
    for c in cases:
        key=c['key'];variant=c['variant'];level=int(c['level']);radius=float(c['rho'])
        row={'key':key,'variant':variant,'level':level,'rho_exact_binary_hex':radius.hex(),'obligations':{k:stat('UNKNOWN',reason='not yet evaluated') for k in OBLIGATIONS}}
        result['rows'].append(row)
        try:
            if not np.isfinite(radius) or radius <= 0:
                raise ClosureStop('invalid radius: '+row['rho_exact_binary_hex'])
            rho=I(radius)
            if key not in metrics:
                raw=data[key];Y=matrix(raw.tolist());B=iv.inverse(Y);P=(B+B.T)/2
                ok,idx,pivot=ldlt(P)
                if not ok:
                    row['obligations']['metric_SPD'] = stat('UNKNOWN', pivot_index=idx, pivot=box(pivot))
                    raise ClosureStop('raw inverse quadratic form not proved SPD')
                Ye=iv.inverse(P);l=chol(Ye);li=iv.inverse(l)
                metrics[key]=(P,enclose_matrix(P),enclose_matrix(l),enclose_matrix(li),pivot)
            P,Pi,L,Li,pivot=metrics[key]
            row['obligations']['metric_SPD']=stat('PASS',P_min_LDL_pivot=box(pivot),raw_Y_symmetry_max=float(np.max(abs(data[key]-data[key].T))),Y_sha256=hashlib.sha256(np.ascontiguousarray(data[key]).tobytes()).hexdigest())
            name=key.split('@')[0];j=int(name[1]);off=float(name.split('_o')[1]);d=models.setdefault(name,native.M.model(j,off))
            t,ns=native.loop(d)
            TM.L=L;TM.rho=rho
            energies=[]
            for k in range(level+1):
                xx=native.healthy(d,t,ns,ladder[k]);x=stack([z.c for z in xx]).reshape(N,1)
                e=dot(x.T,dot(Pi,x))[0,0];slack=rho**2-e
                energies.append({'level':k,'V':pack(e),'rho_squared_minus_V':pack(slack)})
            failed = [state for state in energies if not state['rho_squared_minus_V'][0] >= 0]
            if failed:
                row['obligations']['full_initial_membership'] = stat('UNKNOWN', states=energies)
                raise ClosureStop('rho^2 - V not proved nonnegative for '+str(failed))
            row['obligations']['full_initial_membership']=stat('PASS',states=energies)
            print(json.dumps({'phase':'membership','key':key,'status':'PASS'}),flush=True)
        except Exception as exc:
            record_stop(result, row, exc)
            break
    # Stop on any nonclosure. The checker uses the stored witnesses.
    for i in range(len(result['rows'])):
        if 'stop' in result:break
        c,row=cases[i],result['rows'][i];key=c['key'];rho=I(float(c['rho']))
        name=key.split('@')[0];d=models[name];P,Pi,L,Li,pivot=metrics[key]
        TM.L=L;TM.rho=rho;TM.diagnostics={}
        print(json.dumps({'phase':'Taylor','key':key}),flush=True)
        try:
            t,ns=native.loop(d)
            terms,bud,eta_e,plant_R31=t.evaluate(variables())
            zero=TM(0);F=[sum((a[k] for a in terms.values()),zero) for k in range(N)]
            consts=stack([a.c for a in F])
            excludes_zero = np.flatnonzero(~((consts.l<=0)&(consts.u>=0)))
            if excludes_zero.size:
                raise ClosureStop(f'F(0) intervals exclude zero at {excludes_zero.tolist()}: '
                                  f'{consts.l[excludes_zero].tolist()} to {consts.u[excludes_zero].tolist()}')
            # The exact native trim construction gives F(0) = 0.
            a=enclose_matrix(native.base(d))+stack([v.g for v in F])
            h=stack([v.H for v in F]);cc=stack([v.T for v in F]);rr=stack([v.R for v in F])
            aw=dot(Li,dot(a,L));alpha=-spectral(sym(aw),False)
            # contraction by Li on output; L on each state index
            h=dot(Li,h.reshape(N,-1)).reshape(N,N,N)
            h=contract(contract(h,L,1),L,2);q3=sy(2*h)
            tau2=spectral(dot(q3.reshape(N,-1),q3.reshape(N,-1).T),False).sqrt()
            cc=dot(Li,cc.reshape(N,-1)).reshape(N,N,N,N)
            for axis in (1,2,3):cc=contract(cc,L,axis)
            q4=sy(2*cc).reshape(N*N,N*N);tau3=spectral(q4)
            gi=stack([Pi[k,k].sqrt() for k in range(N)])
            c4=upper(2*total(gi*rr)/rho)
            margin=2*alpha-rho*tau2-rho**2*tau3-c4
            row['obligations']['decay_remainder']=stat('PASS' if float(margin.l)>0 else 'UNKNOWN',alpha_L_lower=pack(alpha),rho_tau2_upper=pack(rho*tau2),rho2_tau3_upper=pack(rho**2*tau3),c4_upper=pack(c4),margin=pack(margin),equilibrium_constant_enclosure=[float(np.min(consts.l)),float(np.max(consts.u))],equilibrium_identity='Exact trim construction',diagnostics=TM.diagnostics)
            budgets={}
            for nm in ['f','fc']:
                for k in range(3):
                    q=bud[nm][k];dev=q.dev();low=q.c-dev;high=q.c+dev
                    bl=fromiv(s('.2')*d['fh'][k]);bh=fromiv(s('1.15')*d['fh'][k])
                    budgets[nm+str(k+1)]={'lower_slack':pack(low-bl),'upper_slack':pack(bh-high),'range':[float(low.l),float(high.u)]}
                q=sum(bud[nm],zero);high=q.c+q.dev();limit=fromiv(s('1.05')*sum(d['fh'],s(0)))
                budgets[nm+'_sum']={'upper_slack':pack(limit-high),'range':[float((q.c-q.dev()).l),float(high.u)]}
            for nm,limits in [('beta',(-5,90)),('alc',(-5,90)),('b',None),('bdot',None)]:
                q=bud[nm];dev=q.dev();low=q.c-dev;high=q.c+dev
                if limits:bl,bh=[fromiv(s(x)*iv.pi/180) for x in limits]
                else:
                    b=fromiv(s('285.7')*iv.pi/180 if nm=='b' else s(20));bl,bh=-b,b
                budgets[nm]={'lower_slack':pack(low-bl),'upper_slack':pack(bh-high),'range':[float(low.l),float(high.u)]}
            budget_ok=all(v[0]>0 for b in budgets.values() for k,v in b.items() if k.endswith('slack'))
            row['obligations']['whole_set_budgets']=stat('PASS' if budget_ok else 'UNKNOWN',bounds=budgets)
            # Enclose the tracking angles and the physical rotation separately.
            halfpi=fromiv(iv.pi/2)
            tracking_slack={name:pack(halfpi-abs(angle.c)-angle.dev())
                            for name,angle in zip(('eta_e_roll','eta_e_pitch','eta_e_yaw'),eta_e)}
            # R31 = -sin(plant pitch); a positive gap excludes ZYX gimbal lock.
            plant_slack=pack(1-abs(plant_R31.c)-plant_R31.dev())
            charts_ok=(all(v[0]>0 for v in tracking_slack.values()) and plant_slack[0]>0
                       and all(v>0 for v in TM.diagnostics.values()))
            row['obligations']['chart_domains']=stat('PASS' if charts_ok else 'UNKNOWN',
                tracking_angle_slack_rad=tracking_slack,plant_pitch_singularity_slack=plant_slack,
                elementary_domains=TM.diagnostics)
            if not all(v['status']=='PASS' for v in row['obligations'].values()):raise ClosureStop('one or more outward thresholds not closed')
            print(json.dumps({'phase':'done','key':key,'margin':pack(margin),'status':'PASS'}),flush=True)
        except Exception as exc:
            record_stop(result, row, exc)
    for row in result['rows']:
        states=[o['status'] for o in row['obligations'].values()]
        row['status']='PASS' if all(s=='PASS' for s in states) else ('PARTIAL' if 'PASS' in states else 'UNKNOWN')
    result.update(all_PASS=len(result['rows'])==len(cases) and all(r['status']=='PASS' for r in result['rows']),CPU_s=time.process_time()-cpu,wall_s=time.monotonic()-started,runtime={'python':sys.executable,'version':sys.version,'numpy':np.__version__,'platform':platform.platform(),'processor':platform.processor()})
    (evidence/'results.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n', encoding='utf-8')
    with (evidence/'cases.csv').open('w',newline='',encoding='utf-8') as f:
        fields=['key','variant','level','status']+list(OBLIGATIONS)
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader()
        for r in result['rows']:w.writerow({**{k:r[k] for k in fields[:4]},**{k:v['status'] for k,v in r['obligations'].items()}})
    return 0 if result['all_PASS'] else 2

def assert_inventory(trims,keys,cases):
    expected=[(key, 'primary', 10) for key in trims]
    actual=[(c['key'],c['variant'],int(c['level'])) for c in cases]
    if sorted(keys)!=sorted({key for key,_,_ in expected}):
        raise ValueError(f'matrix keys do not match assigned witnesses: {keys}')
    if sorted(actual)!=sorted(expected) or len(actual)!=len(set(actual)):
        raise ValueError(f'case/variant/level inventory differs from assigned witnesses: {actual}')


if __name__=='__main__':sys.exit(main())
