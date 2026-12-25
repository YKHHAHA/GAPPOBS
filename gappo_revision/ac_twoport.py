"""Bounded infeasibility certificate for one-source/one-load AC islands.

Zero-injection buses are eliminated exactly over rationalized solver admittances.
The constant-power-factor equation of the two remaining ports is a circle in
u=V_load/V_source. Interval arithmetic covers its entire circumference, testing
whether any positive voltage scale can meet every input P/Q/voltage bound.
An inconclusive cell is never an infeasibility certificate. This is a static
operating-domain result, not a dynamic stability or unrestricted collapse proof.
"""
import math
import time
import numpy as np
from pypower.ext2int import ext2int
from pypower.makeYbus import makeYbus
from .ac_solver import clean_case
from .cases import matrix_hash


def certify_infeasible(case, max_cells=20000, min_angle_width=1e-8):
    begun=time.perf_counter()
    report=dict(status='INCONCLUSIVE',method='exact_twoport_circle_interval_v1',input_hash=matrix_hash(case),
                max_cells=max_cells,min_angle_width=min_angle_width,
                bound_expansion_pu=1e-5,scope='No energized equilibrium within this input operating domain; no dynamic stability claim')
    try:
        return _certificate(case,report,max_cells,min_angle_width)
    finally:
        report['seconds']=time.perf_counter()-begun


def _certificate(case,report,max_cells,min_angle_width):
    m=ext2int(clean_case(case));g=m['gen'];b=m['bus'];n=len(b)
    real=np.flatnonzero(g[:,9]>=0);loads=np.flatnonzero((g[:,9]<0)&(g[:,8]==0))
    if len(real)!=1 or len(loads)!=1 or len(g)!=2 or np.any(b[:,2:4]!=0) or np.any(b[:,12]<=0):
        report['reason']='OUTSIDE_TWO_PORT_SCOPE';return report
    real,load=int(real[0]),int(loads[0]);r=[int(g[real,0]),int(g[load,0])]
    if g[load,3]!=0 and g[load,4]!=0:
        report['reason']='NONSTANDARD_DISPATCHABLE_LOAD_Q_BOUNDS';return report
    if r[0]==r[1]:report['reason']='COLOCATED_PORTS';return report
    if not np.isfinite(b[:,11:13]).all() or not np.isfinite(g[:,[3,4,8,9]]).all():
        report['reason']='NONFINITE_BOUNDS';return report
    import sympy as sp
    from sympy.matrices.exceptions import NonInvertibleMatrixError
    from mpmath import iv
    z=[i for i in range(n) if i not in r]
    Y,_,_=makeYbus(m['baseMVA'],b,m['branch']);Y=Y.toarray()
    exact=lambda value:sp.Rational(float(value.real))+sp.I*sp.Rational(float(value.imag))
    exact_y=sp.Matrix([[exact(v) for v in row] for row in Y])
    try:
        K=-exact_y.extract(z,z).inv(method='DM')*exact_y.extract(z,r) if z else sp.zeros(0,2)
    except NonInvertibleMatrixError as exc:
        report['reason']='ZERO_INJECTION_ELIMINATION_FAILED';report['exception']=type(exc).__name__;return report
    reduced=exact_y.extract(r,r)+exact_y.extract(r,z)*K
    k=(sp.Rational(float(g[load,3]))+sp.Rational(float(g[load,4])))/sp.Rational(float(g[load,9]))
    c=sp.conjugate(reduced[1,0]);d=sp.conjugate(reduced[1,1])
    A=sp.cancel(sp.im(d)-k*sp.re(d));B=sp.cancel(sp.im(c)-k*sp.re(c));C=sp.cancel(sp.re(c)+k*sp.im(c))
    if A==0:report['reason']='DEGENERATE_POWER_FACTOR_LOCUS';return report
    cx=sp.cancel(-B/(2*A));cy=sp.cancel(-C/(2*A));rad2=sp.cancel((B*B+C*C)/(4*A*A))
    if rad2<=0:report['reason']='DEGENERATE_POWER_FACTOR_CIRCLE';return report
    old_dps=iv.dps;iv.dps=40
    try:
        def rat(v):
            v=sp.cancel(v);assert v.is_Rational
            return iv.mpf(str(v.p))/iv.mpf(str(v.q))
        def parts(v):return rat(sp.re(v)),rat(sp.im(v))
        center_x,center_y,radius=rat(cx),rat(cy),iv.sqrt(rat(rad2))
        kp=[(parts(K[i,0]),parts(K[i,1])) for i in range(len(z))]
        yr=[[parts(reduced[i,j]) for j in range(2)] for i in range(2)]
        cr,ci=parts(c);dr,di=parts(d)
        def ends(v):
            return math.nextafter(float(v.a),-math.inf),math.nextafter(float(v.b),math.inf)
        guard=report['bound_expansion_pu']
        def scale_interval(left,right):
            theta=iv.mpf([left,right]);ur=center_x+radius*iv.cos(theta);ui=center_y+radius*iv.sin(theta)
            magnitude={r[0]:iv.mpf(1),r[1]:ur**2+ui**2}
            for index,((ar,ai),(br,bi)) in zip(z,kp):
                vr=ar+br*ur-bi*ui;vi=ai+br*ui+bi*ur;magnitude[index]=vr**2+vi**2
            pg=yr[0][0][0]+yr[0][1][0]*ur-yr[0][1][1]*ui
            qg=-yr[0][0][1]-yr[0][1][1]*ur-yr[0][1][0]*ui
            pl=cr*ur-ci*ui+dr*(ur**2+ui**2)
            ql=ci*ur+cr*ui+di*(ur**2+ui**2)
            rows=[(magnitude[i],b[i,12]**2,b[i,11]**2) for i in range(n)]
            rows += [(pg,g[real,9]/m['baseMVA'],g[real,8]/m['baseMVA']),
                     (qg,g[real,4]/m['baseMVA'],g[real,3]/m['baseMVA']),
                     (pl,g[load,9]/m['baseMVA'],g[load,8]/m['baseMVA']),
                     (ql,g[load,4]/m['baseMVA'],g[load,3]/m['baseMVA'])]
            lo,hi=0.,math.inf
            for coeff,lower,upper in rows:
                a,bb=ends(coeff);lower=math.nextafter(lower-guard,-math.inf);upper=math.nextafter(upper+guard,math.inf)
                # For t>0, t*[a,b] must intersect [lower,upper]. These are
                # necessary bounds, so exclusion also excludes the exact point.
                if bb>0:lo=max(lo,math.nextafter(lower/bb,-math.inf))
                elif bb<0:hi=min(hi,math.nextafter(lower/bb,math.inf))
                elif lower>0:return math.inf
                if a>0:hi=min(hi,math.nextafter(upper/a,math.inf))
                elif a<0:lo=max(lo,math.nextafter(upper/a,-math.inf))
                elif upper<0:return math.inf
                if lo>hi:return lo-hi
            return lo-hi
        upper=math.nextafter(float((2*iv.pi).b),math.inf)
        stack=[(0.,upper)];visited=0;rejected=0;minimum_gap=math.inf;max_depth_width=upper
        while stack:
            left,right=stack.pop();visited+=1;gap=scale_interval(left,right)
            if gap>0:
                rejected+=1;minimum_gap=min(minimum_gap,gap);continue
            if right-left<=min_angle_width or visited>=max_cells:
                report.update(reason='UNEXCLUDED_ANGLE_CELL',visited_cells=visited,rejected_cells=rejected,
                              unresolved_angle_interval=[left,right]);return report
            middle=(left+right)/2;stack.extend([(middle,right),(left,middle)])
            max_depth_width=min(max_depth_width,right-left)
        report.update(status='CERTIFIED_INFEASIBLE',visited_cells=visited,rejected_cells=rejected,
                      minimum_scale_separation=minimum_gap,smallest_bisected_width=max_depth_width,
                      original_bus_ids=m['order']['bus']['i2e'].astype(int).tolist(),
                      source_bus_id=int(m['order']['bus']['i2e'][r[0]]),load_bus_id=int(m['order']['bus']['i2e'][r[1]]),
                      interval_precision_decimal_digits=40,exact_elimination=True,
                      numeric_domain='Exact rationalization of the same PYPOWER Ybus coefficients; expanded bounds are a conservative proof superset')
        return report
    finally:iv.dps=old_dps
