"""Development-only exact voltage-ratio-disc infeasibility certificate.

This is not connected to ACEnv. The checked domain is the original, binary-
admittance static AC model widened by the same tolerances as current-bound v1.
Independent checker verifies Ynn*Z=I exactly; it never computes an inverse.
"""
from fractions import Fraction as F
from math import isqrt
import numpy as np
from .ac_current_certificate import model, rational, pair, unpack, complex_parts, sqrt_upper

DIGITS=24
SCALE=10**DIGITS

def down(x):
    x=F(x);return F((x.numerator*SCALE)//x.denominator,SCALE)

def up(x):return -down(-F(x))

def sqrt_lower(x):
    x=F(x);assert x>=0
    return F(isqrt((x.numerator*SCALE*SCALE)//x.denominator),SCALE)

def exact_complex(z):
    import sympy as sp
    a,b=complex_parts(z)
    return sp.Rational(a.numerator,a.denominator)+sp.I*sp.Rational(b.numerator,b.denominator)

def norm_upper(z):
    a,b=complex_parts(z);return up(sqrt_upper(a*a+b*b))

def norm_lower(z):
    a,b=complex_parts(z);return sqrt_lower(a*a+b*b)

def encode(z):return [pair(x) for x in complex_parts(z)]

def decode(z):
    import sympy as sp
    a,b=(unpack(x) for x in z)
    return sp.Rational(a.numerator,a.denominator)+sp.I*sp.Rational(b.numerator,b.denominator)

def bounds(c,Z,bins=256):
    import sympy as sp
    assert bins==256,'Fixed predeclared partition'
    Y=c['Y'];n=c['others'];s=c['source'];g=c['g'];base=rational(c['case']['baseMVA'])
    if any(g[j,3]!=0 or g[j,4]>0 for j in c['loads']):raise ValueError('UNSUPPORTED_CAPACITIVE_DISPATCHABLE_LOAD')
    H=-Z*Y.extract(n,[s]);C=Y.extract([s],n)*Z;schur=sp.cancel(Y[s,s]+(Y.extract([s],n)*H)[0])
    alpha=-complex_parts(schur)[1]
    pmax=[F(0) for _ in c['b']];qmax=pmax.copy();pad=pmax.copy()
    for j in c['loads']:
        i=int(g[j,0]);pmax[i]+=-rational(g[j,9])/base;qmax[i]+=-rational(g[j,4])/base;pad[i]+=F(1,1000)/base
    Smax=[up(sqrt_upper((p+e)**2+(q+e)**2)) for p,q,e in zip(pmax,qmax,pad)]
    vmin=[down(v) for v in c['vmin']];vmax=[up(rational(v)+F(1,10**6)) for v in c['b'][:,11]]
    if vmax[s]<=vmin[s]:raise ValueError('INVALID_VOLTAGE_DOMAIN')
    absZ=[[norm_upper(Z[i,j]) for j in range(len(n))] for i in range(len(n))]
    absH=[norm_lower(H[i]) for i in range(len(n))]
    absC=[norm_upper(C[j]) for j in range(len(n))]
    if min(absH)<=0:raise ValueError('ZERO_TRANSFER_COEFFICIENT')
    coeff=[complex_parts(sp.cancel(-sp.conjugate(C[j])/H[j])) for j in range(len(n))]
    load_upper=sum(max(im,F(0))*pmax[i]+max(re,F(0))*qmax[i]+(abs(im)+abs(re))*pad[i] for i,(re,im) in zip(n,coeff))
    eps=F(1,50000);q_lower=(rational(g[c['real'],4])-F(1,1000))/base;rows=[]
    for index in range(bins):
        lo=vmin[s]+(vmax[s]-vmin[s])*F(index,bins);hi=vmin[s]+(vmax[s]-vmin[s])*F(index+1,bins)
        lower=[vmin[i] for i in n]
        for _ in range(20):
            imax=[up((Smax[i]+eps)/v) for i,v in zip(n,lower)]
            delta=[up(sum(a*b for a,b in zip(row,imax))) for row in absZ]
            improved=[max(old,down(h*lo-d)) for old,h,d in zip(lower,absH,delta)]
            if improved==lower:break
            lower=improved
        imax=[up((Smax[i]+eps)/v) for i,v in zip(n,lower)]
        delta=[up(sum(a*b for a,b in zip(row,imax))) for row in absZ]
        radius=[up(d/h/v) for d,h,v in zip(delta,absH,lower)]
        disc=up(sum(a*r*Smax[i] for i,a,r in zip(n,absC,radius)))
        residual=up(hi*(eps/vmin[s]+sum(a*eps/v for a,v in zip(absC,lower))))
        shunt=alpha*(lo*lo if alpha<0 else hi*hi)
        upper=up(shunt+load_upper+disc+residual+qmax[s]+pad[s])
        infeasible_voltage=any(v>vmax[i] for i,v in zip(n,lower))
        ok=infeasible_voltage or upper<q_lower
        rows.append(dict(index=index,voltage_lo=pair(lo),voltage_hi=pair(hi),q_upper=pair(upper),q_lower=pair(q_lower),infeasible_voltage=infeasible_voltage,certified=ok))
    return dict(status='CERTIFIED_INFEASIBLE' if all(x['certified'] for x in rows) else 'INCONCLUSIVE',
        method='single_source_exact_voltage_ratio_discs_v1',input_hash=c['input_hash'],interval_count=bins,
        certified_intervals=sum(x['certified'] for x in rows),max_q_upper=pair(max(unpack(x['q_upper']) for x in rows)),expanded_q_lower=pair(q_lower),intervals=rows,
        scope='Rationalized binary admittance; original P/Q widened1e-3 and voltage1e-6, nodal residual2e-5pu; all original nonzero loads retained.',
        development_qualification='NOT_CERTIFIED_FOR_ENVIRONMENT_USE')

def check_witness(case,witness):
    import sympy as sp
    try:
        c=model(case)
        if witness['input_hash']!=c['input_hash'] or witness['others']!=c['others'] or witness['source']!=c['source']:raise ValueError('INPUT_OR_PARTITION_MISMATCH')
        Z=sp.Matrix([[decode(x) for x in row] for row in witness['inverse_witness']]);n=c['others']
        if Z.shape!=(len(n),len(n)):raise ValueError('INVERSE_WITNESS_SHAPE')
        residual=c['Y'].extract(n,n)*Z-sp.eye(len(n))
        if any(sp.cancel(sp.expand(z))!=0 for z in residual):raise ValueError('EXACT_INVERSE_IDENTITY_FAILED')
        return bounds(c,Z)
    except (ValueError,KeyError,AssertionError,TypeError,IndexError,ZeroDivisionError,OverflowError) as exc:
        return dict(status='REJECTED_WITNESS',reason=str(exc),development_qualification='NOT_CERTIFIED_FOR_ENVIRONMENT_USE')

def construct_witness(case):
    try:
        c=model(case);n=c['others'];Z=c['Y'].extract(n,n).inv(method='DM')
        w=dict(input_hash=c['input_hash'],others=n,source=c['source'],inverse_witness=[[encode(Z[i,j]) for j in range(len(n))] for i in range(len(n))])
        return w,check_witness(case,w)
    except Exception as exc:
        return None,dict(status='INCONCLUSIVE',reason=type(exc).__name__+': '+str(exc),development_qualification='NOT_CERTIFIED_FOR_ENVIRONMENT_USE')
