"""Unqualified development certificate and inverse-free exact witness checker.

The theorem concerns the rationalized binary solver admittance and widened
static operating domain only. This module is not connected to any environment.
"""
from fractions import Fraction as F
from math import isqrt
import numpy as np

def rational(value):
    return F(float(value))

def sqrt_upper(value, digits=30):
    """Exact rational upper enclosure of sqrt(nonnegative rational)."""
    value=F(value);assert value>=0
    scale=10**digits;number=value.numerator*scale*scale;den=value.denominator
    root=isqrt(number//den)
    if root*root*den<number:root+=1
    answer=F(root,scale);assert answer*answer>=value
    return answer

def pair(value):
    return [str(value.numerator),str(value.denominator)]

def unpack(value):
    assert len(value)==2
    return F(int(value[0]),int(value[1]))

def complex_parts(value):
    import sympy as sp
    re,im=sp.re(value),sp.im(value)
    assert re.is_Rational and im.is_Rational
    return F(int(re.p),int(re.q)),F(int(im.p),int(im.q))

def model(case):
    import sympy as sp
    from pypower.ext2int import ext2int
    from pypower.makeYbus import makeYbus
    from gappo_revision.ac_solver import clean_case
    from gappo_revision.cases import matrix_hash
    for key in ('bus','gen','branch','gencost'):
        if not np.isfinite(case[key]).all():raise ValueError('NONFINITE_INPUT')
    m=ext2int(clean_case(case));b,g=m['bus'],m['gen'];real=np.flatnonzero(g[:,9]>=0)
    if not np.isfinite(m['baseMVA']) or m['baseMVA']<100:raise ValueError('OUTSIDE_RESIDUAL_PADDING_BASE_SCOPE')
    if len(real)!=1 or np.any(b[:,2:4]!=0):raise ValueError('OUTSIDE_SINGLE_SOURCE_ZERO_FIXED_LOAD_SCOPE')
    loads=np.flatnonzero(g[:,9]<0)
    if np.any(g[loads,8]!=0) or g[real[0],4]<0:raise ValueError('OUTSIDE_GENERATOR_OR_LOAD_BOUND_SCOPE')
    vmin=[rational(x)-F(1,10**6) for x in b[:,12]]
    if min(vmin)<=0:raise ValueError('NONPOSITIVE_EXPANDED_VMIN')
    source=int(g[real[0],0]);others=[i for i in range(len(b)) if i!=source]
    Y=makeYbus(m['baseMVA'],b,m['branch'])[0].toarray()
    exact=lambda z:sp.Rational(float(z.real))+sp.I*sp.Rational(float(z.imag))
    exact_y=sp.Matrix([[exact(z) for z in row] for row in Y])
    return dict(case=m,b=b,g=g,real=int(real[0]),loads=loads,source=source,others=others,Y=exact_y,vmin=vmin,input_hash=matrix_hash(case))

def check_witness(case,witness):
    """No inverse or numerical solve: verify exact row identities, then a bound."""
    import sympy as sp
    try:
        c=model(case)
        if witness['input_hash']!=c['input_hash']:raise ValueError('INPUT_HASH_MISMATCH')
        if witness['source']!=c['source'] or witness['others']!=c['others']:raise ValueError('BUS_PARTITION_MISMATCH')
        coefficients=[(unpack(x[0]),unpack(x[1])) for x in witness['coefficients']]
        to_sym=lambda a:sp.Rational(a.numerator,a.denominator)
        Y=c['Y'];n=c['others'];s=c['source']
        if len(coefficients)!=len(n):raise ValueError('COEFFICIENT_COUNT_MISMATCH')
        row=sp.Matrix([[to_sym(a)+sp.I*to_sym(b) for a,b in coefficients]])
        difference=row*Y.extract(n,n)-Y.extract([s],n)
        if any(sp.cancel(sp.expand(z))!=0 for z in difference):raise ValueError('EXACT_ROW_IDENTITY_FAILED')
        schur=Y[s,s]-(row*Y.extract(n,[s]))[0]
        actual=complex_parts(schur)
        if actual!=(unpack(witness['schur'][0]),unpack(witness['schur'][1])):raise ValueError('SCHUR_IDENTITY_FAILED')
        base=rational(c['case']['baseMVA']);imax=[F(0) for _ in c['b']]
        for i in c['loads']:
            gen=c['g'][i];bus=int(gen[0])
            p=max(abs(rational(gen[9])-F(1,1000)),abs(rational(gen[8])+F(1,1000)))
            q=max(abs(rational(gen[4])-F(1,1000)),abs(rational(gen[3])+F(1,1000)))
            imax[bus]+=sqrt_upper(p*p+q*q)/base/c['vmin'][bus]
        # A wider nodal complex-power residual domain than 1e-3 MVA at base100.
        for i in range(len(imax)):imax[i]+=F(1,50000)/c['vmin'][i]
        beta=imax[s]+sum(sqrt_upper(a*a+b*b)*imax[i] for i,(a,b) in zip(n,coefficients))
        alpha=-actual[1];minimum=c['vmin'][s]
        factor_upper=alpha*minimum+beta
        q_upper=minimum*factor_upper
        q_lower=(rational(c['g'][c['real'],4])-F(1,1000))/base
        certified=alpha<0 and factor_upper<0 and q_upper<q_lower
        return dict(status='CERTIFIED_INFEASIBLE' if certified else 'INCONCLUSIVE',
                    method='single_source_exact_current_bound_v1',input_hash=c['input_hash'],
                    exact_alpha=pair(alpha),exact_beta_upper=pair(beta),
                    exact_q_upper_at_minimum=pair(q_upper),exact_expanded_q_lower=pair(q_lower),
                    exact_gap=pair(q_upper-q_lower),
                    scope='Rationalized binary admittance; original limits widened P/Q1e-3, voltage1e-6, nodal mismatch2e-5pu. No dynamic stability claim.',
                    development_qualification='NOT_CERTIFIED_FOR_ENVIRONMENT_USE')
    except (ValueError,KeyError,AssertionError,IndexError,TypeError,ZeroDivisionError,OverflowError) as exc:
        return dict(status='REJECTED_WITNESS',reason=str(exc),development_qualification='NOT_CERTIFIED_FOR_ENVIRONMENT_USE')

def construct_witness(case):
    import sympy as sp
    try:
        c=model(case);Y=c['Y'];s=c['source'];n=c['others']
        row=Y.extract([s],n)*Y.extract(n,n).inv(method='DM')
        schur=Y[s,s]-(row*Y.extract(n,[s]))[0]
        encode=lambda z:[pair(a) for a in complex_parts(z)]
        witness=dict(input_hash=c['input_hash'],source=s,others=n,
                     coefficients=[encode(z) for z in row],schur=encode(schur))
        return witness,check_witness(case,witness)
    except Exception as exc:
        return None,dict(status='INCONCLUSIVE',reason=type(exc).__name__+': '+str(exc),development_qualification='NOT_CERTIFIED_FOR_ENVIRONMENT_USE')
