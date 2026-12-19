"""Independent checks. Requires Python with SymPy, NumPy and SciPy."""
import sympy as s
u,b=s.symbols('u b',real=True)
f=s.sin(u)-b*(1-s.cos(u)+s.sin(2*u)/2)
H=s.Matrix(5,5,lambda j,k:f.diff(u,int(j+k)).subs(u,0))
print(H, s.factor(H.det()))
assert s.expand(H.det()+1296*b**3*(1+b**2))==0
e=s.Matrix([1,0,1,0,1])
h=s.Matrix([b,1,0,-b/2,-b])
L=lambda t:s.Matrix([[s.cos(t),s.sin(t)],[-s.sin(t),s.cos(t)]])
R=s.diag(L(u),L(2*u),1)
assert s.simplify(R.T*R)==s.eye(5) and e.dot(h)==0 and s.simplify(e.dot(R*h)-f)==0
print('Block projection and rank certificate verified.')

from inputs import bao
import numpy as np
from scipy.stats import norm
from itertools import combinations
z,Y,err=bao[1:, [0,3,4]].T
results=[]
for i,j in combinations(range(len(z)),2):
    ceiling=np.sqrt(z[j]*(2+z[j])/(z[i]*(2+z[i])))
    t=(Y[i]-ceiling*Y[j])/np.hypot(err[i],ceiling*err[j])
    results.append((t,z[i],z[j]))
    print(f'{z[i]:.3f} {z[j]:.3f} B={ceiling:.8f} T={t:.8f}')
t,lo,hi=max(results)
adjusted=min(1,len(results)*norm.sf(t))
assert len(results)==15 and round(t,3)==4.038 and abs(adjusted-.00040433413)<1e-9
print(f'Maximum at {lo}, {hi}. Adjusted one-sided p={adjusted:.10g}')

# Sensitivity of the upper-tail test to the highest-redshift (Ly-alpha) bin.
without_lya = [value for value, zi, zj in results if zj != 2.330]
high = [(zi, zj) for value, zi, zj in results if value > 3.9]
assert len(high) == 2 and all(zj == 2.330 for zi, zj in high)
assert len(without_lya) == 10 and round(max(without_lya), 3) == 0.435
print(f'Without Ly-alpha: {len(without_lya)} pairs, maximum T={max(without_lya):.8f}')
