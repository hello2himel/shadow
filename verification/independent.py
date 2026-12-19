import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "anc"))
"""Independent verification using log-redshift evolution and covariance eigendecomposition. Only the data reader is shared with the manuscript."""
from inputs import bao,read
import numpy as np
from scipy.integrate import solve_ivp,quad
from scipy.optimize import least_squares,brentq,root
from scipy.linalg import block_diag
from scipy.stats import chi2,norm
from itertools import combinations
from math import sin,cos,sqrt,pi
import sympy as sy
u,b=sy.symbols('u b')
f=sy.sin(u)-b*(1-sy.cos(u)+sy.sin(2*u)/2)
print('det',sy.factor(sy.Matrix(5,5,lambda i,j:sy.diff(f,u,i+j).subs(u,0)).det(method='berkowitz')))
x=(sqrt(3)-1)/2;print('max',(1+2*x)*sqrt((1-x)/(1+x)))
out=[]
for i,j in combinations(bao[1:],2):
 r=sqrt(j[0]*(2+j[0])/i[0]/(2+i[0]))
 out.append(((i[3]-r*j[3])/np.hypot(i[4],r*j[4]),i[0],j[0]))
print(sorted(out)[-2:],15*norm.sf(max(out)[0]))
def white(C):
 l,v=np.linalg.eigh(C);assert l.min()>0
 return (v/np.sqrt(l)).T
def curve(a):
 p=a[0]
 if len(a)==6:
  h=list(enumerate([1,*a[1:-1]],1))
  return lambda t:sum(v*sin(i*t)/i for i,v in h),lambda t:sum(v*cos(i*t) for i,v in h)
 b=a[1];d=a[-2]
 return lambda t:sin(t)-b*sin(t)*cos(t)+d*(cos(t)-1),lambda t:cos(t)-b*cos(2*t)-d*sin(t)
def model(a,z):
 p=a[0]
 if len(a)==2:
  def rate(y,u):return np.sqrt(1-p-.0000915+p*y**3+.0000915*y**4)
  h=0
 else:
  f,g=curve(a);h=f(p)
  def rate(y,u):return y*np.vectorize(g,otypes=[float])(u)/g(p) if np.ndim(u) else y*g(u)/g(p)
 # x = ln(1+z). du/dx = -f(p)/(g(p)E), dI/dx = exp(x)/E.
 def ode(x,t):
  y=np.exp(x);r=rate(y,t[0])
  return [-h/r/g(p) if h else 0,y/r]
 sol=solve_ivp(ode,[0,np.log1p(max(z))],[p,0],method='DOP853',rtol=1e-12,atol=2e-14,dense_output=True)
 assert sol.success
 u,I=sol.sol(np.log1p(z))
 return rate(z+1,u),I
def fit(name,a0,data=bao):
 z,y,C=read(name)
 w=white(C)
 wb=white(block_diag(data[0,2]**2,*[np.diag([i,j])@np.array([[1,c],[c,1]])@np.diag([i,j]) for i,j,c in data[1:,[2,4,5]]]))
 def residual(a):
  E,I=model(a,np.concatenate((data[:,0],z)))
  BAO=np.r_[(I[0]**2*data[0,0]/E[0])**(1/3),np.stack([I[1:7],1/E[1:7]],axis=1).flatten()]*a[-1]-np.r_[data[0,1],data[1:,1:4:2].flatten()]
  SN=1/E[7:] if len(y)==6 else np.log(I[7:]*(1+z)**np.polyval([.245,.186,.223],z/(1+z))/z)
  return np.r_[wb@BAO,w@(SN-y)]
 opt=least_squares(residual,a0,method='lm',ftol=1e-12,xtol=1e-12)
 a=opt.x;r=opt.fun
 print(name,a,r[:13]@r[:13],r[13:]@r[13:],r@r,chi2.sf(r@r,len(r)-len(a)))
 def jac(fn):return np.stack([(fn(a+t)-fn(a-t))/2e-6 for t in np.eye(len(a))*1e-6],axis=1)
 J=jac(residual);C=np.linalg.inv(J.T@J)
 if name=='PantheonPlus':
  np.save({2:"LCDM",3:"R",4:"Free",6:"Five"}[len(a)],a)
  def forecast(a):
   z=np.array([.2,2.8,4]);e,_=model(a,z)
   return np.r_[29979245800*67.66*315576000/3.0856775814913673e19*(1-e/(1+z)),a[-1]/e]
  G=jac(forecast);print('forecast',forecast(a),np.sqrt(np.diag(G@C@G.T)))
 return a,C,residual
if __name__=='__main__':
 for name in ['Riess','Pantheon','PantheonPlus','Dovekie','Union3']:
  l=fit(name,[.31,29])
  a,C,r=fit(name,[.81,.63,30])
  if name=='Riess':a0=a
  else:print('frozen',np.linalg.norm(r(a0)[13:])**2)
  if name in ['Riess','PantheonPlus']:fit(name,[.8,.64,.64,30])
  if name=='PantheonPlus':
   np.savez('new',a=a,C=C)
   fit(name,[1.89,-.71,.53,-.21,.096,30])
   print('CMB',model(a,np.array([1089.92]))[1]*a[-1])
