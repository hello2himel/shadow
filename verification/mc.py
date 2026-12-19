import numpy as np
from scipy.special import roots_legendre
v=np.load('new.npz')
samples=np.random.default_rng(271828).multivariate_normal(v['a'],v['C'],2048)
p,b,A=samples.T[:, :, None]
def f(t):return np.sin(t)*(1-b*np.cos(t))-2*b*np.sin(t/2)**2
def g(t):return np.cos(t)-b*(np.sin(t)+np.cos(2*t))
def u(y):
 v=p/y
 for _ in range(10):v-=(f(v)-f(p)/y)/g(v)
 assert abs(f(v)-f(p)/y).max()<1e-13
 return v
X,W=roots_legendre(90);X=(1+X)/2;W/=2
def cal(K,yc):
 uc=u(yc)
 def part(x,y,sound=False,log=False):
  if log:
   h=np.log(y/x);t=x*np.exp(h*X);j=h*t
  else:t=x+(y-x)*X;j=y-x
  a=f(t)/f(p)
  d=j*g(p)/f(p)/np.sqrt(a*a+K*np.maximum(1-a*yc,0)*(a+1/3403))
  if sound:d/=np.sqrt(3*(1+680*a))
  return (d@W)[:,None]
 us=u(1090.92)
 I=part(us,uc,log=True)+part(uc,p)
 return part(0,u(1060.94),True)*A-1,part(0,us,True)/I/.010411-1
K=np.full_like(p,.156);yc=np.full_like(p,4.)
for _ in range(5):
 r,s=cal(K,yc);h=1e-6
 m,n=cal(K+h,yc);o,q=cal(K,yc+h)
 m-=r;n-=s;o-=r;q-=s
 det=m*q-n*o
 K-=h*(q*r-o*s)/det;yc-=h*(m*s-n*r)/det
print(np.max(np.abs(cal(K,yc))))
print(np.percentile(A*g(p)/g(u(3.8))/3.8/np.sqrt(1+K*np.maximum(3.8-yc,0)*(1+3.8/3403)),[16,84]),np.sum(yc<3.8),np.sum(yc<3.33))
