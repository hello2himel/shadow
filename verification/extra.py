from independent import *
from scipy.interpolate import CubicSpline
from scipy.special import roots_legendre
v=np.load('new.npz');a=v['a'];C=v['C']
for label in ["LCDM","R","Free","Five"]:
 t=np.load(label+".npy")
 knots=read('PantheonPlus')[0]
 z=np.linspace(.000001,2.27,6000)
 def sn(z):
  return np.log(model(t,z)[1]/z)+np.polyval([.245,.186,.223],z/(1+z))*np.log1p(z)
 err=5/np.log(10)*(CubicSpline(np.r_[0,knots],np.r_[0,sn(knots)],bc_type='natural')(z)-sn(z))
 print(label,'max error mag',abs(err).max(),z[abs(err).argmax()],'below 1',max(abs(err[z<1])))
 if len(t)>2:print('min derivative',min(map(curve(t)[1],np.linspace(0,t[0],10001))))
def calc(a,eq):
 f,g=curve(a);p,_,A=a
 def u(y):return brentq(lambda t:f(t)-f(p)/y,0,p,xtol=1e-16)
 def func(par,full=False):
  K,yc=par
  def kern(t):
   s=f(t)/f(p)
   return g(p)/f(p)/sqrt(s*s+K*max(1-yc*s,0)*(s+1/eq))
  def sound(y):return quad(lambda t:kern(t)/sqrt(3+2040*f(t)/f(p)),0,u(y),epsrel=1e-12)[0]
  I=quad(kern,u(1090.92),p,points=[u(yc)],epsrel=1e-12)[0]
  if full:
   E=5*g(u(5))/g(p)*sqrt(1+K*(5-yc)*(1+5/eq))
   return I*A,29979245800*67.66*315576000/3.0856775814913673e19*(1-E/5),A/E
  return [A*sound(1060.94)-1,sound(1090.92)/I/.010411-1]
 q=root(func,[.16,4]);print(eq,q.x,func(q.x,True))
for eq in [3000,3403,3800]:calc(a,eq)
print('without Ly',max(i for i in out if i[2]!=2.33))
print('correlation stress')
for rho in [-1,-.5,-.1,0,.1]:
 i,j=bao[4],bao[6];r=np.sqrt(((1+j[0])**2-1)/((1+i[0])**2-1))
 T=(i[3]-r*j[3])/sqrt(i[4]**2+(r*j[4])**2-2*r*rho*i[4]*j[4])
 print(rho,T,15*norm.sf(T))
