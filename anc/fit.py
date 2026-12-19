"""Rigid rotation fit. Run in the source folder. No downloads required."""
import csv
import numpy as np
from scipy.optimize import least_squares,brentq
from scipy.integrate import quad
from scipy.stats import chi2
from inputs import zb,B,WB,BC,read,pred,obs
X,W=np.polynomial.legendre.leggauss(64)
X=(1+X)/2
W=W/2
H0=67.66/3.0856775814913673e19
unit=29979245800.*H0*10*365.25*86400
yr=365.25*86400
theta=.010411
sets=['Riess','Pantheon','PantheonPlus','Dovekie','Union3']
start={'LCDM':[.30,30.],'R':[.80,.64,30.],'Free':[.78,.645,.64,30.],
       'Five':[1.78,-.725,.538,-.218,.093,30.]}
def curves(k,a):
    p,b=a[:2]
    if k=='Five':
        n=np.arange(1,6)
        c=np.r_[1.,a[1:5]]
        return (lambda t:np.sin(np.asarray(t)[...,None]*n)@(c/n),
                lambda t:np.cos(np.asarray(t)[...,None]*n)@c)
    c=b if k=='R' else a[2]
    return (lambda t:np.sin(t)-.5*b*np.sin(2*t)-2*c*np.sin(t/2)**2,
            lambda t:np.cos(t)-b*np.cos(2*t)-c*np.sin(t))
def evaluate(k,a,z):
    """Dimensionless expansion rate and transverse distance."""
    z=np.atleast_1d(z).astype(float)
    if k=='LCDM':
        def E(t):return np.sqrt(1+a[0]*((1+t)**3-1)+9.15e-5*((1+t)**4-1))
        return E(z),z*((1/E(z[:,None]*X))@W)
    f,g=curves(k,a)
    p=a[0]
    v=f(p)/(1+z)
    lo=np.zeros_like(z)
    hi=lo+p
    for _ in range(51):
        u=(lo+hi)/2
        take=f(u)<v
        lo=np.where(take,u,lo)
        hi=np.where(take,hi,u)
    u=(lo+hi)/2
    I=g(p)*(p-u)*((1/f(u[:,None]+(p-u[:,None])*X))@W)
    return (1+z)*g(u)/g(p),I
def predict(k,a,zt):
    e,d=evaluate(k,a,zt)
    return np.r_[unit*(1-e/(1+zt)),a[-1]/e,a[-1]*d]
def fit(k,key,omit=-1,initial=None):
    zz,y,C=read(key)
    ws=np.linalg.inv(np.linalg.cholesky(C))
    z=np.r_[zb,zz]
    keep=np.repeat(np.arange(7),[1,2,2,2,2,2,2])!=omit
    def residual(a):
        e,d=evaluate(k,a,z)
        rb=(WB@(a[-1]*pred(e,d)-B))[keep]
        rs=ws@((1/e[7:] if key=='Riess' else obs(zz,d[7:]))-y)
        return np.r_[rb,rs]
    bounds={'R':([.05,0,15],[1.55,.84,50]),'LCDM':([.05,15],[.7,50])}
    q=least_squares(residual,start[k] if initial is None else initial,
                    bounds=bounds.get(k,(-np.inf,np.inf)),jac='3-point',
                    diff_step=2e-5,ftol=1e-12,xtol=1e-12,max_nfev=300)
    assert q.success
    if k!='LCDM':
        f,g=curves(k,q.x)
        grid=np.linspace(0,q.x[0],4097)
        assert np.min(g(grid))>0 and q.x[0]>0
    return q.x,q.fun,np.linalg.inv(q.jac.T@q.jac)
def propagate(fn,a,cov):
    J=np.array([(fn(a+da)-fn(a-da))/2e-6 for da in np.eye(len(a))*1e-6]).T
    return np.sqrt(np.diag(J@cov@J.T))
def extras(a):
    p,b,A=a
    f,g=curves('R',a)
    q0=-f(p)*(-np.sin(p)+b*(2*np.sin(2*p)-np.cos(p)))/g(p)**2
    return np.array([q0,p*g(p)/f(p),f(np.pi/2)/f(p),(np.pi/2-p)*g(p)/f(p),
                     unit*(1-g(0)/g(p)),g(p)/f(p)/H0/(1e9*yr)*p])
def cmb(a):
    f,g=curves('R',a)
    p,b,A=a
    def dist(z):
        lo=brentq(lambda u:f(u)-f(p)/(1+z),0,p,xtol=1e-15)
        return A*g(p)*quad(lambda u:1/f(u),lo,p,epsabs=1e-11,epsrel=1e-12)[0]
    return np.array([dist(1089.92),brentq(lambda z:dist(z)-1/theta,4,200)])
def verify(a):
    p,b,A=a
    f,g=curves('R',a)
    zcheck=np.array([.07,.295,.934,1.5,2.33,4,5])
    e,d=evaluate('R',a,zcheck)
    def one(v):
        u=brentq(lambda t:f(t)-f(p)/(1+v),0,p,xtol=1e-15)
        return g(p)/((1+v)*g(u))
    independent=np.array([quad(one,0,v,epsrel=1e-11,epsabs=1e-12)[0] for v in zcheck])
    assert np.max(abs(independent-d))<1e-10
    h=np.array([b,1,0,-b/2,-b])
    evec=np.array([1,0,1,0,1.])
    def block(t):
        return np.array([[np.cos(t),np.sin(t)],[-np.sin(t),np.cos(t)]])
    from scipy.linalg import block_diag
    for t in np.linspace(0,np.pi/2,200):
        R=block_diag(block(t),block(2*t),1)
        assert abs(evec@R@h-f(t))<1e-14
        assert np.allclose(R.T@R,np.eye(5),atol=1e-14)
    print('Distance and projection checks passed. Max integral error',max(abs(d-independent)))
def run():
    zt=np.array([.1,.2,.5,1.,2.,2.33,2.8,3.,4.,5.])
    with open('fits.csv','w',newline='') as h,open('predictions.csv','w',newline='') as m:
        w,r=csv.writer(h),csv.writer(m)
        w.writerow(['sample','model','shape_params','A','chi2_BAO','chi2_SN','total','dof','nominal_p','AIC_without_constant'])
        r.writerow(['sample','model','z','dv_cm_s_per_decade','dv_error','DH_rd','DH_error','DM_rd','DM_error'])
        for key in sets:
            for k in start:
                a,res,cov=fit(k,key)
                c=res@res
                df=len(res)-len(a)
                w.writerow([key,k,' '.join('%.9f'%v for v in a[:-1]),a[-1],sum(res[:13]**2),sum(res[13:]**2),c,df,chi2.sf(c,df),c+2*len(a)])
                fn=lambda t:predict(k,t,zt)
                y=fn(a).reshape(3,-1)
                err=propagate(fn,a,cov).reshape(3,-1)
                for i,v in enumerate(zt):
                    r.writerow([key,k,v,*np.c_[y[:,i],err[:,i]].ravel()])
                if key=='PantheonPlus' and k in ['R','LCDM']:
                    print(k,a,'local SE',np.sqrt(np.diag(cov)))
                    print('Covariance',cov)
                    print('z, drift, sigma, DH, sigma, DM, sigma')
                    print(np.c_[zt,y[0],err[0],y[1],err[1],y[2],err[2]])
                    if k=='R':
                        verify(a)
                        print('q0, H0t0, amax, H0dt, drift infinity, age in Gyr',extras(a),propagate(extras,a,cov))
                        print('CMB conditional test DM/rd, crossing z',cmb(a),propagate(cmb,a,cov))
                        print('SN control points and predictions')
                        zz,yy,C=read(key)
                        print(np.c_[zz,yy,obs(zz,evaluate(k,a,zz)[1]),np.sqrt(np.diag(C))])
                        print('DESI input, prediction, marginal residual')
                        model=a[-1]*pred(*evaluate(k,a,zb))
                        print(np.c_[B,model,(model-B)/np.sqrt(np.diag(BC))])
    with open('omit.csv','w',newline='') as h:
        w=csv.writer(h)
        w.writerow(['model','omitted_z','drift4','DH4','DM4','heldout_chi2'])
        for k in ['R','LCDM']:
            for j,z0 in enumerate(zb):
                a,res,cov=fit(k,'PantheonPlus',omit=j)
                v=WB@(a[-1]*pred(*evaluate(k,a,zb))-B)
                sel=np.repeat(np.arange(7),[1,2,2,2,2,2,2])==j
                w.writerow([k,z0,*predict(k,a,np.array([4.])),sum(v[sel]**2)])
    print('All checks passed.')
if __name__=='__main__':run()
