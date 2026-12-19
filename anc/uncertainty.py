"""Local Gaussian propagation, refitting the illustrative early law on each draw."""
from early import *
def batch(draws):
    p,b,A=draws.T[:,:,None]
    def f(u):return np.sin(u)-b*(np.sin(2*u)/2+2*np.sin(u/2)**2)
    def g(u):return np.cos(u)-b*(np.cos(2*u)+np.sin(u))
    def ratio(s):
        u=p*s
        for _ in range(7):u-=(f(u)-s*f(p))/g(u)
        assert np.max(abs(f(u)-s*f(p)))<1e-12
        return g(p)/g(u)
    def residual(par):
        K,yc=par.T[:,:,None]
        def integrand(s):
            return ratio(s)/np.sqrt(s*s+K*np.maximum(0,1-s*yc)*(s+aeq))
        def rs(t):
            return t*((integrand(t*X)/np.sqrt(3*(1+680*t*X)))@W)
        def part(s1,s2):
            h=np.log(s2/s1)
            t=s1*np.exp(h*X)
            return np.ravel(h)*((integrand(t)*t)@W)
        I=part(astar,1/yc)+part(1/yc,1.)
        return np.c_[A.ravel()*rs(ad)-1,rs(astar)/(I*theta)-1]
    pars=np.tile([.157,4.],(len(draws),1))
    for i in range(4):
        r=residual(pars)
        J=np.stack([(residual(pars+delta)-r)/1e-6 for delta in 1e-6*np.eye(2)],axis=2)
        pars-=np.linalg.solve(J,r[...,None])[...,0]
    assert abs(residual(pars)).max()<1e-7
    K,yc=pars.T[:,:,None]
    y=1+np.array([.2,2.8,4.])
    eg=np.sqrt(1+K*np.maximum(y-yc,0)*(1+y*aeq))/ratio(1/y)
    return np.c_[K,yc-1,unit*(1-eg),A/(y*eg)]
if __name__=='__main__':
    a,r,cov=fit('R','PantheonPlus')
    assert np.max(abs(batch(a[None,:])[0]-forecast(a)[[0,1,2,3,5,7,8,10]]))<1e-6
    draws=np.random.default_rng(271828).multivariate_normal(a,cov,2048)
    samples=np.vstack([batch(q) for q in np.array_split(draws,16)])
    print('K, zc, drift(.2,2.8,4), DH/rd(.2,2.8,4)')
    print(np.percentile(samples,[16,50,84],axis=0))
    print('fraction zc below maximum fitted redshift',np.mean(samples[:,1]<2.33))
    print('fraction zc below 2.8',np.mean(samples[:,1]<2.8))
