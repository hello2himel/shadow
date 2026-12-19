"""Optional early rotation speed extension. Illustrative calibration, not a CMB likelihood."""
from fit import *
from scipy.optimize import root
astar,ad,aeq=1/1090.92,1/1060.94,1/3403.
def test(a,pars,loading=680.,eq=aeq):
    p,b,A=a
    f,g=curves('R',a)
    strength,yc=pars
    ac=1/yc
    def kernel(t):
        # d(H0 D/c) / d(scale factor), integrated from emission to today
        u=brentq(lambda v:f(v)-t*f(p),0,p,xtol=2e-15)
        return g(p)/g(u)/np.sqrt(t*t+strength*max(0,1-t*yc)*(t+eq))
    def sound(end):
        return quad(lambda t:kernel(t)/np.sqrt(3*(1+loading*t)),0,end,epsabs=1e-12)[0]
    dist=quad(kernel,astar,1,points=[ac],epsabs=1e-11)[0]
    age=quad(lambda t:t*kernel(t),0,1,points=[ac],epsabs=1e-11)[0]
    return np.array([1/sound(ad),sound(astar)/dist,A*dist,age])
def solve(a,loading=680.,eq=aeq):
    def res(pars):
        return test(a,pars,loading,eq)[:2]/np.array([a[-1],theta])-1
    sol=root(res,[.15,6.5])
    assert sol.success and np.max(abs(res(sol.x)))<1e-8
    return sol.x
if __name__=='__main__':
 for key in sets:
    a=fit('R',key)[0]
    for load,eq in ([(680,aeq),(610,aeq),(750,aeq),(680,1/3000),(680,1/3800)] if key=='PantheonPlus' else [(680,aeq)]):
        pars=solve(a,load,eq)
        print(key,load,1/eq,'strength, yc',pars,'A, theta, DM/rd, H0t0',test(a,pars,load,eq))
        v=np.array([4.,5.])
        e=evaluate('R',a,v)[0]*np.sqrt(1+pars[0]*np.maximum(1+v-pars[1],0)*(1+eq*(1+v)))
        print('drift',unit*(1-e/(1+v)),'DH/rd',a[-1]/e)

def forecast(a):
    K,yc=solve(a)
    v=np.array([.2,2.8,3.,4.,5.])
    e=evaluate('R',a,v)[0]*np.sqrt(1+K*np.maximum(1+v-yc,0)*(1+aeq*(1+v)))
    return np.r_[K,yc-1,unit*(1-e/(1+v)),a[-1]/e]
if __name__=='__main__':
    a,res,cov=fit('R','PantheonPlus')
    print('K, z_c, drifts then DH/rd at .2 2.8 3 4 5')
    print(forecast(a))
    print('Local propagation only, unreliable for z near the transition')
    print(propagate(forecast,a,cov))
