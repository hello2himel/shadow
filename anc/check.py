"""Transfer of the old-sample fit to the newer SN summaries, with parameters fixed."""
from fit import *
for k in ['R','LCDM']:
    a=fit(k,'Riess')[0]
    for key in sets[1:]:
        zz,y,C=read(key)
        dy=obs(zz,evaluate(k,a,zz)[1])-y
        print('frozen SN chi2',k,key,dy@np.linalg.solve(C,dy))
    z=np.array([.07,.20])
    d=evaluate(k,a,z)[1]
    ref=np.array([quad(lambda t:1/np.sqrt(.3*(1+t)**3+.7),0,j)[0] for j in z])
    print(k,'delta mu',np.diff(5*np.log10(d/ref)))
for key in sets:
    a=fit('R',key)[0]
    print(key,'q0',extras(a)[0])
