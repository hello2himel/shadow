import numpy as np
from scipy.linalg import block_diag
# DESI DR2, arXiv:2503.14738v3, Table IV. Row 0 is D_V, then D_M and D_H with errors and correlation.
bao=np.array([[.295,7.942,.075,0,0,0],[.510,13.588,.167,21.863,.425,-.459],[.706,17.351,.177,19.455,.330,-.404],[.934,21.576,.152,17.641,.193,-.416],[1.321,27.601,.318,14.176,.221,-.434],[1.484,30.512,.760,12.817,.516,-.500],[2.33,38.988,.531,8.632,.101,-.431]])
zb=bao[:,0]
B=np.r_[bao[0,1],bao[1:,[1,3]].ravel()]
BC=block_diag(bao[0,2]**2,*[np.array([[a*a,a*b*r],[a*b*r,b*b]]) for a,b,r in bao[1:, [2,4,5]]])
# Riess et al. 1710.00844, Table 6
zs=np.array([.07,.2,.35,.55,.9,1.5])
S=np.array([1.003,.901,.887,.732,.656,.342])
se=np.array([.023,.017,.029,.033,.052,.079])
corr=np.array([[1,0,0,0,0,0],[.39,1,0,0,0,0],[.53,-.14,1,0,0,0],[.37,.37,-.16,1,0,0],[.01,-.08,.17,-.39,1,0],[-.02,-.08,-.07,.15,-.19,1]])
SC=(corr+corr.T-np.eye(6))*np.outer(se,se)
WB=np.linalg.inv(np.linalg.cholesky(BC))
def pred(e,d):
    return np.r_[(zb[0]*d[0]**2/e[0])**(1/3),np.c_[d[1:7],1/e[1:7]].ravel()]

import json
from pathlib import Path
# Wang & Wang (2026), arXiv:2605.19188v1, Appendix B, Tables 5-8.
# For each non-flux-averaged sample the JSON stores z, 100 y and lower
# triangular rows of 10^4 times the covariance, in the published order.
sn=json.loads(Path(__file__).with_name("supernova.json").read_text())
def read(key):
    if key=='Riess':return zs,S,SC
    zz,y,*m=sn[key]
    cov=np.zeros((11,11));cov[np.tril_indices(11)]=np.concatenate(m)
    cov=cov+np.tril(cov,-1).T
    return np.array(zz),np.array(y)/100,cov/10000
def obs(zz,d):
    u=zz/(1+zz)
    return np.log(d/zz)+(.223+.186*u+.245*u*u)*np.log1p(zz)
