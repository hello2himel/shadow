import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from early import *
plt.rcParams.update({'font.size':9,'font.family':'DejaVu Sans','axes.spines.top':False,
 'axes.spines.right':False,'axes.edgecolor':'#8395a7','pdf.fonttype':42,'legend.frameon':False,
 'ytick.labelsize':8,'xtick.labelsize':8,'text.color':'#132e48'})
teal,navy,rust='#00796d','#233d64','#b24a24'
a=fit('R','PantheonPlus')[0]
l=fit('LCDM','PantheonPlus')[0]
def panels():
    fig,axs=plt.subplots(1,2,figsize=(7.25,2.95))
    fig.subplots_adjust(left=.065,right=.975,bottom=.20,top=.81,wspace=.24)
    for ax in axs:
        ax.grid(axis='y',alpha=.25)
        ax.axhline(0,color='#98a3af',lw=.7)
    return fig,*axs
def save(fig,path):
    fig.savefig(path+'.pdf',bbox_inches='tight',pad_inches=.04)
    plt.close(fig)
fig,b,c=panels()
z,y,C=read('PantheonPlus')
for ax,n,t in [(b,13,'DESI DR2 distances'),(c,11,'Pantheon+ distances')]:
    ax.set_title(t,loc='left',fontsize=10)
    ax.axhspan(-1,1,color='#ebf2f6',zorder=-3)
    ax.set_ylim(-2.8,2.8)
    ax.set_yticks(np.arange(-2,3))
for k,p,clr,shift,marker,name in [('LCDM',l,navy,-.11,'s','Flat ΛCDM'),('R',a,teal,.11,'o','Rotation')]:
    r1=(p[-1]*pred(*evaluate(k,p,zb))-B)/np.sqrt(np.diag(BC))
    r2=(obs(z,evaluate(k,p,z)[1])-y)/np.sqrt(np.diag(C))
    for ax,r in [(b,r1),(c,r2)]:
        ax.plot(np.arange(len(r))+shift,r,marker,ms=4.5,color=clr,label=name)
b.set_xticks(np.arange(13),['V','M','H','M','H','M','H','M','H','M','H','M','H'])
b.set_xlabel('Distance type, in redshift order')
c.set_xticks(np.arange(11),[f'{i:g}' for i in z],rotation=55)
c.set_xlabel('Redshift')
fig.legend(*b.get_legend_handles_labels(),loc='upper center',bbox_to_anchor=(.5,1.05),ncol=2)
save(fig,'residuals')
fig,b,c=panels()
v=np.linspace(.002,5,501)
K,yc=solve(a)
for ax in [b,c]:
    ax.axvspan(2.33,5,facecolor='#f4f0e7',zorder=-3)
    ax.set_xlabel('Redshift')
    ax.set_xlim(0,5)
b.set_title('Velocity shift  [cm/s in 10 years]',loc='left',fontsize=9.5)
c.set_title('Radial BAO distance relative to ΛCDM',loc='left',fontsize=9.5)
ref=evaluate('LCDM',l,v)[0]
e=evaluate('R',a,v)[0]
hdr=e*np.sqrt(1+K*np.maximum(1+v-yc,0)*(1+aeq*(1+v)))
for E,A,clr,name,ls in [(ref,l[-1],navy,'Flat ΛCDM','-'),(e,a[-1],rust,'Constant speed','--'),(hdr,a[-1],teal,'Faster early rotation','-')]:
    b.plot(v,unit*(1-E/(1+v)),ls,color=clr,label=name,lw=1.9)
    c.plot(v,100*((A/E)/(l[-1]/ref)-1),ls,color=clr,lw=1.9)
c.set_yticks([0,3,6,9,12,15])
c.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(100,decimals=0))
fig.legend(*b.get_legend_handles_labels(),loc='upper center',bbox_to_anchor=(.5,1.08),ncol=3,fontsize=8.5)
save(fig,'forecast')
