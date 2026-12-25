"""Build the paper's vector diagrams and plots from the released evidence."""
from pathlib import Path
import csv,statistics
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch,Polygon,FancyArrowPatch,Circle,Rectangle
from matplotlib.lines import Line2D
from matplotlib import font_manager as fm
ROOT=Path(__file__).resolve().parent
OUT=ROOT/'figures';OUT.mkdir(exist_ok=True)
ink='#162F47';grey='#415871';line='#D4DFE7';blue='#0072B2';green='#007864';purple='#684298';rust='#B04812';gold='#89520A'
mpl.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'pdf.fonttype':42,'svg.fonttype':'none','axes.spines.right':False,'axes.spines.top':False,'axes.edgecolor':line,'axes.labelcolor':ink,'text.color':ink,'xtick.color':grey,'ytick.color':grey,'axes.titleweight':'bold','xtick.major.size':0,'ytick.major.size':0,'axes.axisbelow':True,'axes.unicode_minus':True})
def table(n):
    with (ROOT/'evidence'/(n+'.csv')).open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def save(f,name):
    for ext in ['pdf','svg','png']:
        f.savefig(OUT/(name+'.'+ext),dpi=360,facecolor='white',pad_inches=0)
    plt.close(f)
def workflow():
    fig=plt.figure(figsize=(8,4.69))
    a=fig.add_axes([0,0,1,1],xlim=(0,800),ylim=(469,0));a.axis('off')
    def box(x,y,w,h,fc,ec='none',rad=6,lw=.9):
        a.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0,rounding_size='+str(rad),fc=fc,ec=ec,lw=lw))
    def t(x,y,s,col=ink,sz=12.6,b=False,align='center'):
        a.text(x,y,s,color=col,fontsize=sz*.72,ha=align,va='center',weight='bold' if b else 'normal')
    def ar(x,y,u,v,col=grey):
        a.add_patch(FancyArrowPatch((x,y),(u,v),arrowstyle='-|>',mutation_scale=10,lw=1.25,color=col,shrinkA=0,shrinkB=0))
    def path(xs,ys,c=grey):a.plot(xs,ys,lw=1.05,color=c)
    def tile(x,y,c,light):
        for k in [10,5,0]:
            a.add_patch(Polygon([(x,y+k),(x+17,y-7+k),(x+34,y+k),(x+17,y+7+k)],fc=light,ec=c,lw=.8))
    box(1,1,798,40,'#EDF3F8')
    tile(14,16,blue,'#CAE5F6')
    t(59,21,'MATH training pool',ink,14.8,True,'left')
    ar(226,21,252,21)
    t(328,21,'Eligibility rules',ink,13.5,True)
    ar(405,21,430,21)
    t(510,21,'Allocate examples',ink,13.5,True)
    ar(588,21,614,21)
    t(703,21,'LoRA fine-tuning',ink,14,True)
    t(1,58,'1    New examples only',ink,15.5,True,'left')
    t(799,58,'Each comparison changes the selection rule.',grey,12.6,False,'right')
    for x,c,fc,m,name,desc in [(1,blue,'#E6F2FC','M1','Random','All feasible items'),(204,gold,'#FFEDAA','M2','s1 transfer','Uniform subjects'),(407,green,'#DDF4EB','M3','Initial probe','Freeze weights'),(610,purple,'#EEE6FA','M4','Refresh','Current errors W')]:
        box(x,74,188,65,fc)
        t(x+11,92,m,c,16,True,'left');t(x+49,92,name,ink,14.4,True,'left')
        t(x+94,119,desc,grey,13.5)
    for x in [190,393,596]: ar(x,106,x+12,106)
    t(2,159,'2    Split the probe signal',ink,15.2,True,'left')
    t(393,159,'3    Cross the two decisions',ink,15.2,True,'left')
    box(1,174,365,177,'#F3F6F9')
    t(183,191,'Same probe item at two checkpoints',ink,13.8,True)
    t(26,215,'Initial',grey,12,False,'left');t(92,215,'Current',grey,12,False,'left')
    for yy,c,fc,l,lab,sub in [(243,green,'#D7F0E7','W','Persistent error U','Prioritize fresh examples'),(294,rust,'#FBE6DD','C','Regression F','Prioritize earlier examples')]:
        for xx,s in [(42,l),(116,'W')]:
            a.add_patch(Circle((xx,yy),15,fc=fc,ec=c,lw=.9))
            t(xx,yy,s,c,15,True)
        ar(59,yy,99,yy,c)
        t(149,yy-8,lab,c,14,True,'left');t(149,yy+10,sub,ink,12.8,False,'left')
    t(183,331,'C = correct     W = complete, parseable error',grey,12.2)
    ar(367,259,388,259,ink)
    box(393,174,406,177,'#F3F6F9')
    t(453,194,'New / replay',grey,12.6,True)
    t(585,194,'Uniform',ink,13.5,True)
    t(724,194,'Targeted by F',rust,13.5,True)
    for yy,s,sub in [(232,'Fixed','Initial weights'),(309,'Dynamic','Persistent U')]:
        t(453,yy-9,s,green if yy==309 else ink,14,True);t(453,yy+10,sub,grey,12.3)
    for x,y,c,fc,m,sub in [(521,207,blue,'#DDEDF9','M5','Control'),(660,207,rust,'#FBE6DD','M6','Target replay'),(521,284,green,'#D9F2E9','R','Update new'),(660,284,purple,'#E9DDF9','M7','Fusion')]:
        box(x,y,128,51,fc,c if m=='M7' else 'none')
        t(x+64,y+15,m,c,16.3,True);t(x+64,y+35,sub,ink,13)
    ar(585,260,585,282,green);ar(724,260,724,282,green)
    for y in (233,310):ar(649,y,659,y,rust)
    ar(401,353,401,367)
    box(1,369,798,41,ink)
    t(17,389,'All policies', 'white',14,True,'left')
    ar(114,389,143,389,'white')
    t(294,389,'MATH-500  /  Greedy & Pass@k','white',14,True)
    path([444,444],[377,401],'#8BABBD')
    t(620,389,'GSM8K-300  /  Greedy transfer','white',14,True)
    box(1,420,798,48,'#FFF5DF')
    t(13,434,'Separate pilot',gold,14,True,'left')
    t(13,453,'New / replay',grey,12.7,False,'left')
    for xx,lbl,short,review in [(159,'A','Fixed','Uniform'),(313,'B','Refreshed','Uniform'),(473,'C','Fixed','By decline'),(626,'D','Refreshed','By decline')]:
        path([xx-12,xx-12],[428,460],'#DAC79F')
        t(xx,444,lbl,gold,16,True,'left')
        t(xx+25,435,short,ink,13.4,True,'left')
        t(xx+25,453,review,grey,12.6,False,'left')
    save(fig,'workflow')
def curves():
    rows=table('curves')
    fig,axes=plt.subplots(1,3,figsize=(7.5,1.91))
    fig.subplots_adjust(left=.058,right=.992,top=.733,bottom=.19,wspace=.3)
    for idx,(ax,(key,name)) in enumerate(zip(axes,[('accuracy','Dev70 accuracy (%)'),('entropy','Entropy (nats)'),('length','Generated tokens')])):
        for i,(m,c,ls,mark) in enumerate([('M1',grey,'--','o'),('M3',green,'-','s'),('M4',blue,':','^'),('M7',rust,'-.','D')]):
            yy=[statistics.mean(float(r[key]) for r in rows if r['method']==m and int(r['samples'])==n) for n in range(0,491,98)]
            ax.plot(range(6),yy,marker=mark,ms=3.4 if i!=1 else 4.4,lw=1.3,color=c,ls=ls,label=m,markeredgewidth=.45,markeredgecolor='white')
        ax.set_xticks(range(6),['0','98','196','294','392','490'],fontsize=8.3)
        ax.grid(axis='y',color='#DCE6F0',lw=.65)
        ax.set_title(name,fontsize=9.3,pad=5)
        ax.tick_params(axis='y',labelsize=8.5)
    fig.legend(*axes[0].get_legend_handles_labels(),loc='upper center',ncol=4,frameon=False,bbox_to_anchor=(.5,1.026),fontsize=9)
    save(fig,'curves')
def forest():
    records={(r['contrast'],r['metric']):r for r in table('contrasts')}
    names=['M2-M1','M3-M2','M4-M3','M5-M3','M6-M5','R-M5','M7-R','M7-M6','M7-M5','interaction']
    fig,axes=plt.subplots(1,2,figsize=(7.5,2.74))
    fig.subplots_adjust(left=.156,right=.993,bottom=.11,top=.889,wspace=.13)
    for i,(ax,metric,title,color) in enumerate(zip(axes,['math500','pass4'],['Greedy accuracy','Pass@4'],[blue,'#A74510'])):
        ax.set_xlim(-4.6,10.4);ax.set_ylim(9.55,-.6)
        ax.axvline(0,color=grey,lw=.85,ls='--')
        ax.set_xticks([-4,-2,0,2,4,6],['−4','−2','0','+2','+4','+6'])
        ax.grid(axis='x',linewidth=.55,color='#DCE5EB')
        ax.set_yticks([]);ax.spines['left'].set_visible(False)
        for j,label in enumerate(names):
            if j in (1,2,8,9):ax.axhspan(j-.5,j+.5,fc='#EFF5F8',zorder=-1)
            r=records[label,metric]
            mu,lo,hi=[float(r[k]) for k in ['mean_pp','ci_lo','ci_hi']]
            ax.plot([lo,hi],[j,j],color=color,lw=1.6,solid_capstyle='round')
            ax.plot(mu,j,'o' if i==0 else 'D',ms=5.6 if i==0 else 4.6,color=color,mec='white',mew=.5)
            ax.text(6.41,j,f'{mu:+.1f}' if mu else '0.0',va='center',ha='left',color=color,weight='bold',fontsize=8.8)
            if not i:ax.text(-4.93,j,label.replace('-',' − ').capitalize() if j==9 else label.replace('-',' − '),va='center',ha='right',fontsize=9,weight='bold' if j in (1,2,8,9) else 'normal')
        ax.set_xlim(-4.6,8.55)
        ax.set_title(title+' (pp)',fontsize=10,pad=4)
    save(fig,'effects')
if __name__=='__main__':
    workflow();curves();forest()
