"""Follow-up comparison at a shared level law in the overlap of the 4- and 8-bin branches."""
from experiment import *
import experiment
def run(dps):
    m.dps=dps
    out=Path('results'+str(dps));experiment.OUT=out
    traces=list(csv.DictReader(open(out/'traces.csv')))
    table=[];states=[]
    c=M(1720)
    for v in (4,8):
        G=Grid(24,v,1.5)
        F=G.fold(6.98)
        data=[]
        for r in [M('.25'),M('.6')]:
            near=min([x for x in traces if int(x['nv'])==v and M(x['frac'])==r and M(x['evA'])>0],key=lambda x:abs(M(x['c'])-c))
            seed=[M(near[k]) for k in ('aF','aA','bA','z','h')]
            f,s,a,res,x=G.pair(c,r*c,None,seed)
            data.append((r,f,s,a,x))
        mid=(data[0][1].E+data[1][1].E)/2
        for r,f,s,a,x in data:
            row=dict(nv=v,frac=r,c=c,d=c*r,cstar=F.u,EM=f.E,mid=mid,window=data[1][1].E-data[0][1].E)
            for mode in ['cross','mid']:
                if mode=='mid':f,s,a,res,_=G.pair(c,r*c,mid,x)
                E=mid if mode=='mid' else f.E
                st=[check(G,b,c,c*r,tag,E) for tag,b in zip('FSA',[f,s,a])]
                states.extend([dict(nr=24,nv=v,V=1.5,frac=r,mode=mode,c=c,E=E,**q) for q in st])
                diff=st[2]['cost']-st[0]['cost']
                assert st[1]['cost']>max(st[0]['cost'],st[2]['cost'])
                if mode=='cross':assert abs(diff)<M('1e-32')
                else:
                    assert (diff>0)==(r<M('.5'))
                    row.update(diff=diff,uF=f.u,uS=s.u,uA=a.u)
            table.append(row)
            print(v,float(r),float(row['EM']),float(row['window']),float(row['diff']),flush=True)
    save('common',table);save('common_states',states)
if __name__=='__main__':
    import sys
    run(int(sys.argv[1]) if len(sys.argv)>1 else 50)
