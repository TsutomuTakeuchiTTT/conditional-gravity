"""Two neighboring energies on both finest grids, and the soft BG mode."""
from experiment import *
def nearby():
    for n,v in [(1024,512),(1536,512)]:
        for d in (430,1032):
            G=Grid(n,v,1720,d)
            key=f'{n}_{v}_{d}'
            data=np.load(OUT/('dual_'+key+'.npz'))
            xx={};rows=[]
            for E,tag in [(-.5945,'left'),(-.5935,'right')]:
                r=[]
                for j in range(3):
                    x=G.solve(data['test_'+str(j)],E,control='E',tol=8e-14)
                    a=G.diagnostics(x)
                    assert abs(a['E']-E)<1e-11 and a['negative']==int(j==1) and a['ev2']>0
                    r.append(dict(n=n,v=v,d=d,tag=tag,root=j,target=E,**a))
                    xx[tag+'_'+str(j)]=x
                assert r[0]['theta']<0<r[1]['theta']<r[2]['theta']
                assert (r[2]['cost']-r[0]['cost'])*(700-d)>0
                assert r[1]['cost']>max(r[0]['cost'],r[2]['cost'])
                rows.extend(r)
            save('near_'+key,rows)
            np.savez_compressed(OUT/('extra_'+key+'.npz'),**xx)
def critical():
    out=[]
    for n,v in GRIDS:
        # Artificially large threshold only to evaluate the unrestricted BG reference.
        G=Grid(n,v,1e6,250000.)
        def tangent(t):
            x=G.solve(G.bg(6.95),t+np.log(1720/G.c),tol=1e-13)
            F,J,E=G.system(x,'theta',t+np.log(1720/G.c))
            dx=G.lin(J,np.eye(1,len(x),len(x)-1)[0])
            return G.system(x,'E',E)[1][-1][-1]@dx,x,dx,E
        t=brentq(lambda t:tangent(t)[0],-.5,.5,xtol=2e-14)
        der,x,dx,E=tangent(t);c=1720*np.exp(t)
        assert abs(der)<1e-11
        candidates=[(x[0]-x[1],dx[0]-dx[1],'21'),(x[-1]*(G.K[1]-G.K[0]),dx[-1]*(G.K[1]-G.K[0]),'12')]
        gap,dgap,cell=min(candidates)
        # u2=u11 exp(-gap). The tangent is the critical direction at the BG fold.
        margin=-np.expm1(-gap)
        ev=G.diagnostics(x)['ev']
        assert abs(ev)<1e-10
        b=read(f'contacts_{n}_{v}_430')[0]
        mar=-np.expm1(-min(float(b['radial']),float(b['velocity'])))
        out.append(dict(n=n,v=v,theta=t,beta=x[-1],E=E,cstar=c,second=cell,margin=margin,
                        density_gap=c*margin,mode_ratio=np.exp(-gap)*(1-dgap),ev=ev,
                        margin_at_contact=mar,gap_at_contact=1720*mar))
    save('critical',out)
if __name__=='__main__':
    critical()
    nearby()
