"""Regenerate the R0 numerical tables, including auxiliary appendix tests."""
from benchmark import Fold, num, vec, m, save, record, A, Model, curvature, levels, newton


def mixed(s):
    e = vec([0,1,num('2.7'),num('4.2')])
    g = vec([35,18,25,22])/100
    theta = vec([45,-20,10])/100
    def kernel(y):
        Q,H = m.zeros(4),m.zeros(6)
        for a,b in enumerate(e):
            v = vec([s[i]*m.exp(y[i]+b*y[3+i]) for i in range(3)]+[s[3]])
            v /= sum(v)
            Q[:,a] = v
            B = g[a]*(m.diag(list(v))-v*v.T)[:3,:3]
            for i in range(2):
                for j in range(2):
                    H[3*i:3*i+3,3*j:3*j+3] += b**(i+j)*B
        return Q,H
    def start(x):
        Q,H = kernel(vec(list(x)+list(theta[:3])))
        return (Q*g-s)[:3],H[:3,:3]
    y = vec(list(newton(start,[0]*3))+list(theta[:3]))
    Q,H = kernel(y)
    w = m.diag(list(e))*g
    p = Q*w
    T = m.zeros(6,2)
    T[3,0],T[4,0],T[5,1] = s[0],-s[0],s[2]
    G = T.T*m.inverse(H)*T
    rows = []
    for h in (num('.004'),num('.002'),num('.001')):
        val,err = 0,0
        for a in (-1,1):
            for b in (-1,1):
                target = p[:3]+h*(T*vec([a,b]))[3:]
                def equations(x):
                    K,B = kernel(x)
                    return vec(list((K*g-s)[:3])+list((K*w)[:3]-target)),B
                z = newton(equations,y)
                err = max(err,m.norm(equations(z)[0],m.inf))
                K = kernel(z)[0]
                val += a*b*sum(g[j]*K[i,j]*m.log(K[i,j]/s[i]) for i in range(4) for j in range(4))
        fd = val/(4*h*h)
        rows.append(dict(h=h,G12=G[0,1],corr=G[0,1]/m.sqrt(G[0,0]*G[1,1]),
                         crossed=fd,abs_error=abs(fd-G[0,1]),residual=err))
    save('volume',rows)


def regular(s,W):
    M = Model(s,[num('.3')]*4,W)
    c = num(10)/9
    y = M.solve(vec(list(s)+[0,0]),fix=(0,c))
    E = M.energy(y[:4])
    J = M.system(y,E)[1]
    v = m.lu_solve(J,m.eye(6)[:,5])
    R = m.inverse(J)[0,0]/s[0]**2
    rows = []
    for d in (num('.35'),num('.75')):
        k = curvature(s[0],c,d)
        law = levels(c,d)
        ratio = 1/(1+R*k)
        for h in map(num,['1e-5','1e-6','1e-7','1e-8','1e-9']):
            f = M.solve(y,E=E+h)
            a = M.solve(M.seed(y,A),E=E-h,active=A,law=law)
            fd = (y[0]-a[0])/(f[0]-y[0])
            rows.append(dict(d=d,E=E,beta=y[5],R=R,kappa=k,etaF=v[0]/s[0],bF=v[5],
                             bA=v[5]-ratio*k*(v[0]/s[0])**2,ratio=ratio,h=h,fd=fd,
                             relative_error=abs(fd/ratio-1),
                             residual=max(M.diagnostics(f,E+h,(),law)[0],M.diagnostics(a,E-h,A,law)[0])))
    save('regular',rows)


def integrate(fun,a,b,N):
    x,w = m.gauss_quadrature(N,'legendre')
    return (b-a)/2*sum(wi*fun((a+b+(b-a)*xi)/2) for xi,wi in zip(x,w))


def compare(F,r):
    d,q,t = r['d'],r['delta'],r['tM']
    f,s,a = r['xF'],r['xS'],r['xA']
    def g(x):
        return F.reduced(x,t)[0]
    def j(x):
        return F.correction(x,q,d)[0]
    rows = []
    for N in [16,24]:
        barrier = integrate(g,f,s,N)
        gap = integrate(g,f,a,N)+integrate(j,q,a,N)
        rows.append(dict(order=N,barrier=barrier,barrier_relative_error=abs(barrier/r['absolute_barrier']-1),
                         cost_difference=gap,relative_to_barrier=abs(gap/barrier)))
    save('quadrature',rows)
    rows = []
    # Include all stationary points explicitly, resolving the narrow active well.
    xs = [q*(-num('.8')+num('1.8')*i/120) for i in range(121)]
    xs += [q*(1+num('.025')*i/40) for i in range(1,41)]
    v0 = F.reduced(f,t)[1]
    for x in sorted(xs+[f,s,a]):
        gx,v,y = F.reduced(x,t)
        jx,J = F.correction(x,q,d) if x>q else (0,0)
        rows.append(dict(x_over_delta=x/q,value=(v+J-v0)/q**3,gradient=(gx+jx)/q**2))
    save('landscape',rows)


def run():
    F = Fold()
    M,y = F.M,F.y
    mixed(M.s)
    regular(M.s,M.W)
    contact,branches,table,shifts,neg,scaling = [],[],[],[],[],[]
    widths = [num('.3'),num('.7')]
    for d in widths:
        k = curvature(F.s,F.c,d)
        law = levels(F.c,d)
        e0 = M.diagnostics(y,F.E,(),law)
        ea = M.diagnostics(M.seed(y,A),F.E,A,law)
        contact.append(dict(d=d,L=F.L,B3=F.B,D=F.D,C4=F.C,E=F.E,beta=y[5],
                            kappa=k,etaA=-F.L/k,a2=F.a2,a3=F.a3(d),limit_barrier=-F.B/12,
                            BG_min=e0[2][0],BG_max=e0[2][1],active_min=ea[2][0],
                            fixed_beta_min=ea[3][0],**{'K'+str(i+1):K for i,K in enumerate(M.K)}))
        for h in map(num,['1e-8','1e-10','1e-12','1e-14']):
            f = F.at(d,0,-h,'F')
            a = F.at(d,0,h,'A')
            scaling.append(dict(d=d,h=h,sqrt_ratio=(f[0]/F.s-F.c)/(-m.sqrt(2*F.L*h/F.B)),
                                linear_ratio=(a[0]/F.s-F.c)/(-F.L*h/k),
                                residual=max(M.diagnostics(f,F.E-h,(),law)[0],M.diagnostics(a,F.E+h,A,law)[0])))
        for i in range(4):
            q = -num('.001')/2**i
            tc,bg = F.contact(q)
            law = levels(F.c+q,d)
            for branch,y0,t in [('F',bg,tc),('A',M.seed(bg,A),tc/2)]:
                z = M.solve(y0,E=F.E+t,active=A,law=law) if branch=='A' else y0
                row = record(M,z,F.E+t,law,branch,d,q)
                row.update(t=t,tc=tc)
                assert row['negative_E']==0
                neg.append(row)
    save('negative',neg)
    save('critical',contact)
    save('scaling',scaling)
    for i in range(8):
        q = num('.001')/2**i
        for d in widths:
            row,states = F.coexist(d,q)
            for b,st in zip('FSA',states):
                gx,v,u = F.reduced(row['x'+b],row['tM'])
                jx,j = F.correction(row['x'+b],q,d) if b=='A' else (0,0)
                st['map_error'] = max(abs(st['u'+str(l+1)]-u[l]/M.s[l]) for l in range(4))
                st['cost_error'] = abs(st['cost']-v-j)
                st['gradient_error'] = abs(gx+jx)
            table.append(row)
            branches.extend(states)
        shift = (table[-2]['tM']-table[-1]['tM'])/q**3
        pred = F.a3(widths[0])-F.a3(widths[1])
        shifts.append(dict(delta=q,shift=shift,limit=pred,relative_error=abs(shift/pred-1)))
        print(m.nstr(q,6),m.nstr(row['ratio'],10),m.nstr(shift,12),flush=True)
    save('coexistence',table)
    save('states',branches)
    save('shift',shifts)
    compare(F,table[1])


if __name__=='__main__':
    m.dps = 55
    run()
