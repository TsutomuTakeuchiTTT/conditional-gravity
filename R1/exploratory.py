"""Local solver diagnostics outside the small-offset design. Failure leaves existence undecided."""
from run_r1 import *
m.dps=55
rows=[]
for i in range(5500,5099,-50):
    F,_=construct(('Q'+str(i),'profile',i))
    for c in [num('2.55'),num('2.60')]:
        try:
            r,_=F.coexist(num('.7'),c-F.c)
            status='triplet'
        except (ArithmeticError,ValueError,TypeError,AssertionError) as err:
            status=type(err).__name__+' '+str(err)
        rows.append(dict(q=num(i)/10000,c=c,d=num('.7'),delta=c-F.c,status=status))
save('exploratory',rows)
