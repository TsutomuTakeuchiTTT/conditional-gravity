import csv
def read(t):
    with open('results/'+t+'.csv') as f:
        return list(csv.DictReader(f))
def span(rows,keys):
    print(len(rows))
    for k in keys.split():
        v=[float(x[k]) for x in rows]
        print(k, min(v),max(v))
if __name__=='__main__':
    f,c,s,h=[read(x) for x in ['folds','comparisons','states','shifts']]
    span(f,'BG_zero BG_other det_aug margin fold_residual')
    span(s,'residual free_slack lambda1 lambda2')
    print('min',min(abs(float(x['lambda1'])) for x in s))
    span(c,'cost_difference absolute_barrier')
    print(max(abs(float(x['cost_difference'])/float(x['absolute_barrier'])) for x in c))
    for fam in [['axis','mixed'],['profile']]:
        span([x for x in f if x['family'] in fam],'cstar Estar beta L B3')
        for i in [0,7,-1]:
            span([x for x in c if x['family'] in fam and int(x['k'])==i],'ratio gap barrier delta')
            span([x for x in h if x['family'] in fam and int(x['k'])==i],'shift relative_error')
    if __import__('os').path.exists('results/switch.csv'):
        w=read('switch')
        span([x for x in w if x['step']=='0'],'width_window difference slope residual')
        for x in w:
            if x['case']=='Q5500' and x['step']=='0':print({k:x[k] for k in list(x.keys())[:18]})
