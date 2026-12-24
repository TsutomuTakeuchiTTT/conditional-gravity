"""Audit statements in Sections 7 and 8 against the individual records."""
import csv
from collections import defaultdict
from pathlib import Path
def rows(p):
    with open(p) as f:return list(csv.DictReader(f))
def write(p,r):
    with open('results/'+p,'w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(r[0]));w.writeheader();w.writerows(r)
four=defaultdict(dict)
for a in rows('../R1/results/states.csv'):
    if a['family']!='profile' and a['mode']=='fixed':
        assert float(a['c'])==1.202
        four[a['case'],float(a['d'])][a['branch']]=a
assert len(four)==152 and len(set(k[0] for k in four))==76
for s in four.values():
    assert [int(s[b]['negative_E']) for b in 'FSA']==[0,1,0]
    assert abs(float(s['F']['cost'])-float(s['A']['cost']))<1e-13
folds=rows('../R2/results50/folds.csv')
assert len(folds)==9 and all(float(r['L'])>0 and float(r['B3'])<0 for r in folds)
group=defaultdict(list)
for pat in ['states_*.csv','near_*.csv']:
    for file in sorted(Path('../R3/results').glob(pat)):
        for a in rows(file):group[int(a['n']),int(a['v']),int(a['d']),a['tag']].append(a)
assert sum(map(len,group.values()))==250
out=[]
for (n,v,d,tag),g in sorted(group.items()):
    g.sort(key=lambda a:float(a['theta']))
    c=[float(r['cost']) for r in g];idx=[int(r['negative']) for r in g]
    gap=c[-1]-c[0] if len(c)>1 else None
    if tag=='R2':
        if n==24:assert idx==[0,1,0,1,0] and c[-1]<min(c[:4])
        else:assert len(g)==1
    if n>=96 and tag=='fixed':assert idx==[0,1,0]
    if (n>=256 and tag=='test') or (n>=1024 and tag in ['left','right']):
        assert idx==[0,1,0] and (gap>0 if d==430 else gap<0)
    if n==1536 and tag=='test':assert max(float(r['canonical']) for r in (g[0],g[-1]))<0
    out.append(dict(n=n,v=v,d=d,tag=tag,E=g[0]['target'],roots=len(g),indices=' '.join(map(str,idx)),last_minus_first=gap,filled_mass=g[-1]['mass']))
assert len([a for a in out if a['tag']=='fixed' and a['n']>=96])==18
assert len([a for a in out if a['tag'] in ['left','test','right'] and a['n']>=1024])==12
write('ordering.csv',out)
g=rows('results/grids_check.csv');assert len(g)==80 and sum(float(a['trial_cost_decrease'])>1e-12 for a in g)==76
assert sum(float(a['ev1'])<0 for a in g)==4
r=rows('results/crossing.csv');assert len(r)==12
for k in ["C","E"]:
    print(k,max(abs(float(a['fd'+k])/float(a['d'+k])-1) for a in r))
    assert max(abs(float(a['fd'+k])/float(a['d'+k])-1) for a in r)<1e-6
s=[a for a in rows('results/spheres_check.csv') if int(a['order'])==26]
assert len(s)==4 and max(float(a['diff_energy']) for a in s)<1e-8
for a in s:
    assert abs(float(a['label_square'])-1720-int(a['d'])**2/(2*1720))<1e-10
    assert abs(float(a['mean_square'])/float(a['label_square'])-float(a['retained_fraction']))<1.e-12
print('All assertions passed.')
