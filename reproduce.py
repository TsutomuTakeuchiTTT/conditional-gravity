"""Run in a disposable copy. The distributed tables stay unchanged."""
from pathlib import Path
import os,sys,subprocess,shutil,hashlib,argparse
root=Path(__file__).resolve().parent
for key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:
    os.environ[key]='1'
os.environ.update(PYTHONDONTWRITEBYTECODE='1',MPLBACKEND='Agg',SOURCE_DATE_EPOCH='1798070400')
if not __debug__ or os.getenv('PYTHONOPTIMIZE'):raise SystemExit('Assertions must be enabled.')
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('mode',choices=['check','figures','legacy','verify','all'])
parser.add_argument('--out',type=Path,help='New output directory, default build/<mode>')
parser.add_argument('--jobs',type=int,default=2,choices=range(1,33),help='R1 to R3 main sweeps')
a=parser.parse_args()
out=(a.out or root/'build'/a.mode).resolve()
work=out/'work'
def verify_files():
    n=0
    for line in (root/'reference.sha256').read_text().splitlines():
        wanted,name=line.split('  ',1)
        actual=hashlib.sha256((root/name).read_bytes()).hexdigest()
        if wanted!=actual:raise ValueError('Checksum mismatch in '+name)
        n+=1
    print('Reference files verified:',n,flush=True)
def run(folder,script,*args):
    print(folder,script,*args,flush=True)
    subprocess.run([sys.executable,'-B',script,*map(str,args)],cwd=work/folder,check=True)
def makecopy():
    if out.exists():raise SystemExit('Output already exists. Choose a new --out directory.')
    if root in out.parents and out.relative_to(root).parts[0]!='build':
        raise SystemExit('Within the repository write under build/ only.')
    out.mkdir(parents=True)
    for x in ['legacy','R1','R2','R3','R4','R5','supplement']:
        shutil.copytree(root/x,work/x,ignore=shutil.ignore_patterns('__pycache__','*.pdf','*.png','.venv','high'))
    shutil.copyfile(root/'check_values.py',work/'check_values.py')
def legacy():
    for f in (work/'legacy/data').iterdir():
        if f.is_file():f.unlink()
    run('legacy','recompute.py')
    if a.mode!='all':run('.','check_values.py',root)
def full():
    for pat in ['R1/R0/results','R1/results','R2/results50','R2/results75','R3/results','R4/results','R5/results']:
        for f in (work/pat).iterdir():
            if f.is_file():f.unlink()
    run('R1/R0','run.py')
    (work/'R1/high').mkdir()
    for d,n in [('R1',55),('R1/high',75)]:
        for s in ['run_r1.py','switch.py']:
            run(d,('../' if n==75 else '')+s,'--precision',n,'--jobs',a.jobs)
    for s in ['exploratory.py','extent.py']:run('R1',s)
    run('R1','audit.py','--high','high')
    for n in [50,75]:
        for s,extra in [('experiment.py',[]),('boundary.py',[]),('boundary.py',['--extension']),('boundary.py',['--radial32'])]:
            run('R2',s,'--dps',n,'--jobs',a.jobs,*extra)
        run('R2','common.py',n)
    run('R2','audit_r2.py')
    run('R3','experiment.py','--jobs',a.jobs)
    for s in ['checks.py','response.py','audit.py']:run('R3',s)
    for s in ['sphere.py','verify.py','width.py']:run('R4',s)
def verify():
    if a.mode!='all':
        for d,s in [('R1','audit.py'),('R2','audit_r2.py'),('R3','audit.py'),('R4','verify.py')]:run(d,s)
    run('R1/R0','check.py')
    for s in ['local.py','check_grids.py','independent_spheres.py','crossing.py','summary.py']:run('R5',s)
    run('.','check_values.py',root)
def plots():
    if a.mode=='figures':run('legacy','code/make_figures.py')
    main=out/'main';sup=out/'supplement'
    main.mkdir();sup.mkdir()
    for f in (work/'legacy').glob('fig*.pdf'):shutil.copy2(f,main)
    if a.mode=='legacy':
        assert len(list(main.glob('*.pdf')))==10
        return
    for d,s in [('R1/R0','figures.py'),('R1','plot_r1.py'),('R2','figures.py'),('R3','figures.py'),('R4','figures.py'),('R4','plotwidth.py')]:run(d,s)
    shutil.copy2(work/'R4/results/R4_width.pdf',main)
    for sub in ['R1/R0','R1','supplement']:
        for f in (work/sub).glob('R?_*.pdf'):shutil.copy2(f,sup)
    shutil.copy2(work/'R1/R0/R0_rows.tex',sup)
    assert len(list(main.glob('*.pdf')))==11 and len(list(sup.glob('*.pdf')))==12
if __name__=='__main__':
    verify_files()
    if a.mode=='check':
        runpath=root/'check_values.py'
        subprocess.run([sys.executable,'-B',runpath,root],cwd=root,check=True)
    else:
        makecopy()
        if a.mode=='all':full()
        if a.mode in ['legacy','verify','all']:legacy()
        if a.mode in ['verify','all']:verify()
        plots()
        print('Outputs in',out)
