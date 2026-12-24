"""Recover the original figure inputs by solving the four-shell problems anew."""
from pathlib import Path
import os, subprocess,sys,shutil,tempfile
root=Path(__file__).resolve().parent
os.chdir(root)
os.environ['MPLBACKEND']='Agg'
out=root/'data'
out.mkdir(exist_ok=True)
def run(name,*args):
    print('Running',name,flush=True)
    subprocess.run([sys.executable,'-B','code/'+name+'.py',*args],check=True,stdout=subprocess.DEVNULL)
with tempfile.TemporaryDirectory() as tmp:
    for name,prefix in [('audit_fixed_energy_contact','regular'),('critical_model','critical'),('audit_unfolding','unfolding')]:
        to=Path(tmp)/prefix
        run(name,'--output-dir',to)
        shutil.copyfile(to/'results.json',out/(prefix+'_results.json'))
        if prefix=='regular':shutil.copyfile(to/'finite_difference_checks.csv',out/'regular_finite_differences.csv')
run('check_selected_identities')
(root/'code/selected_identity_results.json').replace(out/'selected_identity_results_v04.json')
run('level_dual_contact_audit','--output',out/'level_dual_contact_audit.json')
run('prepare_plot_evaluations')
run('prepare_figure_revision')
(root/'provenance').mkdir(exist_ok=True)
run('make_figures')
