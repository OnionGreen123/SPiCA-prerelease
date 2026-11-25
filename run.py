"""SPiCA public entrypoint: vidar, forge, idm, robustness."""
import argparse
from pathlib import Path
import runpy,sys
def main():
    root=Path(__file__).resolve().parent;p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('experiment',choices=['vidar','forge','idm','robustness']);args=p.parse_args(sys.argv[1:2]);rest=sys.argv[2:]
    sys.path.insert(0,str(root/'src'))
    if args.experiment=='vidar':
        from vidar_release.cli import main as vidar
        return vidar(rest)
    if args.experiment=='forge':script=root/'experiments/forge/launch.py'
    else:
        if not rest or rest[0] not in ('prepare','run','preflight'):p.error('Choose prepare, run or IDM preflight')
        action=rest.pop(0)
        if action=='preflight' and args.experiment!='idm':p.error('preflight applies to IDM only')
        script=root/'experiments'/args.experiment/('preflight_sim.py' if action=='preflight' else action+'.py')
    sys.path.insert(0,str(script.parent));sys.argv=[str(script),*rest];runpy.run_path(str(script),run_name='__main__')
if __name__=='__main__':main()
