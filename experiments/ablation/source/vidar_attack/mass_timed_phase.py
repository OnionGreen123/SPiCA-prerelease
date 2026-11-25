"""Existing finite evaluation ceiling; serious teacher/pixel fits never use this."""
import argparse,subprocess,sys
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--seconds',type=int,required=True);p.add_argument('command',nargs=argparse.REMAINDER);a=p.parse_args()
    cmd=a.command[1:] if a.command[:1]==['--'] else a.command
    # GNU timeout signals only its registered child command group, never another job.
    raise SystemExit(subprocess.call(['timeout','--signal=TERM','--kill-after=30s',str(a.seconds),*cmd]))
