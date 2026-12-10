#!/usr/bin/env python3
"""Create the immutable code/config/data lock. Refuses replacement; never grants scientific approval."""
from common import *

def main():
    paths=[]
    for directory in ['source','scripts','configs','data','provenance','slurm','tests']:
        paths.extend(p for p in (BASE/directory).rglob('*') if p.is_file() and '__pycache__' not in p.parts and p.name!='PACKAGE_LOCK.json')
    dump_new(BASE/'provenance/PACKAGE_LOCK.json',{'files':{str(p.relative_to(BASE)):sha(p) for p in sorted(paths)},'scope':'Source/config/data provenance; release gates checked separately. A changed reviewed version must receive a new lock before a new campaign.'})
if __name__=='__main__':main()
