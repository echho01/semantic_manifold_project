"""Build the two CPU-only cone reducers for the assignment experiments with g++."""
from pathlib import Path
import subprocess, sys
here=Path(__file__).resolve().parents[1]/'variational_topology/research/rtd_channel_1215'
source=(here/'cone.cpp').read_text(encoding='utf8')
win=sys.platform=='win32'
for name in ('cone','wide'):
    code=source
    if name=='wide':
        code=code.replace('choose[40]','choose[66]').replace('n>36','n>64 || (n>36 && md>1)')
    dest=here/(name+('.dll' if win else '.so'))
    if dest.exists():
        print('Using existing',dest)
        continue
    subprocess.run(['g++','-O3','-std=c++17','-shared','-static' if win else '-fPIC',
                    '-x','c++','-','-o',dest.name],cwd=here,input=code,text=True,check=True)
