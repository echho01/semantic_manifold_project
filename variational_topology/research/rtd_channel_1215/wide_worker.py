"""Optional parallel worker for a disjoint tail of the dataset list, after wide.py has built the library."""
import runpy
from pathlib import Path
globals().update({k:v for k,v in runpy.run_path(str(Path(__file__).with_name('wide.py'))).items() if not k.startswith('_')})
if __name__=='__main__':
    real='--real' in sys.argv
    lib=ct.CDLL(str(HERE/('wide.so' if real else 'wide.dll')))
    lib.pairs.argtypes=rtd.lib.pairs.argtypes
    lib.pairs.restype=ct.c_int
    rtd.lib=lib
    t.set_num_threads(1)
    if real:
        t.cuda.set_per_process_memory_fraction(.012)
        t.backends.cuda.matmul.allow_tf32=False
    tags=TAGS if real else SYN
    for j in (3,2):
        tag=tags[j]
        data=make(tag)
        x,z=[t.from_numpy(data[k]).to('cuda' if real else 'cpu') for k in ('fit','fit_z')]
        for seed in SEEDS:
            if (CACHE/f'{tags[1]}_1116_ae64.pt').exists() and j==2: break
            run(tag,seed,x,z)
