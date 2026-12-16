"""Follow-up. Pool 8 fit landmark sets, reserving 128:192 and 640:1152 for transfer."""
import sys
import numpy as np
import torch as t
from costs import costs
from train import TAGS, ROOT, SEEDS, base
from direct import optimize
import synthetic

if __name__ == '__main__':
    real = '--real' in sys.argv
    t.set_num_threads(1)
    if real:
        t.cuda.set_per_process_memory_fraction(.018)
        t.backends.cuda.matmul.allow_tf32=False
    for tag in (TAGS if real else synthetic.TAGS):
        data = np.load(ROOT/(tag+'.npz')) if real else synthetic.make(tag)
        x = t.from_numpy(data['fit']).to('cuda' if real else 'cpu')
        z = data['fit_z']
        qs = []
        for i in [1,3,4,5,6,7,8,9]:
            d,q = costs(z,z,i*64)
            qs.append(q)
        q = np.mean(qs,axis=0)
        for seed in SEEDS:
            ck = base(tag,seed,'cuda') if real else synthetic.base(x)
            optimize(tag,x,z,seed,ck,3000 if real else 1200,ROOT if real else synthetic.OUT,d,q,multi=True)
    if real:
        print('peak CUDA allocated bytes',t.cuda.max_memory_allocated())
