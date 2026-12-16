"""Cache split-aligned SEMASIA data on the experiment server only."""
import hashlib
import json
from pathlib import Path
import platform
import numpy as np
import scipy, sklearn, torch, pyarrow
from surface_factorial import load, RESNET, MOBILE, head

ROOT = Path(__file__).resolve().parent


def main():
    versions = {m.__name__: m.__version__ for m in [np, torch, scipy, sklearn, pyarrow]}
    versions['python'] = platform.python_version()
    versions['gpu'] = torch.cuda.get_device_name(0)
    for ds in ['cifar100', 'imagenet-1k']:
        for model in [RESNET, MOBILE]:
            tag = ds+'_'+model.split('.')[0]
            print('loading', tag, versions, flush=True)
            data = load(ds, model)
            def labels(k):
                y = data[k][1]
                return y if ds == 'cifar100' else y//50
            q, temp = head(data['fit'][0], labels('fit'), data['cal'][0], labels('cal'))
            ids = data['test'][2]
            assert np.array_equal(ids, np.load(ROOT.parent/'msa_link_1213'/(tag+'.npz'))['id'])
            meta = dict(dataset=ds, model=model, versions=versions, temperature=float(temp),
                        counts={k:len(v[0]) for k,v in data.items()}, sha256={})
            arrays = {'id':ids, 'test_y':labels('test'), 'fit_y':labels('fit')}
            for k in ['fit', 'val', 'test']:
                x = data[k][0]
                z = np.column_stack((2*np.sqrt(q(x)), np.sqrt(.1)*x)).astype('f')
                arrays[k] = x
                arrays[k+'_z'] = z
            for k,v in arrays.items():
                meta['sha256'][k] = hashlib.sha256(np.ascontiguousarray(v)).hexdigest()
            np.savez(ROOT/(tag+'.tmp.npz'), **arrays)
            (ROOT/(tag+'.tmp.npz')).replace(ROOT/(tag+'.npz'))
            (ROOT/(tag+'.json')).write_text(json.dumps(meta, indent=2))
            print('ready', tag, meta['counts'], temp, flush=True)


if __name__ == '__main__':
    main()
