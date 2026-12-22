"""Generate a local, reproducible score archive with no source data."""
from pathlib import Path
import argparse
import numpy as np
from scipy.special import softmax


def generate(seed=17):
    rng = np.random.default_rng(seed)
    arrays = {}
    for tag, groups in [('v', 40), ('t', 20)]:
        n = groups * 8
        ids = np.array([f'{tag}{i//8}$_${i%8}' for i in range(n)])
        cls = np.tile([0, 1, 0, 2, 2, 0, 1, 0], groups)
        y = (cls != 0).astype(int)
        signal = 2*y - 1 + rng.normal(0, .45, n)
        arrays['id_'+tag] = ids
        arrays['class_'+tag] = cls
        arrays['y_'+tag] = y
        arrays['mmim_'+tag] = signal + rng.normal(0, .8, n)
        for key in ('mult', 'sft', 'bert'):
            z = signal + rng.normal(0, .75, n)
            logits = np.column_stack([-z, z])
            if key == 'mult':
                logits = logits.astype('float32')
                arrays['mult_logits_'+tag] = logits
            arrays[key+'_'+tag] = softmax(logits, axis=1)
    return arrays


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--seed', type=int, default=17)
    args = parser.parse_args()
    if args.out.suffix != '.npz':
        parser.error('Choose an .npz file')
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open('xb') as stream:
        np.savez_compressed(stream, **generate(args.seed))
