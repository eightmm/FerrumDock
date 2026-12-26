"""Offline sensitivity of inter/intra weights. This is post hoc, not model selection evidence."""
import argparse
from pathlib import Path
import numpy as np
from frozen24 import CORE, TERMS, require
from sweep24 import BLENDS, csvfile, scores


def main(data, output):
    z = np.load(data)
    x, ids, hit = z['x'], z['ids'], z['rmsd'] <= 2
    require(z['terms'].tolist() == TERMS and (ids >= 0).all(), 'invalid features')
    rows = []
    for name in ('G1', 'metal_strain'):
        for inter in BLENDS:
            for ratio in (0., .25, .5, .75, 1., 1.25, 1.5, 2.):
                for intra in BLENDS if ratio else [0.]:
                    w = CORE.copy()
                    w[:4] = 1-inter, ratio*(1-intra), inter, ratio*intra
                    if name == 'metal_strain':
                        w[TERMS.index('metal_coord')] = 1.125
                        w[TERMS.index('torsion_strain')] = .0625
                    s = scores(x, ids >= 0, w[None, :])[0]
                    ranks = np.argsort(s, axis=1, kind='stable')[:, :9]
                    ok = np.take_along_axis(hit, ranks, axis=1)
                    rows.append([name, *w[:4], *[ok[:, :k].any(axis=1).sum() for k in (1, 3, 9)]])
        print(name, max((r for r in rows if r[0] == name), key=lambda r: r[5]))
    csvfile(output, ['model', *TERMS[:4], 'sym1', 'sym3', 'sym9'], rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('data', type=Path)
    parser.add_argument('output', type=Path)
    main(**vars(parser.parse_args()))
