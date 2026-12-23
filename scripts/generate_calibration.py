#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Matrici simmetriche strettamente dominanti, per calibrare CSR/denso e halo/Allgatherv."""
from __future__ import print_function
import argparse
import csv
import hashlib
import json
import math
import os
import sys

try:
    irange = xrange
except NameError:
    irange = range


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--sizes', default='512,1024')
    p.add_argument('--densities', default='0.02,0.10,0.40,0.80,1.0', help='Densita fuori diagonale richiesta')
    p.add_argument('--patterns', default='band,random,block')
    p.add_argument('--seed', type=int, default=1)
    p.add_argument('--output', default='big/calibration_train', help='Directory NUOVA')
    args = p.parse_args()
    sizes = [int(x) for x in args.sizes.split(',')]
    densities = [float(x) for x in args.densities.split(',')]
    patterns = args.patterns.split(',')
    if any(n < 2 or n > 10000 for n in sizes):
        p.error('Ordini supportati dal generatore: 2..10000')
    if any(not (0 < d <= 1) for d in densities):
        p.error('Densita richieste: (0,1]')
    if any(x not in ['band', 'random', 'block'] for x in patterns):
        p.error('Pattern: band,random,block')
    if os.path.exists(args.output):
        p.error('La directory output deve essere nuova')
    os.makedirs(args.output)
    rows = []
    for n in sizes:
        for d in densities:
            for pattern in patterns:
                width = max(1, int(math.ceil(d * (n - 1) / 2.0)))
                block = max(2, int(round(1.0 + d * (n - 1))))

                def present(i, j):
                    if d == 1:
                        return True
                    if pattern == 'band':
                        return abs(i - j) <= width
                    if pattern == 'block':
                        return i // block == j // block
                    # Hash simmetrico riproducibile, indipendente dall'ordine di visita.
                    a, b = min(i, j), max(i, j)
                    x = ((a + 1) * 73856093 ^ (b + 1) * 19349663 ^ args.seed * 83492791) & 0xffffffff
                    x ^= x >> 16
                    x = (x * 0x7feb352d) & 0xffffffff
                    x ^= x >> 15
                    x = (x * 0x846ca68b) & 0xffffffff
                    x ^= x >> 16
                    return x / 4294967296.0 < d

                degrees = [0] * n
                edges = 0
                for i in irange(n):
                    for j in irange(i):
                        if present(i, j):
                            degrees[i] += 1
                            degrees[j] += 1
                            edges += 1
                tag = ('%.6f' % d).replace('.', 'p')
                filename = 'n{0}_d{1}_{2}_s{3}.mtx'.format(n, tag, pattern, args.seed)
                path = os.path.join(args.output, filename)
                with open(path, 'w') as f:
                    f.write('%%MatrixMarket matrix coordinate real symmetric\n')
                    f.write('% Synthetic calibration: off-diagonal -1, diagonal degree+1; b=A*1\n')
                    f.write('{0} {0} {1}\n'.format(n, edges + n))
                    for i in irange(n):
                        for j in irange(i):
                            if present(i, j):
                                f.write('{0} {1} -1\n'.format(i + 1, j + 1))
                        f.write('{0} {0} {1}\n'.format(i + 1, degrees[i] + 1))
                h = hashlib.sha256()
                with open(path, 'rb') as f:
                    for chunk in iter(lambda: f.read(1024 * 1024), b''):
                        h.update(chunk)
                rows.append(dict(file=filename, size=n, pattern=pattern, seed=args.seed,
                                 requested_offdiag_density=d, actual_density=(2.0 * edges + n) / (n * n),
                                 nnz=2 * edges + n, sha256=h.hexdigest()))
                print('{0}: densita effettiva={1:.6f}, nnz={2}'.format(path, rows[-1]['actual_density'], rows[-1]['nnz']))
    with open(os.path.join(args.output, 'matrices.json'), 'w') as f:
        json.dump(rows, f, indent=2)
    print('Le densita di band/block sono approssimate: la scelta usa sempre quelle effettive.')
    print('Usare directory e seed diversi per validazione; ogni sistema ha soluzione x=1.')


if __name__ == '__main__':
    main()
