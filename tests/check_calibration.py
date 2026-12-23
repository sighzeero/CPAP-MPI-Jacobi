#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Verifica fitting/holdout con tempi sintetici il cui vincitore e' noto."""
from __future__ import print_function
import csv
import json
import os
import shutil
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODES = [('csr','halo'),('csr','allgatherv'),('dense','halo'),('dense','allgatherv')]
FIELDS = ['status','config','sha256','matrix','processes','nodes','requested_storage',
          'requested_exchange','iterations','warmup','profile','elapsed_ms','iteration_ms',
          'density','remote_max','peers_max','internal_fraction','dense_feasible']


def main():
    folder = tempfile.mkdtemp(prefix='jacobi-threshold-test-')
    try:
        output = open(os.path.join(folder, 'raw.csv'), 'wb') if sys.version_info[0] == 2 else open(os.path.join(folder, 'raw.csv'), 'w', newline='')
        with output as f:
            w = csv.DictWriter(f, fieldnames=FIELDS)
            w.writeheader()
            for i, (density, remote, feasible) in enumerate([(0.1,0.1,1),(0.1,0.9,1),(0.9,0.1,1),(0.9,0.9,1),(0.9,0.9,0)]):
                wanted = ('dense' if density > 0.5 and feasible else 'csr', 'allgatherv' if remote > 0.5 else 'halo')
                for storage, exchange in MODES:
                    if storage == 'dense' and not feasible:
                        continue
                    for repeat in range(3):
                        value = 10 if (storage, exchange) == wanted else 50
                        row = dict(status='ok',config='4:2:ppr:2:node',sha256='input'+str(i),matrix='matrix'+str(i),
                            processes=4,nodes=2,requested_storage=storage,requested_exchange=exchange,
                            iterations=100,warmup=5,profile=0,elapsed_ms=value,iteration_ms=value-1,
                            density=density,remote_max=remote,peers_max=0.25,internal_fraction=0.5,dense_feasible=feasible)
                        w.writerow(row)
        command = [sys.executable, os.path.join(ROOT,'scripts','tune_thresholds.py'),folder,'--margin','0']
        subprocess.check_call(command)
        with open(os.path.join(folder,'thresholds_comparison.csv')) as f:
            rows = list(csv.DictReader(f))
        assert len(rows) == 5
        assert all(float(row['slowdown']) == 1 for row in rows), rows
        subprocess.check_call(command + ['--apply',os.path.join(folder,'thresholds.json')])
        with open(os.path.join(folder,'validation_comparison.csv')) as f:
            assert all(float(row['slowdown']) == 1 for row in csv.DictReader(f))
        assert os.path.isfile(os.path.join(folder,'thresholds_modes.csv'))
        print('OK: fitting, quattro combinazioni, vincolo memoria e holdout senza rifitting')
    finally:
        shutil.rmtree(folder)


if __name__ == '__main__':
    main()
