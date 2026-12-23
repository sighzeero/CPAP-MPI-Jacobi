#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Confronta modalita forzate o auto a lavoro fisso. Python 2.7/3."""
from __future__ import print_function
import argparse
import csv
import hashlib
import itertools
import json
import math
import os
import random
import re
import shlex
import shutil
import signal
import subprocess
import sys
import threading
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIELDS = ['matrix', 'sha256', 'config', 'processes', 'nodes', 'map_by', 'repeat',
          'requested_storage', 'requested_exchange', 'storage', 'exchange', 'status',
          'iterations', 'warmup', 'elapsed_ms', 'iteration_ms', 'setup_ms', 'warmup_ms',
          'density', 'remote_max', 'peers_max', 'internal_fraction', 'dense_feasible',
          'density_threshold', 'remote_threshold', 'peers_threshold', 'internal_threshold',
          'residual_relative', 'profile', 'directory']
DEFAULTS = dict(density_threshold=0.5, remote_threshold=0.6, peers_threshold=0.75, internal_threshold=0.1)


def csv_open(path):
    return open(path, 'ab') if sys.version_info[0] == 2 else open(path, 'a', newline='')


def run_command(command, cwd, logfile, timeout):
    expired = threading.Event()
    environment = os.environ.copy()
    environment['JACOBI_PROFILE'] = '0'  # Profilazione solo con --profile della campagna.
    with open(logfile, 'w') as log:
        proc = subprocess.Popen(command, cwd=cwd, stdout=log, stderr=subprocess.STDOUT, preexec_fn=os.setsid, env=environment)
        def stop():
            expired.set()
            try:
                os.killpg(proc.pid, signal.SIGTERM)
            except OSError:
                pass
        timer = threading.Timer(timeout, stop)
        timer.start()
        try:
            status = proc.wait()
        finally:
            timer.cancel()
    with open(logfile) as f:
        output = f.read()
    return (124 if expired.is_set() else status), output


def records(output, prefix):
    lines = [line for line in output.splitlines() if line.startswith(prefix)]
    if len(lines) != 1:
        raise ValueError('Attesa una riga {0}, trovate {1}'.format(prefix, len(lines)))
    return dict(re.findall(r'(\w+)=([^\s]+)', lines[0]))


def finite_number(value):
    x = float(value)
    if math.isnan(x) or math.isinf(x):
        raise ValueError('Numero non finito')
    return x


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('matrices', nargs='*')
    parser.add_argument('--matrix-dir')
    parser.add_argument('--configs', default='1:1:slot,2:2:ppr:1:node,4:4:ppr:1:node,8:4:ppr:1:socket,16:4:ppr:2:socket,32:2:ppr:8:socket,48:3:ppr:8:socket,64:4:ppr:8:socket',
                        help='Lista processi:nodi:map_by; es. 16:4:ppr:2:socket')
    parser.add_argument('--storage', choices=['all', 'csr', 'dense', 'auto'], default='all')
    parser.add_argument('--exchange', choices=['all', 'halo', 'allgatherv', 'auto'], default='all')
    parser.add_argument('--iterations', type=int, default=500)
    parser.add_argument('--warmup', type=int, default=20)
    parser.add_argument('--repeats', type=int, default=3)
    parser.add_argument('--dense-max-mb', type=float, default=1024)
    parser.add_argument('--thresholds-file', help='JSON prodotto da tune_thresholds.py')
    for key in DEFAULTS:
        parser.add_argument('--' + key.replace('_', '-'), type=float, default=os.environ.get(key.upper()))
    parser.add_argument('--mpi-flags', default='--mca btl self,vader,openib --bind-to core --report-bindings')
    parser.add_argument('--hostfile-dir', default=os.path.join(ROOT, 'machinefiles'))
    parser.add_argument('--output', default=os.path.join(ROOT, 'results', 'calibration_' + time.strftime('%Y%m%d_%H%M%S')))
    parser.add_argument('--timeout', type=int, default=900, help='Secondi per singolo lancio, non durata campagna')
    parser.add_argument('--seed', type=int, default=1, help='Ordine casuale delle alternative, riproducibile')
    parser.add_argument('--profile', action='store_true')
    parser.add_argument('--local', action='store_true', help='Solo verifiche locali: nessun hostfile, nodes deve essere 1')
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    if args.iterations < 1 or args.warmup < 0 or args.repeats < 1 or args.timeout < 1 or not args.dense_max_mb > 0 or math.isinf(args.dense_max_mb):
        parser.error('Parametri numerici non validi')
    matrices = list(args.matrices)
    if args.matrix_dir:
        directory = os.path.abspath(args.matrix_dir)
        manifest = os.path.join(directory, 'matrices.json')
        if os.path.isfile(manifest):
            with open(manifest) as f:
                matrices += [os.path.join(directory, row['file']) for row in json.load(f)]
        else:
            matrices += [os.path.join(directory, name) for name in sorted(os.listdir(directory))
                         if name.endswith('.mtx') and not name.endswith(('_b.mtx', '_x.mtx'))]
    matrices = sorted(set(os.path.abspath(m) for m in matrices))
    if not matrices or any(not os.path.isfile(m) for m in matrices):
        parser.error('Specificare matrici esistenti o --matrix-dir')
    configs = []
    for raw in args.configs.split(','):
        bits = raw.split(':', 2)
        if len(bits) != 3:
            parser.error('Config attesa processi:nodi:map_by')
        np_, nodes = int(bits[0]), int(bits[1])
        if np_ < 1 or nodes < 1 or (args.local and nodes != 1):
            parser.error('Processi/nodi non validi')
        mf = os.path.abspath(os.path.join(args.hostfile_dir, 'mf_{0}nodes.txt'.format(nodes)))
        if not args.local and not os.path.isfile(mf):
            parser.error('Hostfile mancante: ' + mf)
        configs.append((raw, np_, nodes, bits[2], mf))
    thresholds = {}
    if args.thresholds_file:
        with open(args.thresholds_file) as f:
            thresholds = json.load(f)['configurations']
    # Validare il modello prima di avviare MPI o creare risultati.
    for config, _, _, _, _ in configs:
        if args.thresholds_file and config not in thresholds:
            parser.error('Soglie assenti per configurazione ' + config)
        cuts = dict(DEFAULTS)
        if args.thresholds_file:
            cuts.update(thresholds[config]['thresholds'])
        for key in DEFAULTS:
            if getattr(args, key) is not None:
                cuts[key] = float(getattr(args, key))
            value = float(cuts[key])
            low = -0.01 if key == 'internal_threshold' else 0.0
            if math.isnan(value) or math.isinf(value) or value < low or value > 1.01:
                parser.error('Soglia non valida: ' + key)
    storages = ['csr', 'dense'] if args.storage == 'all' else [args.storage]
    exchanges = ['halo', 'allgatherv'] if args.exchange == 'all' else [args.exchange]
    modes = list(itertools.product(storages, exchanges))
    print('Matrici={0}, configurazioni={1}, alternative={2}, ripetizioni={3}, massimo lanci misurati={4}'.format(
        len(matrices), len(configs), len(modes), args.repeats,
        len(matrices) * len(configs) * len(modes) * args.repeats))
    if args.dry_run:
        for config in configs:
            print('Config {0}'.format(config[0]))
        print('Modalita: ' + str(modes))
        print('Nessuna compilazione, MPI o cartella risultati avviata.')
        return
    if os.path.exists(args.output):
        parser.error('La cartella risultati deve essere nuova')
    os.makedirs(args.output)
    campaign = os.path.abspath(args.output)
    subprocess.check_call(['make', '-C', ROOT])
    # Snapshot del binario e dei sorgenti per evitare cambi durante una campagna.
    snapshot = os.path.join(campaign, 'snapshot')
    os.makedirs(snapshot)
    shutil.copytree(os.path.join(ROOT, 'src'), os.path.join(snapshot, 'src'),
                    ignore=shutil.ignore_patterns('jacobi_mpi_bin', '*.clog2'))
    shutil.copy2(os.path.join(ROOT, 'Makefile'), snapshot)
    binary = os.path.join(snapshot, 'jacobi_mpi_bin')
    shutil.copy2(os.path.join(ROOT, 'src', 'jacobi_mpi_bin'), binary)
    with open(os.path.join(campaign, 'environment.txt'), 'w') as f:
        f.write('CLI: ' + repr(sys.argv) + '\n')
        f.write('Python: ' + sys.version + '\n')
        f.write('BINARY_SHA256: ' + hashlib.sha256(open(binary, 'rb').read()).hexdigest() + '\n')
        subprocess.call(['mpirun', '--version'], stdout=f, stderr=subprocess.STDOUT)
        subprocess.call(['mpicc', '--showme:version'], stdout=f, stderr=subprocess.STDOUT)
    rawcsv = os.path.join(campaign, 'raw.csv')
    with csv_open(rawcsv) as f:
        csv.DictWriter(f, fieldnames=FIELDS).writeheader()
    rng = random.Random(args.seed)
    reference_residual = {}
    total_failures = 0
    for mi, matrix in enumerate(matrices):
        h = hashlib.sha256()
        with open(matrix, 'rb') as f:
            for chunk in iter(lambda: f.read(1024 * 1024), b''):
                h.update(chunk)
        digest = h.hexdigest()
        bfile = matrix[:-4] + '_b.mtx'
        if os.path.isfile(bfile):
            with open(bfile, 'rb') as f:
                for chunk in iter(lambda: f.read(1024 * 1024), b''):
                    h.update(chunk)
            digest = h.hexdigest()
        for config, np_, nodes, mapping, mf in configs:
            label = 'm{0}_p{1}_n{2}_{3}'.format(mi, np_, nodes, len(reference_residual))
            base = os.path.join(campaign, label)
            os.makedirs(base)
            # Hostfile copiato: la campagna non dipende da modifiche successive.
            if not args.local:
                shutil.copy2(mf, os.path.join(base, 'hostfile.txt'))
            mpi = ['mpirun'] + shlex.split(args.mpi_flags) + ['-np', str(np_), '--map-by', mapping]
            if not args.local:
                mpi += ['-machinefile', os.path.join(base, 'hostfile.txt')]
            cuts = dict(DEFAULTS)
            if args.thresholds_file:
                if config not in thresholds:
                    raise SystemExit('Soglie assenti per configurazione ' + config)
                cuts.update(thresholds[config]['thresholds'])
            for key in DEFAULTS:
                if getattr(args, key) is not None:
                    cuts[key] = float(getattr(args, key))
            cutargs = []
            for key, value in sorted(cuts.items()):
                cutargs += ['--' + key.replace('_', '-'), str(value)]
            common = [binary, matrix, 'M', str(np_), '0', '--dense-max-mb', str(args.dense_max_mb)] + cutargs
            # Preflight CSR: ottiene statistiche senza allocare il formato denso.
            status, output = run_command(mpi + common + ['--analyze-only'], base,
                                         os.path.join(base, 'analysis.log'), args.timeout)
            if status:
                raise SystemExit('Analisi fallita: ' + os.path.join(base, 'analysis.log'))
            analysis = records(output, 'ANALYSIS ')
            for repeat in range(1, args.repeats + 1):
                order = list(modes)
                rng.shuffle(order)
                for storage, exchange in order:
                    sub = '{0}_{1}_r{2}'.format(storage, exchange, repeat)
                    folder = os.path.join(base, sub)
                    os.makedirs(os.path.join(folder, 'results'))
                    row = dict((k, '') for k in FIELDS)
                    row.update(matrix=matrix, sha256=digest, config=config, processes=np_, nodes=nodes,
                               map_by=mapping, repeat=repeat, requested_storage=storage,
                               requested_exchange=exchange, iterations=args.iterations, warmup=args.warmup,
                               profile=int(args.profile), directory=os.path.relpath(folder, campaign))
                    row.update(cuts)
                    row.update((k, analysis[k]) for k in ['density', 'remote_max', 'peers_max', 'internal_fraction', 'dense_feasible'])
                    if storage == 'dense' and analysis['dense_feasible'] != '1':
                        row['status'] = 'skipped_dense_memory'
                        print('SKIP dense oltre limite memoria: ' + matrix + ' ' + config)
                    else:
                        command = mpi + common + ['--storage', storage, '--exchange', exchange,
                                  '--iterations', str(args.iterations), '--warmup', str(args.warmup),
                                  '--fixed-iterations', '--check-residual']
                        if args.profile:
                            command += ['--profile']
                        with open(os.path.join(folder, 'command.txt'), 'w') as f:
                            f.write(repr(command) + '\n')
                        print('RUN {0} | {1} | {2}/{3} | {4}/{5}'.format(os.path.basename(matrix), config,
                              storage, exchange, repeat, args.repeats))
                        status, output = run_command(command, folder, os.path.join(folder, 'run.log'), args.timeout)
                        row['status'] = 'ok'
                        try:
                            if status:
                                raise ValueError('Exit code ' + str(status))
                            solver = records(output, 'processes=')
                            bench = records(output, 'BENCH ')
                            choice = records(output, 'SELECTION ')
                            residual = records(output, 'RESIDUAL ')
                            if int(solver['iterations']) != args.iterations or bench['fixed'] != '1':
                                raise ValueError('Numero di iterazioni non confrontabile')
                            for key in ['elapsed_ms']:
                                row[key] = finite_number(solver[key])
                            for key in ['iteration_ms', 'setup_ms', 'warmup_ms']:
                                row[key] = finite_number(bench[key])
                            row['storage'], row['exchange'] = choice['storage'], choice['exchange']
                            row['residual_relative'] = finite_number(residual['relative'])
                            refkey = (digest, config)
                            error = row['residual_relative']
                            if refkey in reference_residual and abs(error-reference_residual[refkey]) > 1e-8 * max(1.0, abs(error), abs(reference_residual[refkey])):
                                raise ValueError('Residuo diverso dalle altre alternative')
                            reference_residual[refkey] = error
                            print('  totale={0:.3f} ms, iterazioni={1:.3f} ms, scelta={2}/{3}'.format(
                                  row['elapsed_ms'], row['iteration_ms'], row['storage'], row['exchange']))
                        except (ValueError, KeyError) as exc:
                            row['status'] = 'failed'
                            total_failures += 1
                            print('  ERRORE {0}; vedere {1}'.format(exc, os.path.join(folder, 'run.log')))
                    with csv_open(rawcsv) as f:
                        csv.DictWriter(f, fieldnames=FIELDS).writerow(row)
    print('Risultati: ' + rawcsv)
    print('Per calibrare: python scripts/tune_thresholds.py ' + campaign)
    if total_failures:
        raise SystemExit('Prove fallite: {0}; escluse dalla calibrazione.'.format(total_failures))


if __name__ == '__main__':
    main()
