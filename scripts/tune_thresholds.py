#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Ricava soglie dai confronti forzati, oppure valuta soglie su una campagna indipendente."""
from __future__ import print_function
import argparse
import collections
import csv
import itertools
import json
import math
import os
import sys

MODES = [('csr', 'halo'), ('csr', 'allgatherv'), ('dense', 'halo'), ('dense', 'allgatherv')]


def median(values):
    ordered = sorted(values)
    n = len(ordered)
    return ordered[n // 2] if n % 2 else (ordered[n // 2-1] + ordered[n // 2]) / 2.0


def candidates(values):
    values = sorted(set(values))
    cuts = [(a + b) / 2.0 for a, b in zip(values, values[1:])]
    if len(cuts) > 18:
        cuts = [cuts[int(i * (len(cuts) - 1) / 17.0)] for i in range(18)]
    return sorted(set([0.0, 1.01] + cuts))


def choose(case, cut):
    storage = 'dense' if case['dense_feasible'] and case['density'] >= cut['density_threshold'] else 'csr'
    gather = case['processes'] > 1 and (case['remote_max'] >= cut['remote_threshold'] or
             (case['peers_max'] >= cut['peers_threshold'] and case['internal_fraction'] <= cut['internal_threshold']))
    return storage, ('allgatherv' if gather else 'halo')


def csv_out(path):
    return open(path, 'wb') if sys.version_info[0] == 2 else open(path, 'w', newline='')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('campaign')
    p.add_argument('--metric', choices=['elapsed_ms', 'iteration_ms'], default='elapsed_ms')
    p.add_argument('--min-repeats', type=int, default=3)
    p.add_argument('--margin', type=float, default=0.03, help='Alternative entro questa frazione dal minimo sono equivalenti per il fitting')
    p.add_argument('--peers-threshold', type=float, default=0.75)
    p.add_argument('--internal-threshold', type=float, default=0.10)
    p.add_argument('--search-context', action='store_true', help='Calibra anche soglie peer/righe interne; piu rischio di overfitting')
    p.add_argument('--apply', help='Valuta un JSON di soglie, senza rifare il fitting (holdout)')
    p.add_argument('--output', help='Prefisso file di output (default: campagna/thresholds o validation)')
    args = p.parse_args()
    if args.min_repeats < 1 or args.margin < 0 or args.margin >= 1:
        p.error('min-repeats o margin non validi')
    prefix = args.output or os.path.join(args.campaign, 'validation' if args.apply else 'thresholds')
    with open(os.path.join(args.campaign, 'raw.csv')) as f:
        rows = list(csv.DictReader(f))
    buckets = collections.defaultdict(lambda: collections.defaultdict(list))
    references = {}
    for row in rows:
        if row['status'] != 'ok' or (row['requested_storage'], row['requested_exchange']) not in MODES:
            continue
        # Non mescolare durate, warmup o profilazioni differenti dello stesso problema.
        key = (row['config'], row['sha256'], row['iterations'], row['warmup'], row['profile'])
        buckets[key][row['requested_storage'], row['requested_exchange']].append(float(row[args.metric]))
        references[key] = row
    groups = collections.defaultdict(list)
    for key, modes in sorted(buckets.items()):
        row = references[key]
        feasible = row['dense_feasible'] == '1'
        required = MODES if feasible else MODES[:2]
        if any(len(modes[mode]) < args.min_repeats for mode in required):
            print('Escluso caso incompleto: {0} {1}'.format(row['matrix'], row['config']))
            continue
        if any(v <= 0 or math.isnan(v) or math.isinf(v) for mode in required for v in modes[mode]):
            raise SystemExit('Tempi non validi')
        case = dict(matrix=row['matrix'], sha256=row['sha256'], processes=int(row['processes']),
                    nodes=int(row['nodes']), config=row['config'], dense_feasible=feasible,
                    iterations=int(row['iterations']), warmup=int(row['warmup']), profile=int(row['profile']))
        for name in ['density', 'remote_max', 'peers_max', 'internal_fraction']:
            case[name] = float(row[name])
        case['times'] = dict((mode, median(modes[mode])) for mode in required)
        case['best'] = min(case['times'].values())
        groups[row['config']].append(case)
    if not groups:
        raise SystemExit('Nessun caso completo; eseguire le quattro combinazioni forzate con abbastanza ripetizioni.')
    model = {'rule': 'dense iff feasible and density>=D; allgatherv iff p>1 and (remote_max>=R or (peers_max>=P and internal_fraction<=I))',
             'metric': args.metric, 'margin': args.margin, 'configurations': {}}
    existing = None
    if args.apply:
        with open(args.apply) as f:
            existing = json.load(f)
    evaluations = []
    summaries = []
    for config, cases in sorted(groups.items()):
        if len(set((c['iterations'], c['warmup'], c['profile']) for c in cases)) > 1:
            raise SystemExit('Durate/warmup/profiling misti per {0}; usare campagne separate.'.format(config))
        if existing:
            if config not in existing['configurations']:
                raise SystemExit('Configurazione non presente nel modello: ' + config)
            cuts = existing['configurations'][config]['thresholds']
        else:
            dvalues = candidates(c['density'] for c in cases)
            rvalues = candidates(c['remote_max'] for c in cases)
            peers = [0.0, 0.5, 0.75, 1.01] if args.search_context else [args.peers_threshold]
            internal = [-0.01, 0.1, 0.5, 1.0] if args.search_context else [args.internal_threshold]
            best = None
            for d, r, peer, ins in itertools.product(dvalues, rvalues, peers, internal):
                candidate = dict(density_threshold=d, remote_threshold=r, peers_threshold=peer, internal_threshold=ins)
                loss = 0.0
                for c in cases:
                    elapsed = c['times'][choose(c, candidate)]
                    # Piccoli vantaggi non guidano il fitting: margine esplicito, non prova statistica.
                    loss += max(0.0, math.log(elapsed / c['best']) - math.log(1 + args.margin))
                distance = abs(d - 0.5) + abs(r - 0.6) + abs(peer - 0.75) + abs(ins - 0.1)
                score = (round(loss, 12), distance)
                if best is None or score < best[0]:
                    best = (score, candidate)
            cuts = best[1]
        for c in cases:
            for mode, value in sorted(c['times'].items()):
                summaries.append(dict(config=config, matrix=c['matrix'], sha256=c['sha256'],
                    storage=mode[0], exchange=mode[1], metric=args.metric, median_ms=value,
                    iterations=c['iterations'], warmup=c['warmup'], profile=c['profile']))
        ratios = []
        for c in cases:
            selected = choose(c, cuts)
            elapsed = c['times'][selected]
            ratio = elapsed / c['best']
            ratios.append(ratio)
            best_mode = min(c['times'], key=c['times'].get)
            evaluations.append(dict(config=config, matrix=c['matrix'], density=c['density'],
                remote_max=c['remote_max'], peers_max=c['peers_max'], internal_fraction=c['internal_fraction'],
                selected_storage=selected[0], selected_exchange=selected[1], predicted_ms=elapsed,
                best_storage=best_mode[0], best_exchange=best_mode[1], best_ms=c['best'], slowdown=ratio))
        mean_ratio = math.exp(sum(math.log(x) for x in ratios) / len(ratios))
        model['configurations'][config] = dict(thresholds=cuts, cases=len(cases),
              geometric_slowdown=mean_ratio, worst_slowdown=max(ratios), iterations=cases[0]['iterations'],
              warmup=cases[0]['warmup'], profile=cases[0]['profile'])
        print('\n{0}: {1} casi, rallentamento geometrico rispetto al migliore = {2:.3f}x, peggiore={3:.3f}x'.format(
              config, len(cases), mean_ratio, max(ratios)))
        print('  ' + ' '.join('--{0} {1:.6g}'.format(k.replace('_', '-'), v) for k,v in sorted(cuts.items())))
        if len(set(c['density'] for c in cases)) < 3 or len(set(c['remote_max'] for c in cases)) < 3:
            print('  ATTENZIONE: copertura limitata di densita/dipendenze; soglie poco determinate.')
    with csv_out(prefix + '_comparison.csv') as f:
        w = csv.DictWriter(f, fieldnames=['config','matrix','density','remote_max','peers_max','internal_fraction',
            'selected_storage','selected_exchange','predicted_ms','best_storage','best_exchange','best_ms','slowdown'])
        w.writeheader();w.writerows(evaluations)
    with csv_out(prefix + '_modes.csv') as f:
        w = csv.DictWriter(f, fieldnames=['config','matrix','sha256','storage','exchange','metric',
            'median_ms','iterations','warmup','profile'])
        w.writeheader(); w.writerows(summaries)
    print('Mediane delle alternative: ' + prefix + '_modes.csv')
    if not args.apply:
        with open(prefix + '.json', 'w') as f:
            json.dump(model, f, indent=2, sort_keys=True)
        print('\nSoglie: ' + prefix + '.json')
    print('Confronto: ' + prefix + '_comparison.csv')
    print('Le soglie sono stime per il cluster/configurazione/durata testati, non universali.')
    if not args.apply:
        print('Validare su matrici/semi/dimensioni non usati nel fitting con --apply e con auto reale.')
    else:
        print('La valutazione usa tempi forzati del holdout; misurare anche auto per il costo reale della scelta.')


if __name__ == '__main__':
    main()
