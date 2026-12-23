#!/usr/bin/env python
# -*- coding: utf-8 -*-
from __future__ import print_function
import itertools
import math
import os
import re
import shlex
import shutil
import signal
import subprocess
import sys
import tempfile
import threading

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BIN = os.path.join(ROOT, 'src', 'jacobi_mpi_bin')
DIRECT = '--direct' in sys.argv
RANKS = [1] if DIRECT else [1, 2, 4]


def run(matrix, ranks, flags, cwd, expected_status=0):
    command = [BIN, matrix, 'M', str(ranks), '1'] + flags
    if not DIRECT:
        command = ['mpirun'] + shlex.split(os.environ.get('MPI_TEST_FLAGS', '--bind-to none')) + ['-np', str(ranks)] + command
    proc = subprocess.Popen(command, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            universal_newlines=True, preexec_fn=os.setsid)
    def stop():
        try:
            os.killpg(proc.pid, signal.SIGTERM)
        except OSError:
            pass
    timer = threading.Timer(45, stop)
    timer.start()
    try:
        output = proc.communicate()[0]
    finally:
        timer.cancel()
    if proc.returncode != expected_status:
        raise AssertionError('{0}\nstatus={1}\n{2}'.format(command, proc.returncode, output))
    return output


def values(output):
    line = next(l for l in output.splitlines() if l.startswith('Results:'))
    return [float(v) for v in line.split(':', 1)[1].split()]


def write_matrix(folder, name, a, x, zero_rhs=False):
    path = os.path.join(folder, name + '.mtx')
    n = len(a)
    with open(path, 'w') as f:
        entries = [(i,j,a[i][j]) for i in range(n) for j in range(n) if a[i][j] != 0]
        f.write('%%MatrixMarket matrix coordinate real general\n')
        f.write('{0} {0} {1}\n'.format(n, len(entries)))
        for i,j,v in entries:
            f.write('{0} {1} {2:.17g}\n'.format(i+1, j+1, v))
    rhs = [0.0 if zero_rhs else sum(v*y for v,y in zip(row,x)) for row in a]
    with open(path[:-4] + '_b.mtx', 'w') as f:
        f.write('{0} 1\n'.format(n))
        for b in rhs:
            f.write('{0:.17g}\n'.format(b))
    return path, rhs


def main():
    folder = tempfile.mkdtemp(prefix='jacobi-options-')
    try:
        os.mkdir(os.path.join(folder,'results'))
        sparse = [[12.0 if i==j else -0.5 if j in [(i+1)%11,(i+7)%11] else 0 for j in range(11)] for i in range(11)]
        dense = [[20.0 if i==j else -0.1*(1+(i+j)%3) for j in range(11)] for i in range(11)]
        diagonal = [[4.0 if i==j else 0 for j in range(3)] for i in range(3)]
        cases = [('sparse',sparse,False),('dense',dense,False),('diagonal',diagonal,False),('zero',sparse,True)]
        for name,a,zero in cases:
            expected = [0.0 if zero else float(i+1) for i in range(len(a))]
            path,rhs = write_matrix(folder,name,a,expected,zero)
            for ranks in RANKS:
                fixed_reference = None
                for storage,exchange in itertools.product(['csr','dense'],['halo','allgatherv']):
                    mode=['--storage',storage,'--exchange',exchange]
                    output=run(path,ranks,mode+['--check-residual'],folder)
                    x=values(output)
                    error=max(abs(v-e) for v,e in zip(x,expected))
                    residual=max(abs(sum(v*y for v,y in zip(row,x))-b) for row,b in zip(a,rhs))
                    assert error<1e-4 and residual<1e-3,(name,ranks,mode,error,residual,output)
                    fixed=run(path,ranks,mode+['--iterations','7','--fixed-iterations','--warmup','3','--profile','--check-residual'],folder)
                    assert 'iterations=7 ' in fixed and 'PROFILE allgatherv' in fixed
                    actual=values(fixed)
                    if fixed_reference is None:
                        fixed_reference=actual
                    assert max(abs(v-e) for v,e in zip(actual,fixed_reference))<1e-10
                    if exchange=='allgatherv':
                        assert re.search(r'PROFILE wait_halo 0\.000000 0\.000000 0\.000000',fixed)
                auto=run(path,ranks,['--storage','auto','--exchange','auto','--density-threshold','0','--remote-threshold','0','--iterations','7','--fixed-iterations'],folder)
                assert 'SELECTION storage=dense exchange='+('allgatherv' if ranks>1 else 'halo') in auto
                assert max(abs(v-e) for v,e in zip(values(auto),fixed_reference))<1e-10
                fallback=run(path,ranks,['--storage','auto','--exchange','auto','--density-threshold','0','--dense-max-mb','0.000001','--iterations','7','--fixed-iterations'],folder)
                assert 'SELECTION storage=csr' in fallback
                print('OK {0}, rank={1}: 4 combinazioni, auto, memoria, warmup e iterazioni fisse'.format(name,ranks))
        # Il generatore esistente salva soltanto il triangolo simmetrico.
        symmetric=os.path.join(ROOT,'big','test10.mtx')
        for mode in itertools.product(['csr','dense'],['halo','allgatherv']):
            x=values(run(symmetric,RANKS[-1],['--storage',mode[0],'--exchange',mode[1]],folder))
            assert max(abs(v-1) for v in x)<1e-4
        analysis=run(symmetric,RANKS[-1],['--storage','dense','--dense-max-mb','0.000001','--analyze-only'],folder)
        assert 'dense_feasible=0' in analysis and 'Results:' not in analysis
        invalid=run(symmetric,1,['--density-threshold','nan'],folder,1)
        assert 'Uso:' in invalid
        # Divergenza/overflow numerico resta un errore, anche a lavoro fisso.
        bad=[[1e-200,1e200],[1e200,1e-200]]
        path,_=write_matrix(folder,'bad',bad,[1,1])
        output=run(path,RANKS[-1],['--storage','dense','--exchange','allgatherv','--fixed-iterations','--iterations','3'],folder,2)
        assert 'Errore numerico' in output
        print('OK formato simmetrico, analyze-only, opzioni non valide, errori numerici.')
    finally:
        shutil.rmtree(folder)


if __name__=='__main__':
    main()
