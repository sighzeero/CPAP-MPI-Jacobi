#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <errno.h>
#include <limits.h>
#include <math.h>
#include "options.h"
#include "jacobi.h"

void solver_options_default(solver_options *o)
{
    o->storage = STORAGE_CSR;
    o->exchange = EXCHANGE_HALO;
    o->density_threshold = DEFAULT_DENSITY_THRESHOLD;
    o->remote_threshold = DEFAULT_REMOTE_THRESHOLD;
    o->peers_threshold = DEFAULT_PEERS_THRESHOLD;
    o->internal_threshold = DEFAULT_INTERNAL_THRESHOLD;
    o->dense_max_mb = DEFAULT_DENSE_MAX_MB;
    o->iterations = MAX_ITERATIONS;
    o->warmup = o->fixed_iterations = o->profile = o->analyze_only = o->check_residual = 0;
}

static int number(const char *s, double *value)
{
    char *end;
    errno = 0;
    *value = strtod(s, &end);
    return *s && !*end && !errno && isfinite(*value);
}

int solver_options_parse(solver_options *o, int argc, char **argv, int start)
{
    for (int i = start; i < argc; ++i) {
        char *key = argv[i];
        if (!strcmp(key, "--fixed-iterations")) { o->fixed_iterations = 1; continue; }
        if (!strcmp(key, "--profile")) { o->profile = 1; continue; }
        if (!strcmp(key, "--analyze-only")) { o->analyze_only = 1; continue; }
        if (!strcmp(key, "--check-residual")) { o->check_residual = 1; continue; }
        if (i + 1 == argc) { fprintf(stderr, "Valore assente per %s\n", key); return 0; }
        const char *value = argv[++i];
        if (!strcmp(key, "--storage")) {
            if (!strcmp(value, "csr")) o->storage = STORAGE_CSR;
            else if (!strcmp(value, "dense")) o->storage = STORAGE_DENSE;
            else if (!strcmp(value, "auto")) o->storage = STORAGE_AUTO;
            else return 0;
        } else if (!strcmp(key, "--exchange")) {
            if (!strcmp(value, "halo")) o->exchange = EXCHANGE_HALO;
            else if (!strcmp(value, "allgatherv")) o->exchange = EXCHANGE_ALLGATHERV;
            else if (!strcmp(value, "auto")) o->exchange = EXCHANGE_AUTO;
            else return 0;
        } else {
            double v;
            if (!number(value, &v)) return 0;
            if (!strcmp(key, "--iterations") || !strcmp(key, "--warmup")) {
                if (v != floor(v) || v > INT_MAX || v < (!strcmp(key, "--iterations") ? 1 : 0)) return 0;
                if (!strcmp(key, "--iterations")) o->iterations = (int)v;
                else o->warmup = (int)v;
            } else if (!strcmp(key, "--dense-max-mb")) {
                if (v <= 0) return 0;
                o->dense_max_mb = v;
            } else {
                if (v < (!strcmp(key, "--internal-threshold") ? -0.01 : 0) || v > 1.01) return 0;
                if (!strcmp(key, "--density-threshold")) o->density_threshold = v;
                else if (!strcmp(key, "--remote-threshold")) o->remote_threshold = v;
                else if (!strcmp(key, "--peers-threshold")) o->peers_threshold = v;
                else if (!strcmp(key, "--internal-threshold")) o->internal_threshold = v;
                else { fprintf(stderr, "Opzione sconosciuta: %s\n", key); return 0; }
            }
        }
    }
    return 1;
}

void solver_options_help(const char *program)
{
    printf("Uso: %s matrice.mtx M processi verbose(0|1) [opzioni]\n"
           "  --storage csr|dense|auto        default csr\n"
           "  --exchange halo|allgatherv|auto default halo\n"
           "  --density-threshold F          d >= F sceglie dense (default %.2f)\n"
           "  --remote-threshold F           R >= F sceglie Allgatherv (default %.2f)\n"
           "  --peers-threshold F            altrimenti P >= F e I <= soglia (default %.2f)\n"
           "  --internal-threshold F         frazione righe interne (default %.2f)\n"
           "  Soglie: [0,1.01]; I anche -0.01. 1.01 disabilita >=, -0.01 disabilita <=.\n"
           "  --dense-max-mb MB              limite dense per rank (default %.0f MiB)\n"
           "  --iterations N                limite iterazioni (default %d)\n"
           "  --fixed-iterations             ignora arresto anticipato per convergenza\n"
           "  --warmup N                     N passi non misurati; poi riparte da zero\n"
           "  --profile                      timer dettagliati (anche JACOBI_PROFILE=1)\n"
           "  --analyze-only                 stampa statistiche/scelta senza allocare dense\n"
           "  --check-residual               residuo globale fuori dal tempo solver\n",
           program, DEFAULT_DENSITY_THRESHOLD, DEFAULT_REMOTE_THRESHOLD,
           DEFAULT_PEERS_THRESHOLD, DEFAULT_INTERNAL_THRESHOLD, DEFAULT_DENSE_MAX_MB, MAX_ITERATIONS);
}
