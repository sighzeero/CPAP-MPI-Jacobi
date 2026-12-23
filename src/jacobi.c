#include <mpi.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <errno.h>
#include "jacobi.h"
#include "timer.h"
#include "results.h"

int main(int argc, char **argv)
{
    int rank, count;
    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &count);
    if (argc == 2 && !strcmp(argv[1], "--help")) {
        if (rank == 0) solver_options_help(argv[0]);
        MPI_Finalize(); return 0;
    }
    solver_options options;
    memset(&options, 0, sizeof(options));
    solver_options_default(&options);
    int valid = argc >= 5;
    if (rank == 0 && valid) {
        char *end;
        errno = 0;
        long declared = strtol(argv[3], &end, 10);
        valid = !strcmp(argv[2], "M") && !errno && *argv[3] && !*end && declared == count &&
                (!strcmp(argv[4], "0") || !strcmp(argv[4], "1"));
        const char *profile = getenv("JACOBI_PROFILE");
        options.profile = profile && !strcmp(profile, "1");
        if (valid) valid = solver_options_parse(&options, argc, argv, 5);
    }
    MPI_Bcast(&valid, 1, MPI_INT, 0, MPI_COMM_WORLD);
    if (!valid) {
        if (rank == 0) solver_options_help(argv[0]);
        MPI_Finalize(); return 1;
    }
    /* Configurazione concordata: nessun rank puo' scegliere collettive diverse. */
    MPI_Bcast(&options, sizeof(options), MPI_BYTE, 0, MPI_COMM_WORLD);
    jacobi_solver_configure(&options);
    jacobi_profile_enable(options.profile);
    int verbose = atoi(argv[4]);
    matrix_local *m = matrix_load_distributed(argv[1], rank, count);
    MPI_Barrier(MPI_COMM_WORLD);
    timer *t = rank == 0 ? start_timer() : NULL;
    double begin = MPI_Wtime();
    jacobi_result *result = jacobi_parallel_mpi(m, verbose, rank, count);
    if (options.analyze_only) {
        matrix_local_destroy(m); free(t);
        MPI_Finalize(); return 0;
    }
    double times[4], maxima[4];
    jacobi_solver_times(times);
    double wall = MPI_Wtime() - begin, max_wall;
    MPI_Reduce(times, maxima, 4, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    MPI_Reduce(&wall, &max_wall, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    /* Verifica e report di profiling esclusi dal tempo solver. */
    if (options.check_residual) jacobi_check_residual(m, result, rank, count);
    int success = 0;
    if (rank == 0) {
        stop_timer(t, false);
        t->timeval_diff = t->timespec_diff = maxima[0] * 1000;
        result->setup_ms = maxima[1] * 1000;
        result->iteration_ms = maxima[2] * 1000;
        success = !result->numerical_failure && isfinite(result->e) &&
                  (result->converged || result->k == options.iterations);
        printf("processes=%d iterations=%d relative_update=%.12g converged=%d elapsed_ms=%.9f\n",
               count, result->k, result->e, result->converged, maxima[0] * 1000);
        printf("BENCH setup_ms=%.9f iteration_ms=%.9f warmup_ms=%.9f wall_ms=%.9f fixed=%d requested_iterations=%d\n",
               result->setup_ms, result->iteration_ms, maxima[3] * 1000, max_wall * 1000,
               options.fixed_iterations, options.iterations);
        if (verbose) {
            printf("Results:");
            for (unsigned int i = 0; i < m->size; ++i) printf(" %.17g", result->x[i]);
            putchar('\n');
        }
        if (success) write_results(t, argv[1], count, 'M', m->size);
        else fprintf(stderr, "Errore numerico: misura esclusa dai risultati.\n");
        if (success && !result->converged)
            fprintf(stderr, "Limite di iterazioni raggiunto: tempo salvato per il benchmark.\n");
        free(result->x); free(result); free(t);
    }
    jacobi_profile_report(rank, count);
    MPI_Bcast(&success, 1, MPI_INT, 0, MPI_COMM_WORLD);
    matrix_local_destroy(m);
    MPI_Finalize();
    return success ? 0 : 2;
}
