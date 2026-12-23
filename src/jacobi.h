#ifndef JACOBI_H
#define JACOBI_H
#include <stdbool.h>
#include "matrix.h"
#include "options.h"
#define precision 0.00001
#ifndef CONV_CHECK_INTERVAL
#define CONV_CHECK_INTERVAL 10
#endif
#ifndef MAX_ITERATIONS
#define MAX_ITERATIONS 10000
#endif
typedef struct {
    double *x;
    int k;
    double e;
    bool converged;
    double setup_ms, iteration_ms;
    int numerical_failure;
} jacobi_result;
void jacobi_profile_enable(int enabled);
void jacobi_solver_times(double times[4]);
void jacobi_solver_configure(const solver_options *options);
void jacobi_check_residual(matrix_local *m, jacobi_result *result, int rank, int count);
void jacobi_profile_report(int rank, int count);
jacobi_result *jacobi_parallel_mpi(matrix_local *m, bool verbose, int rank, int count);
#endif
