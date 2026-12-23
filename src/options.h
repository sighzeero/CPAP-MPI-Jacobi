#ifndef JACOBI_OPTIONS_H
#define JACOBI_OPTIONS_H
/* Soglie iniziali da calibrare sul cluster, espresse come frazioni.
 * 1.01 disabilita un confronto >=; -0.01 disabilita quello <= per I. */
/* Le decisioni sono globali e concordate tra tutti i rank. */
#define DEFAULT_DENSITY_THRESHOLD 0.50
#define DEFAULT_REMOTE_THRESHOLD 0.60
#define DEFAULT_PEERS_THRESHOLD 0.75
#define DEFAULT_INTERNAL_THRESHOLD 0.10
#define DEFAULT_DENSE_MAX_MB 1024.0

typedef enum { STORAGE_CSR, STORAGE_DENSE, STORAGE_AUTO } storage_mode;
typedef enum { EXCHANGE_HALO, EXCHANGE_ALLGATHERV, EXCHANGE_AUTO } exchange_mode;
typedef struct {
    storage_mode storage;
    exchange_mode exchange;
    double density_threshold, remote_threshold, peers_threshold, internal_threshold;
    double dense_max_mb;
    int iterations, warmup, fixed_iterations, profile, analyze_only, check_residual;
} solver_options;
void solver_options_default(solver_options *options);
int solver_options_parse(solver_options *options, int argc, char **argv, int start);
void solver_options_help(const char *program);
#endif
