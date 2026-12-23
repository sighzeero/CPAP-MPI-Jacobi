#include <mpi.h>
#include <stdio.h>
#include <math.h>
#include <stdbool.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include "matrix.h"
#include "jacobi.h"
/* Jacobi distribuito: rappresentazione CSR/densa e scambio halo/Allgatherv.
 * La scelta della comunicazione e' comune a tutti i rank. Il caricamento
 * iniziale e l'analisi delle dipendenze usano CSR; la conversione in denso
 * avviene una sola volta e libera i valori e gli indici CSR.
 */

/* Tempi locali cumulativi in secondi. Nessuna collettiva di profiling nel ciclo. */
enum { PT_SETUP, PT_PACK, PT_POST, PT_INTERNAL, PT_WAIT, PT_UNPACK,
       PT_BOUNDARY, PT_REDUCE, PT_LOOP, PT_GATHER, PT_ALLGATHER, PT_COUNT };
static int profile_enabled;
static double phase_times[PT_COUNT];
static double profile_shape[6];

void jacobi_profile_enable(int enabled)
{
        profile_enabled = enabled;
        for (int i = 0; i < PT_COUNT; ++i) phase_times[i] = 0.0;
}

static double profile_now(void)
{
        return profile_enabled ? MPI_Wtime() : 0.0;
}

static void profile_add(int phase, double begin)
{
        if (profile_enabled) phase_times[phase] += MPI_Wtime() - begin;
}

/* Chiamata collettiva dopo la misura del tempo totale del solver. */
void jacobi_profile_report(int rank, int count)
{
        if (!profile_enabled) return;
        const char *names[PT_COUNT] = {"setup", "pack", "halo_post", "compute_internal",
                "wait_halo", "unpack", "compute_boundary", "allreduce", "loop_total", "gatherv", "allgatherv"};
        const char *shape_names[6] = {"local_rows", "internal_rows", "boundary_rows",
                "send_values_per_exchange", "recv_values_per_exchange", "allreduce_calls"};
        double *all = NULL, *shapes = NULL;
        if (rank == 0) {
                all = malloc((size_t)count * PT_COUNT * sizeof(double));
                shapes = malloc((size_t)count * 6 * sizeof(double));
                if (!all || !shapes) MPI_Abort(MPI_COMM_WORLD, 1);
        }
        MPI_Gather(phase_times, PT_COUNT, MPI_DOUBLE, all, PT_COUNT, MPI_DOUBLE, 0, MPI_COMM_WORLD);
        MPI_Gather(profile_shape, 6, MPI_DOUBLE, shapes, 6, MPI_DOUBLE, 0, MPI_COMM_WORLD);
        if (rank == 0) {
                puts("PROFILE phase min_ms mean_ms max_ms max_rank");
                for (int j = 0; j < PT_COUNT; ++j) {
                        double lo = all[j], hi = all[j], sum = 0.0;
                        int slow = 0;
                        for (int p = 0; p < count; ++p) {
                                double value = all[p * PT_COUNT + j];
                                if (value < lo) lo = value;
                                if (value > hi) { hi = value; slow = p; }
                                sum += value;
                        }
                        printf("PROFILE %s %.6f %.6f %.6f %d\n", names[j],
                               lo * 1000, sum / count * 1000, hi * 1000, slow);
                }
                puts("PROFILE_SHAPE metric min mean max");
                for (int j = 0; j < 6; ++j) {
                        double lo = shapes[j], hi = shapes[j], sum = 0.0;
                        for (int p = 0; p < count; ++p) {
                                double v = shapes[p * 6 + j];
                                if (v < lo) lo = v;
                                if (v > hi) hi = v;
                                sum += v;
                        }
                        printf("PROFILE_SHAPE %s %.0f %.3f %.0f\n", shape_names[j], lo, sum / count, hi);
                }
                for (int p = 0; p < count; ++p) {
                        printf("PROFILE_RANK rank=%d", p);
                        for (int j = 0; j < PT_COUNT; ++j)
                                printf(" %s_ms=%.6f", names[j], all[p * PT_COUNT + j] * 1000);
                        putchar('\n');
                }
                free(all);
                free(shapes);
        }
}

typedef struct
{
        int local_rows;

        // valori da RICEVERE (indici GLOBALI esterni di cui ho bisogno)
        int n_recv;
        int *recv_indices; // ordinati, raggruppati per processo proprietario
        int *recv_counts;  // recv_counts[p] = quanti valori ricevo da p
        int *recv_displs;

        // valori da INVIARE (righe MIE richieste dagli altri)
        int n_send;
        int *send_indices_local; // offset locali (0-based) delle mie righe da impacchettare
        int *send_counts;                // send_counts[p] = quanti valori invio a p
        int *send_displs;

        // righe locali il cui calcolo dipende da almeno un valore esterno
        bool *row_is_boundary;
} halo_plan;

static int cmp_int(const void *a, const void *b)
{
        int ia = *(const int *)a, ib = *(const int *)b;
        return (ia > ib) - (ia < ib);
}

// Ricerca binaria del processo proprietario di un indice globale.
static int find_owner(int global_idx, int *proc_row_start, int process_count)
{
        int lo = 0, hi = process_count;
        while (lo < hi)
        {
                int mid = (lo + hi) / 2;
                if (proc_row_start[mid + 1] <= global_idx)
                        lo = mid + 1;
                else
                        hi = mid;
        }
        return lo;
}

static halo_plan *build_halo_plan(matrix_local *m, int process_num, int process_count)
{
        (void)process_num;

        int row_start = m->row_start;
        int row_end = m->row_end;
        int local_rows = row_end - row_start + 1;
        int local_nnz = m->row_ptr[local_rows];


        // 1) Raccolgo gli indici esterni e marco le righe di confine.
        int *ext_tmp = malloc((local_nnz > 0 ? local_nnz : 1) * sizeof(int));
        int ext_count = 0;
        bool *is_boundary = calloc(local_rows, sizeof(bool));

        for (int i = 0; i < local_rows; i++)
        {
                int s = m->row_ptr[i], e = m->row_ptr[i + 1];
                for (int idx = s; idx < e; idx++)
                {
                        int col = m->col_idx[idx];
                        if (col < row_start || col > row_end)
                        {
                                ext_tmp[ext_count++] = col;
                                is_boundary[i] = true;
                        }
                }
        }

        //--------------------------------------------------------------
        // 2) ordino e deduplico -> recv_indices
        //--------------------------------------------------------------
        qsort(ext_tmp, ext_count, sizeof(int), cmp_int);
        int n_recv = 0;
        for (int i = 0; i < ext_count; i++)
        {
                if (i == 0 || ext_tmp[i] != ext_tmp[i - 1])
                {
                        ext_tmp[n_recv++] = ext_tmp[i];
                }
        }
        int *recv_indices = realloc(ext_tmp, (n_recv > 0 ? n_recv : 1) * sizeof(int));

        //--------------------------------------------------------------
        // 3) raggruppo per processo proprietario (l'array e' ordinato,
        //    quindi i proprietari escono automaticamente in blocchi
        //    contigui e crescenti, essendo proc_row_start monotona)
        //--------------------------------------------------------------
        int *recv_counts = calloc(process_count, sizeof(int));
        for (int i = 0; i < n_recv; i++)
        {
                int owner = find_owner(recv_indices[i], m->proc_row_start, process_count);
                recv_counts[owner]++;
        }
        int *recv_displs = malloc(process_count * sizeof(int));
        recv_displs[0] = 0;
        for (int p = 1; p < process_count; p++)
        {
                recv_displs[p] = recv_displs[p - 1] + recv_counts[p - 1];
        }

        //--------------------------------------------------------------
        // 4) scambio COUNT: dico a ciascun processo quanti valori voglio
        //    da lui (recv_counts), scopro quanti ognuno vuole da me
        //    (send_counts) -- un solo Alltoall, una tantum
        //--------------------------------------------------------------
        int *send_counts = malloc(process_count * sizeof(int));
        MPI_Alltoall(recv_counts, 1, MPI_INT, send_counts, 1, MPI_INT, MPI_COMM_WORLD);

        int *send_displs = malloc(process_count * sizeof(int));
        send_displs[0] = 0;
        for (int p = 1; p < process_count; p++)
        {
                send_displs[p] = send_displs[p - 1] + send_counts[p - 1];
        }
        int n_send = (process_count > 0) ? send_displs[process_count - 1] + send_counts[process_count - 1] : 0;

        //--------------------------------------------------------------
        // 5) scambio INDICI: invio la mia lista di richieste (recv_indices,
        //    gia' raggruppata per proprietario) e ricevo, simmetricamente,
        //    la lista esatta delle MIE righe che ciascun altro processo
        //    vuole da me (send_indices_global)
        //--------------------------------------------------------------
        int *send_indices_global = malloc((n_send > 0 ? n_send : 1) * sizeof(int));
        MPI_Alltoallv(recv_indices, recv_counts, recv_displs, MPI_INT,
                                  send_indices_global, send_counts, send_displs, MPI_INT,
                                  MPI_COMM_WORLD);

        // converto in offset locali (sono per forza righe mie, in [row_start,row_end])
        int *send_indices_local = malloc((n_send > 0 ? n_send : 1) * sizeof(int));
        for (int i = 0; i < n_send; i++)
        {
                send_indices_local[i] = send_indices_global[i] - row_start;
        }
        free(send_indices_global);

        halo_plan *hp = malloc(sizeof(halo_plan));
        hp->local_rows = local_rows;
        hp->n_recv = n_recv;
        hp->recv_indices = recv_indices;
        hp->recv_counts = recv_counts;
        hp->recv_displs = recv_displs;
        hp->n_send = n_send;
        hp->send_indices_local = send_indices_local;
        hp->send_counts = send_counts;
        hp->send_displs = send_displs;
        hp->row_is_boundary = is_boundary;

        return hp;
}

static void halo_plan_destroy(halo_plan *hp)
{
        free(hp->recv_indices);
        free(hp->recv_counts);
        free(hp->recv_displs);
        free(hp->send_indices_local);
        free(hp->send_counts);
        free(hp->send_displs);
        free(hp->row_is_boundary);
        free(hp);
}


static solver_options configuration;
static double execution_times[4]; /* totale misurato, setup, iterazioni, warmup */

void jacobi_solver_configure(const solver_options *options)
{
        configuration = *options;
}

void jacobi_solver_times(double times[4])
{
        memcpy(times, execution_times, sizeof(execution_times));
}

static void *checked_calloc(size_t count, size_t width)
{
        if (width && count > SIZE_MAX / width) MPI_Abort(MPI_COMM_WORLD, 1);
        void *ptr = calloc(count ? count : 1, width);
        if (!ptr) { fprintf(stderr, "Memoria solver insufficiente\n"); MPI_Abort(MPI_COMM_WORLD, 1); }
        return ptr;
}

/* boundary: -1 per tutte le righe, 0 interne, 1 di confine. */
static void compute_rows(matrix_local *m, const halo_plan *hp, int boundary,
                         const double *old, double *next, double sums[2])
{
        int rows = m->row_end - m->row_start + 1;
        if (m->dense) {
                for (int i = 0; i < rows; ++i) {
                        if (boundary >= 0 && hp->row_is_boundary[i] != boundary) continue;
                        const double *row = m->dense + (size_t)i * m->size;
                        double sum = 0.0;
                        /* La diagonale del buffer denso e' zero. */
                        for (unsigned int j = 0; j < m->size; ++j) sum += row[j] * old[j];
                        int gi = m->row_start + i;
                        double value = (m->b[i] - sum) * m->inv_diag[i];
                        next[gi] = value;
                        double diff = value - old[gi];
                        sums[0] += diff * diff;
                        sums[1] += value * value;
                }
        } else {
                for (int i = 0; i < rows; ++i) {
                        if (boundary >= 0 && hp->row_is_boundary[i] != boundary) continue;
                        double sum = 0.0;
                        for (int j = m->row_ptr[i]; j < m->row_ptr[i + 1]; ++j)
                                sum += m->values[j] * old[m->col_idx[j]];
                        int gi = m->row_start + i;
                        double value = (m->b[i] - sum) * m->inv_diag[i];
                        next[gi] = value;
                        double diff = value - old[gi];
                        sums[0] += diff * diff;
                        sums[1] += value * value;
                }
        }
}

static double relative_update(const double sums[2])
{
        if (!isfinite(sums[0]) || !isfinite(sums[1])) return INFINITY;
        return sums[1] > 0 ? sqrt(sums[0] / sums[1]) : (sums[0] == 0 ? 0 : INFINITY);
}

/* Se deve fermarsi, completa comunque la richiesta MPI prima di ritornare. */
static int step(matrix_local *m, halo_plan *hp, int use_allgather,
                int *counts, int *displs, double *old, double *next,
                double *send, double *recv, double local[2], int check,
                int fixed, double *norm, int *failed)
{
        MPI_Request request = MPI_REQUEST_NULL;
        double begin;
        if (use_allgather) {
                begin = profile_now();
                MPI_Allgatherv(MPI_IN_PLACE, 0, MPI_DOUBLE, old, counts, displs,
                               MPI_DOUBLE, MPI_COMM_WORLD);
                profile_add(PT_ALLGATHER, begin);
        } else {
                begin = profile_now();
                for (int i = 0; i < hp->n_send; ++i)
                        send[i] = old[m->row_start + hp->send_indices_local[i]];
                profile_add(PT_PACK, begin);
                begin = profile_now();
                MPI_Ialltoallv(send, hp->send_counts, hp->send_displs, MPI_DOUBLE,
                               recv, hp->recv_counts, hp->recv_displs, MPI_DOUBLE,
                               MPI_COMM_WORLD, &request);
                profile_add(PT_POST, begin);
        }
        if (check) {
                double global[2];
                begin = profile_now();
                MPI_Allreduce(local, global, 2, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
                profile_add(PT_REDUCE, begin);
                if (profile_enabled) profile_shape[5]++;
                *norm = relative_update(global);
                *failed = !isfinite(*norm);
                if (*failed || (!fixed && *norm <= precision)) {
                        if (!use_allgather) {
                                begin = profile_now();
                                MPI_Wait(&request, MPI_STATUS_IGNORE);
                                profile_add(PT_WAIT, begin);
                        }
                        return 1;
                }
        }
        local[0] = local[1] = 0.0;
        if (use_allgather) {
                begin = profile_now();
                compute_rows(m, hp, -1, old, next, local);
                profile_add(PT_BOUNDARY, begin);
        } else {
                begin = profile_now();
                compute_rows(m, hp, 0, old, next, local);
                profile_add(PT_INTERNAL, begin);
                begin = profile_now();
                MPI_Wait(&request, MPI_STATUS_IGNORE);
                profile_add(PT_WAIT, begin);
                begin = profile_now();
                for (int i = 0; i < hp->n_recv; ++i) old[hp->recv_indices[i]] = recv[i];
                profile_add(PT_UNPACK, begin);
                begin = profile_now();
                compute_rows(m, hp, 1, old, next, local);
                profile_add(PT_BOUNDARY, begin);
        }
        return 0;
}

jacobi_result *jacobi_parallel_mpi(matrix_local *m, bool verbose, int rank, int count)
{
        double setup_begin = MPI_Wtime();
        int rows = m->row_end - m->row_start + 1;
        halo_plan *hp = build_halo_plan(m, rank, count);
        int internal = 0, partners = 0;
        for (int i = 0; i < rows; ++i) internal += !hp->row_is_boundary[i];
        for (int p = 0; p < count; ++p) partners += hp->recv_counts[p] > 0 || hp->send_counts[p] > 0;
        double remote = rows > 0 && m->size > (unsigned int)rows ? (double)hp->n_recv / (m->size - rows) : 0;
        double peer_fraction = count > 1 && rows > 0 ? (double)partners / (count - 1) : 0;
        size_t bytes = matrix_dense_bytes(m);
        double local[6] = {m->row_ptr[rows] + (double)rows, internal,
                          hp->n_send, hp->n_recv, (double)rows * m->size, (double)bytes};
        double totals[6], ratios[2] = {remote, peer_fraction}, maxima[2];
        MPI_Allreduce(local, totals, 6, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
        MPI_Allreduce(ratios, maxima, 2, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
        double density = totals[0] / ((double)m->size * m->size);
        double internal_fraction = totals[1] / m->size;
        int feasible = bytes != SIZE_MAX && (double)bytes <= configuration.dense_max_mb * 1024 * 1024;
        int all_feasible;
        MPI_Allreduce(&feasible, &all_feasible, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
        int dense = configuration.storage == STORAGE_DENSE ||
                    (configuration.storage == STORAGE_AUTO && density >= configuration.density_threshold && all_feasible);
        int gather = configuration.exchange == EXCHANGE_ALLGATHERV ||
                     (configuration.exchange == EXCHANGE_AUTO && count > 1 &&
                      (maxima[0] >= configuration.remote_threshold ||
                       (maxima[1] >= configuration.peers_threshold && internal_fraction <= configuration.internal_threshold)));
        if (rank == 0) {
                printf("ANALYSIS density=%.12g remote_max=%.12g peers_max=%.12g internal_fraction=%.12g "
                       "send_values_total=%.0f recv_values_total=%.0f dense_feasible=%d\n",
                       density, maxima[0], maxima[1], internal_fraction, totals[2], totals[3], all_feasible);
                printf("SELECTION storage=%s exchange=%s density_threshold=%.12g remote_threshold=%.12g "
                       "peers_threshold=%.12g internal_threshold=%.12g dense_max_mb=%.12g\n",
                       dense ? "dense" : "csr", gather ? "allgatherv" : "halo", configuration.density_threshold,
                       configuration.remote_threshold, configuration.peers_threshold, configuration.internal_threshold,
                       configuration.dense_max_mb);
        }
        if (configuration.analyze_only) {
                halo_plan_destroy(hp);
                memset(execution_times, 0, sizeof(execution_times));
                return NULL;
        }
        if (dense && !all_feasible) {
                if (rank == 0) fprintf(stderr, "Formato denso oltre --dense-max-mb su almeno un rank; nessuna allocazione effettuata.\n");
                MPI_Abort(MPI_COMM_WORLD, 1);
        }
        if (dense) matrix_local_to_dense(m);
        if (verbose) printf("[rank %d] rows=%d internal=%d recv=%d send=%d storage=%s exchange=%s\n",
                            rank, rows, internal, hp->n_recv, hp->n_send, dense ? "dense" : "csr", gather ? "allgatherv" : "halo");
        int *counts = checked_calloc(count, sizeof(int));
        int *displs = checked_calloc(count, sizeof(int));
        for (int p = 0; p < count; ++p) {
                counts[p] = m->proc_row_start[p + 1] - m->proc_row_start[p];
                displs[p] = m->proc_row_start[p];
        }
        double *xa = checked_calloc(m->size, sizeof(double));
        double *xb = checked_calloc(m->size, sizeof(double));
        double *send = checked_calloc(gather ? 1 : hp->n_send, sizeof(double));
        double *recv = checked_calloc(gather ? 1 : hp->n_recv, sizeof(double));
        double *old = xa, *next = xb;
        execution_times[1] = MPI_Wtime() - setup_begin;
        int saved_profile = profile_enabled;
        profile_enabled = 0;
        double warm_begin = MPI_Wtime();
        double sums[2] = {0, 0}, norm = INFINITY;
        int failed = 0;
        for (int k = 0; k < configuration.warmup; ++k) {
                step(m, hp, gather, counts, displs, old, next, send, recv, sums, 0, 1, &norm, &failed);
                double *tmp = old; old = next; next = tmp;
        }
        if (configuration.warmup) {
                memset(xa, 0, m->size * sizeof(double));
                memset(xb, 0, m->size * sizeof(double));
                MPI_Barrier(MPI_COMM_WORLD);
        }
        old = xa; next = xb; sums[0] = sums[1] = 0; norm = INFINITY;
        execution_times[3] = configuration.warmup ? MPI_Wtime() - warm_begin : 0;
        profile_enabled = saved_profile;
        if (profile_enabled) {
                phase_times[PT_SETUP] = execution_times[1];
                profile_shape[0] = rows; profile_shape[1] = internal; profile_shape[2] = rows - internal;
                profile_shape[3] = gather ? (double)rows * (count - 1) : hp->n_send;
                profile_shape[4] = gather ? (double)m->size - rows : hp->n_recv;
                profile_shape[5] = 0;
        }
        double loop_begin = MPI_Wtime();
        int k = 0;
        while (k < configuration.iterations) {
                int check = k > 0 && k % CONV_CHECK_INTERVAL == 0;
                if (step(m, hp, gather, counts, displs, old, next, send, recv, sums,
                         check, configuration.fixed_iterations, &norm, &failed)) break;
                double *tmp = old; old = next; next = tmp;
                ++k;
                if (verbose && rank == 0 && check) printf("k=%d relative_update=%.12g\n", k, norm);
        }
        /* La riduzione finale controlla l'ultima iterata, anche in modalita' fissa. */
        double global[2], reduce_begin = profile_now();
        MPI_Allreduce(sums, global, 2, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
        profile_add(PT_REDUCE, reduce_begin);
        if (profile_enabled) profile_shape[5]++;
        norm = relative_update(global);
        failed = failed || !isfinite(norm);
        execution_times[2] = MPI_Wtime() - loop_begin;
        if (profile_enabled) phase_times[PT_LOOP] = execution_times[2];
        double *result_vector = rank == 0 ? checked_calloc(m->size, sizeof(double)) : NULL;
        double begin = profile_now();
        MPI_Gatherv(old + m->row_start, rows, MPI_DOUBLE, result_vector, counts, displs,
                    MPI_DOUBLE, 0, MPI_COMM_WORLD);
        profile_add(PT_GATHER, begin);
        jacobi_result *result = NULL;
        if (rank == 0) {
                result = checked_calloc(1, sizeof(jacobi_result));
                result->x = result_vector; result->k = k; result->e = norm;
                result->converged = !failed && norm <= precision;
                result->numerical_failure = failed;
        }
        free(xa); free(xb); free(send); free(recv); free(counts); free(displs);
        halo_plan_destroy(hp);
        execution_times[0] = execution_times[1] + MPI_Wtime() - loop_begin;
        return result;
}

/* Controllo fuori dai timer: la matrice locale usa la rappresentazione selezionata. */
void jacobi_check_residual(matrix_local *m, jacobi_result *result, int rank, int count)
{
        (void)count;
        double *x = rank == 0 ? result->x : checked_calloc(m->size, sizeof(double));
        MPI_Bcast(x, (int)m->size, MPI_DOUBLE, 0, MPI_COMM_WORLD);
        int rows = m->row_end - m->row_start + 1;
        double sums[2] = {0, 0}, global[2];
        for (int i = 0; i < rows; ++i) {
                double value = x[m->row_start + i] / m->inv_diag[i];
                if (m->dense) {
                        const double *row = m->dense + (size_t)i * m->size;
                        for (unsigned int j = 0; j < m->size; ++j) value += row[j] * x[j];
                } else {
                        for (int k = m->row_ptr[i]; k < m->row_ptr[i + 1]; ++k)
                                value += m->values[k] * x[m->col_idx[k]];
                }
                double diff = value - m->b[i];
                sums[0] += diff * diff; sums[1] += m->b[i] * m->b[i];
        }
        MPI_Reduce(sums, global, 2, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
        if (rank == 0) printf("RESIDUAL absolute=%.12g relative=%.12g\n", sqrt(global[0]), relative_update(global));
        else free(x);
}
