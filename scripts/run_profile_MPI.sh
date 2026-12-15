#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
REPEATS="${REPEATS:-3}"
[[ "$REPEATS" =~ ^[1-9][0-9]*$ ]] || { echo 'REPEATS deve essere positivo.' >&2; exit 1; }
DRY_RUN=0
if [[ "${1:-}" == --dry-run ]]; then DRY_RUN=1; shift; fi
[[ "$#" -gt 0 ]] || set -- ecology2 dense_3000
MATRICES=()
for REQUEST in "$@"; do
    if [[ -f "$REQUEST" ]]; then MATRIX="$REQUEST"
    elif [[ -f "$ROOT/$REQUEST" ]]; then MATRIX="$ROOT/$REQUEST"
    else
        NAME="$(basename "$REQUEST")"
        [[ "$NAME" == *.mtx ]] || NAME="${NAME}.mtx"
        MATCHES=()
        while IFS= read -r -d '' FILE; do MATCHES+=("$FILE"); done < <(find "$ROOT/big" -type f -name "$NAME" -print0)
        [[ "${#MATCHES[@]}" -eq 1 ]] || { echo "Matrice assente o ambigua: $REQUEST" >&2; exit 1; }
        MATRIX="${MATCHES[0]}"
    fi
    MATRICES+=("$(cd "$(dirname "$MATRIX")" && pwd)/$(basename "$MATRIX")")
done
HOSTFILE_DIR="${HOSTFILE_DIR:-$ROOT/machinefiles}"
for NODES in 2 4; do
    [[ -f "$HOSTFILE_DIR/mf_${NODES}nodes.txt" ]] || { echo "Hostfile assente per $NODES nodi" >&2; exit 1; }
done
CAMPAIGN="${CAMPAIGN:-$ROOT/results/profile_$(date '+%Y%m%d_%H%M%S')}"
if [[ "$DRY_RUN" -eq 0 ]]; then
    make -C "$ROOT"
    mkdir -p "$(dirname "$CAMPAIGN")"
    mkdir "$CAMPAIGN"
    printf 'matrix,processes,nodes,map_by,repeat,directory,exit_code\n' > "$CAMPAIGN/manifest.csv"
    {
        date -u
        mpirun --version
        mpicc --showme:version
        shasum -a 256 "$ROOT/src/jacobi_mpi_bin" "$ROOT"/src/* "$ROOT/Makefile" "${MATRICES[@]}"
    } > "$CAMPAIGN/environment.txt"
fi
for ((REP=1; REP<=REPEATS; REP++)); do
    for CONFIG in '16 4 2' '32 2 8' '32 4 4' '64 4 8'; do
        read -r NP NODES PER_SOCKET <<< "$CONFIG"
        for ((M=0; M<${#MATRICES[@]}; M++)); do
            MATRIX="${MATRICES[$M]}"
            LABEL="m${M}_p${NP}_n${NODES}_r${REP}"
            echo "=== PROFILE: $(basename "$MATRIX"), $NP processi, $NODES nodi, $PER_SOCKET rank/socket, prova $REP/$REPEATS ==="
            [[ "$DRY_RUN" -eq 0 ]] || continue
            RUN="$CAMPAIGN/$LABEL"
            mkdir -p "$RUN/results"
            cp "$HOSTFILE_DIR/mf_${NODES}nodes.txt" "$RUN/hostfile.txt"
            CMD=(mpirun --mca btl self,vader,openib -np "$NP"
                 -machinefile "$RUN/hostfile.txt" --map-by "ppr:${PER_SOCKET}:socket"
                 --bind-to core --report-bindings -x JACOBI_PROFILE=1
                 "$ROOT/src/jacobi_mpi_bin" "$MATRIX" M "$NP" 0)
            printf '%q ' "${CMD[@]}" > "$RUN/command.txt"
            printf '\n' >> "$RUN/command.txt"
            STATUS=0
            (cd "$RUN"; "${CMD[@]}" 2>&1 | tee run.log) || STATUS=$?
            printf '%s,%s,%s,ppr:%s:socket,%s,%s,%s\n' "$MATRIX" "$NP" "$NODES" "$PER_SOCKET" "$REP" "$LABEL" "$STATUS" >> "$CAMPAIGN/manifest.csv"
            [[ "$STATUS" -eq 0 ]] || { echo "Prova fallita: $RUN/run.log" >&2; exit "$STATUS"; }
        done
    done
done
if [[ "$DRY_RUN" -eq 0 ]]; then echo "Profiling salvato in: $CAMPAIGN"; fi
