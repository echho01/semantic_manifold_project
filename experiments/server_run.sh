#!/usr/bin/env bash
# Each invocation may be resumed with the same action and output root.
set -euo pipefail
cd "$(dirname "$0")/.."
PY="${EXPERIMENT_PYTHON:-$HOME/miniforge3/envs/t241/bin/python}"
RUN="${EXPERIMENT_RUNS:-$PWD/runs/server}"
export PYTHONPATH="$PWD/.cache/pydeps${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 PYTHONUNBUFFERED=1
mkdir -p "$RUN"
action=$1
shift
case "$action" in
  data)
    "$PY" experiments/fetch_features.py
    "$PY" variational_topology/research/experiments/fetch_omniglot.py --data "$HOME/Datasets/omniglot"
    "$PY" experiments/fetch_roads.py
    "$PY" experiments/prepare_road_patches.py
    ;;
  matrix)
    for profile in pilot full; do
      "$PY" manifold_rd/research/experiments/run_matrix.py plan --profile "$profile" --device cuda --data "$HOME/Datasets/semasia-cifar100" --out "$RUN/paper1"
    done
    exec "$PY" experiments/run_matrix_worker.py "$RUN/paper1/pilot_matrix.json" "$RUN/paper1/full_matrix.json"
    ;;
  rank) exec "$PY" experiments/rank_sweep.py --out "$RUN/rank" ;;
  geometry) exec "$PY" experiments/feature_geometry.py --out "$RUN/geometry" ;;
  surface) "$PY" experiments/surface_factorial.py --out "$RUN/paper2"
           exec "$PY" experiments/surface_metrics.py --out "$RUN/paper2" ;;
  roads|omniglot) exec "$PY" experiments/topology_grid.py --dataset "$action" --out "$RUN/topology" "$@" ;;
  controls) exec "$PY" experiments/road_controls.py --out "$RUN/topology/road_controls.json" ;;
  report) exec "$PY" experiments/server_report.py --out "$RUN" ;;
  *) echo "Use data, matrix, rank, geometry, surface, roads, omniglot, controls, or report" >&2; exit 2 ;;
esac
