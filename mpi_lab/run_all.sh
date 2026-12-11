#!/usr/bin/env bash
# Runs all 14 labs with the required -np values and saves logs/labXX_*.log.
# Then:  python3 fill_docstrings.py   -> pastes the logs into each module docstring.
set -u -o pipefail
cd "$(dirname "$0")"
mkdir -p logs
MPI="mpirun --oversubscribe"
PY=python3
run() { local log=$1; shift; echo ">>> $*"; "$@" 2>&1 | tee "logs/$log"; echo; }

run lab01_run1.log  $MPI -np 6 $PY lab01_topology.py
run lab01_run2.log $MPI -np 6 --bind-to core $PY lab01_topology.py
if ! grep -q "distinct parent PIDs" logs/lab01_run2.log; then
  echo "(--bind-to core refused on this CPU -> falling back to --map-by slot, no binding)"
  run lab01_run2.log $MPI -np 6 --map-by slot --bind-to none $PY lab01_topology.py
fi
run lab02.log       $PY lab02_eager_probe.py
run lab03.log       $MPI -np 4 $PY lab03_buffer_bench.py
run lab04.log       $MPI -np 8 $PY lab04_ring_overlap.py
run lab05.log       $MPI -np 5 $PY lab05_tag_forensics.py
run lab06_np3.log   $MPI -np 3 $PY lab06_scatterv_repair.py
run lab06_np5.log   $MPI -np 5 $PY lab06_scatterv_repair.py
run lab06_np7.log   $MPI -np 7 $PY lab06_scatterv_repair.py
run lab07.log       $MPI -np 4 $PY lab07_collective_sync.py
run lab08.log       $MPI -np 6 $PY lab08_custom_op.py
run lab09.log       $MPI -np 8 $PY lab09_mc_integral.py
run lab10.log       $MPI -np 6 $PY lab10_stencil_2d.py
run lab11.log       $MPI -np 2 $PY lab11_derived_vector.py
run lab12.log       $MPI -np 8 $PY lab12_comm_split.py
run lab13.log       $MPI -np 4 $PY lab13_mpi_io.py
run lab14.log       $MPI -np 6 $PY lab14_dynamic_pool.py
echo "done. now run: $PY fill_docstrings.py"
