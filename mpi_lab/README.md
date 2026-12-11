# MPI Parallel Computing Lab (mpi4py): lab01–lab14

**Student:** Mukamet Muratbek, SDU University
**Instructor:** Sufyan bin Uzayr
**Environment:** Ubuntu 24.04 (WSL2), Open MPI 4.1.6, Python 3, mpi4py, NumPy
**Machine:** Intel Core i5-13420H, 12 logical CPUs, host `DESKTOP-MJ4C158`

Each `labXX_*.py` is one exercise from the workbook. Every script computes the machine-bound seed
`S = int(sha256(f"{user}@{host}").hexdigest()[:8], 16)` = **2166211720** and prints the username,
hostname, S and the MPI process PIDs. Each script's terminal output and analysis are inside its
module docstring. The raw logs are in `logs/`.

## Setup
```bash
sudo apt update
sudo apt install -y openmpi-bin libopenmpi-dev python3-pip python3-numpy
pip install --break-system-packages mpi4py psutil
```

## Run all labs
```bash
chmod +x run_all.sh
./run_all.sh                 # runs every lab with the required -np, saves logs/
python3 fill_docstrings.py   # pastes the logs into each script's docstring
```

## Run a single lab
| Lab | Topic | Command |
|---|---|---|
| lab01 | Topology, PIDs, affinity | `mpirun -np 6 --oversubscribe python3 lab01_topology.py` (again with `--bind-to core`) |
| lab02 | Eager limit & deadlock | `python3 lab02_eager_probe.py` (driver, launches `mpirun -np 2` itself) |
| lab03 | Pickle vs buffer protocol | `mpirun -np 4 python3 lab03_buffer_bench.py` |
| lab04 | Non-blocking ring overlap | `mpirun -np 8 --oversubscribe python3 lab04_ring_overlap.py` |
| lab05 | Tag matching forensics | `mpirun -np 5 python3 lab05_tag_forensics.py` |
| lab06 | Scatterv/Gatherv repair | `mpirun -np 3` / `5` / `7 --oversubscribe python3 lab06_scatterv_repair.py` |
| lab07 | Collective divergence | `mpirun -np 4 python3 lab07_collective_sync.py` |
| lab08 | Custom MPI.Op (top-K) | `mpirun -np 6 python3 lab08_custom_op.py` |
| lab09 | Monte Carlo + SeedSequence | `mpirun -np 8 --oversubscribe python3 lab09_mc_integral.py` |
| lab10 | 2D halo exchange stencil | `mpirun -np 6 python3 lab10_stencil_2d.py` (or `-np 9`) |
| lab11 | Derived vector datatype | `mpirun -np 2 python3 lab11_derived_vector.py` |
| lab12 | Split / Split_type / Intercomm | `mpirun -np 8 --oversubscribe python3 lab12_comm_split.py` |
| lab13 | Parallel MPI-IO | `mpirun -np 4 python3 lab13_mpi_io.py` |
| lab14 | Dynamic task pool | `mpirun -np 6 python3 lab14_dynamic_pool.py` |

## Key results on this machine
| Lab | Result |
|---|---|
| lab02 | Eager limit: 505 int64 (4040 B) OK, deadlock from 506 int64 (4048 B); Sendrecv SHA-256 match |
| lab03 | `Bcast` 6.20× faster than pickle `bcast`; `M[:, ::2]` raises BufferError |
| lab05 | Phase-2 overtook phase-1 in 14/20 trials; fixed version 20/20 correct |
| lab06 | Zero-tolerance pass on -np 3, 5, 7 (L = 1068) |
| lab07 | First rank exits at iteration 1 → 3 ranks hang in allreduce; fixed with LOR / LAND |
| lab08 | Custom-op top-12 = central sort of 300,000 values |
| lab09 | I ≈ 0.1976816, 99% CI [0.1975946, 0.1977686] |
| lab10 | Global mass conserved (relative drift 1.3e-14 after 250 steps) |
| lab14 | Speedup 2.80× over serial with 5 workers |