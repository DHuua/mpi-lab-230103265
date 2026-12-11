r"""
Lab 1.3 — Pickle Serialization Overhead vs. Direct Buffer Protocol
==================================================================

Run:  mpirun -np 4 python3 lab03_buffer_bench.py      (Windows: mpiexec -n 4 python ...)

(a) comm.bcast(obj)  -> lowercase: pickle.dumps on root, send the byte stream,
                        pickle.loads on every receiver (allocates a NEW array
                        each time + 2 extra memory copies).
(b) comm.Bcast(buf)  -> uppercase: buffer protocol, MPI reads/writes the raw
                        C pointer of a pre-allocated NumPy array, zero copies
                        in Python.

Matrix: 4096 x 4096 float64 = 128 MiB, seeded with S on rank 0.
Timing: 2 warm-up runs, then 15 timed iterations, each fenced by Barrier,
measured with MPI.Wtime(); we report the max across ranks (the collective
is only finished when the slowest rank is done).

-------------------------------------------------------------------------
MEMORY-LAYOUT ERROR ANALYSIS
-------------------------------------------------------------------------
M[:, ::2] is a VIEW, not a copy: shape (4096, 2048), strides (32768, 16).
The row stride is still 4096*8 bytes but the column stride is 16 bytes,
i.e. every other double is skipped. MPI's Bcast with MPI.DOUBLE assumes a
single contiguous block of count*8 bytes starting at the buffer pointer.
mpi4py asks NumPy for a C-contiguous buffer (PyBUF_C_CONTIGUOUS / ANY) and
NumPy refuses -> a BufferError / ValueError is raised BEFORE MPI is called
("ndarray is not contiguous"). If mpi4py did not check, MPI would read the
first 4096*2048*8 bytes linearly = rows 0..2047 of the ORIGINAL matrix, i.e.
silently wrong data (both wrong columns and wrong rows).
Fix: np.ascontiguousarray(M[:, ::2]) makes a packed copy (strides (16384, 8))
which Bcast accepts; receivers allocate a contiguous (4096, 2048) buffer.
(Alternative without a copy: MPI derived datatype, see lab11.)

NOTE: the error is raised on EVERY rank because every rank passes its own
non-contiguous view; if only root failed, the others would block forever
inside Bcast waiting for a root that never arrives.

-------------------------------------------------------------------------
TIMING TABLE ON MY MACHINE  (paste your output here)
-------------------------------------------------------------------------
    $ (lab03.log)
    ./run_all.sh: line 9: mpirun: command not found
"""
import getpass
import hashlib
import os
import socket

import numpy as np
from mpi4py import MPI

SHAPE = (4096, 4096)
WARMUP, ITERS = 2, 15


def machine_seed():
    user, host = getpass.getuser(), socket.gethostname()
    return user, host, int(hashlib.sha256(f"{user}@{host}".encode()).hexdigest()[:8], 16)


def timed(comm, fn):
    times = []
    for i in range(WARMUP + ITERS):
        comm.Barrier()
        t0 = MPI.Wtime()
        fn()
        dt = MPI.Wtime() - t0
        dt = comm.allreduce(dt, op=MPI.MAX)
        if i >= WARMUP:
            times.append(dt)
    return np.array(times)


def main():
    comm = MPI.COMM_WORLD
    rank, size = comm.Get_rank(), comm.Get_size()
    user, host, S = machine_seed()
    pids = comm.gather(os.getpid(), root=0)

    if rank == 0:
        M = np.random.default_rng(S).standard_normal(SHAPE)
        print(f"user={user} host={host} S={S} np={size} pids={pids}")
        print(f"matrix {SHAPE} float64 = {M.nbytes/2**20:.0f} MiB, "
              f"warmup={WARMUP}, iters={ITERS}")
    else:
        M = np.empty(SHAPE, dtype=np.float64)
    ref_sum = comm.bcast(float(M.sum()) if rank == 0 else None, root=0)

    # (a) lowercase pickle-based bcast
    holder = {}

    def lower():
        holder["obj"] = comm.bcast(M if rank == 0 else None, root=0)

    t_lower = timed(comm, lower)
    ok_a = np.isclose(holder["obj"].sum(), ref_sum)

    # (b) uppercase buffer-protocol Bcast
    def upper():
        comm.Bcast(M, root=0)

    t_upper = timed(comm, upper)
    ok_b = np.isclose(M.sum(), ref_sum)
    ok_a, ok_b = comm.allreduce(ok_a, op=MPI.LAND), comm.allreduce(ok_b, op=MPI.LAND)

    if rank == 0:
        gb = M.nbytes / 1e9
        print()
        print(f"{'method':<22}{'mean [ms]':>11}{'std':>9}{'min':>9}{'max':>9}{'GB/s':>8}  correct")
        for name, t, ok in [("comm.bcast (pickle)", t_lower, ok_a),
                            ("comm.Bcast (buffer)", t_upper, ok_b)]:
            print(f"{name:<22}{t.mean()*1e3:>11.2f}{t.std()*1e3:>9.2f}"
                  f"{t.min()*1e3:>9.2f}{t.max()*1e3:>9.2f}{gb/t.mean():>8.2f}  {ok}")
        print(f"speed-up Bcast vs bcast: {t_lower.mean()/t_upper.mean():.2f}x")

    # ---- non-contiguous slice experiment --------------------------------
    view = M[:, ::2]                      # every rank: non-contiguous view
    if rank == 0:
        print()
        print(f"M[:, ::2]: shape={view.shape} strides={view.strides} "
              f"C_CONTIGUOUS={view.flags['C_CONTIGUOUS']} OWNDATA={view.flags['OWNDATA']}")
    try:
        comm.Bcast(view, root=0)
        err = "no error (unexpected)"
    except Exception as exc:              # BufferError / ValueError depending on version
        err = f"{type(exc).__name__}: {exc}"
    errs = comm.gather(err, root=0)
    if rank == 0:
        print("comm.Bcast(M[:, ::2]) raised on every rank:")
        for r, e in enumerate(errs):
            print(f"  rank {r}: {e}")

    # fixed version
    if rank == 0:
        packed = np.ascontiguousarray(view)
    else:
        packed = np.empty((SHAPE[0], SHAPE[1] // 2), dtype=np.float64)
    comm.Bcast(packed, root=0)
    good = np.array_equal(packed, M[:, ::2])          # M is identical everywhere now
    good = comm.allreduce(good, op=MPI.LAND)
    if rank == 0:
        print(f"np.ascontiguousarray fix: strides={packed.strides}, "
              f"all ranks equal to M[:, ::2] -> {good}")


if __name__ == "__main__":
    main()
