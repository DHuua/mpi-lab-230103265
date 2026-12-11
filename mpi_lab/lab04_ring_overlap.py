r"""
Lab 1.4 — Non-Blocking Ring Shift with Latency Hiding
=====================================================

Run:  mpirun -np 8 --oversubscribe python3 lab04_ring_overlap.py
      (Windows: mpiexec -n 8 python lab04_ring_overlap.py)

Ring: rank r sends to (r+1) % size and receives from (r-1) % size with
comm.Isend / comm.Irecv. Payload: float64[2_000_000] initialised to
(S % 97) + r * 0.5. The buffer is forwarded for exactly `size` hops, so after
the last hop every rank holds its ORIGINAL vector again (verified with
np.allclose AND np.array_equal -> data is moved, never modified).

Two schedules per hop are compared:
  serialized : post Isend/Irecv -> Waitall -> compute
  overlapped : post Isend/Irecv -> compute -> Waitall
The "compute" is an independent dense matrix-vector inner-product kernel
(A @ x, then x.dot(y)) on a local array; between chunks it calls
MPI.Request.Testall(reqs) to drive MPI's progress engine (manual progress), that is NOT touched by the
communication, so overlapping it is legal (we never read/write the in-flight
buffers before Waitall).

Interpretation: time(serialized) ~= comm + compute, time(overlapped) ~=
max(comm, compute) + progress overhead. With shared-memory transport MPI
makes progress on large rendezvous messages mostly INSIDE MPI calls, so the
gain depends on the implementation; oversubscription (8 ranks on fewer
cores) also eats into it, because compute and the peer's copy compete for
the same cores.

RESULTS ON MY MACHINE (paste your output here)
    $ (lab04.log)
    ./run_all.sh: line 9: mpirun: command not found
"""
import getpass
import hashlib
import os
import socket

import numpy as np
from mpi4py import MPI

N = 2_000_000
MAT = 1200          # local compute kernel size (tune so compute ~ comm per hop)
KERNEL_REPS = 12


def machine_seed():
    user, host = getpass.getuser(), socket.gethostname()
    return user, host, int(hashlib.sha256(f"{user}@{host}".encode()).hexdigest()[:8], 16)


def main():
    comm = MPI.COMM_WORLD
    rank, size = comm.Get_rank(), comm.Get_size()
    user, host, S = machine_seed()
    right, left = (rank + 1) % size, (rank - 1) % size

    original = np.full(N, (S % 97) + rank * 0.5, dtype=np.float64)

    rng = np.random.default_rng(S + rank)
    A = rng.standard_normal((MAT, MAT))
    x = rng.standard_normal(MAT)

    def compute(reqs=None):
        acc = 0.0
        v = x
        for _ in range(KERNEL_REPS):
            w = A @ v
            acc += float(w.dot(v))
            v = w / np.linalg.norm(w)
            if reqs is not None:
                # poke the progress engine between kernel chunks so the
                # rendezvous handshake / pipelined copy advances while we compute
                MPI.Request.Testall(reqs)
        return acc

    def ring(overlap):
        cur = original.copy()
        nxt = np.empty_like(cur)
        comm.Barrier()
        t0 = MPI.Wtime()
        t_comp = 0.0
        for _hop in range(size):
            reqs = [comm.Irecv(nxt, source=left, tag=7),
                    comm.Isend(cur, dest=right, tag=7)]
            if overlap:
                c0 = MPI.Wtime(); compute(reqs); t_comp += MPI.Wtime() - c0
                MPI.Request.Waitall(reqs)
            else:
                MPI.Request.Waitall(reqs)
                c0 = MPI.Wtime(); compute(); t_comp += MPI.Wtime() - c0
            cur, nxt = nxt, cur
        total = MPI.Wtime() - t0
        return cur, total, t_comp

    # warm-up (page faults, shm segment setup)
    ring(True)

    results = {}
    for mode in ("serialized", "overlapped"):
        runs = [ring(mode == "overlapped") for _ in range(3)]
        final = runs[-1][0]
        same = np.allclose(final, original) and np.array_equal(final, original)
        tot = comm.allreduce(min(r[1] for r in runs), op=MPI.MAX)
        comp = comm.allreduce(min(r[2] for r in runs), op=MPI.MAX)
        okall = comm.allreduce(same, op=MPI.LAND)
        results[mode] = (tot, comp, okall)

    info = comm.gather((rank, os.getpid(), left, right, float(original[0])), root=0)
    if rank == 0:
        print(f"user={user} host={host} S={S} np={size}  payload={N} float64 "
              f"({N*8/1e6:.1f} MB) hops={size}")
        print(f"{'rank':>4} {'pid':>8} {'from':>5} {'to':>4} {'init value':>12}")
        for r, pid, l, rr, v in info:
            print(f"{r:>4} {pid:>8} {l:>5} {rr:>4} {v:>12.2f}")
        print()
        print(f"{'schedule':<12}{'total [s]':>11}{'compute [s]':>13}{'comm~[s]':>10}  recovered")
        for mode, (tot, comp, ok) in results.items():
            print(f"{mode:<12}{tot:>11.4f}{comp:>13.4f}{max(tot-comp,0):>10.4f}  {ok}")
        ts, to = results["serialized"][0], results["overlapped"][0]
        print(f"overlap speed-up: {ts/to:.2f}x  (time hidden: {ts-to:+.4f} s)")


if __name__ == "__main__":
    main()
