r"""
Lab 2.2 — Uneven Scatterv / Gatherv Displacement Corruption
===========================================================

Run (all three are required):
    mpirun -np 3 --oversubscribe python3 lab06_scatterv_repair.py
    mpirun -np 5 --oversubscribe python3 lab06_scatterv_repair.py
    mpirun -np 7 --oversubscribe python3 lab06_scatterv_repair.py
    (Windows: mpiexec -n 3/5/7 python lab06_scatterv_repair.py)

L = 1000 + (S % 313), remainder elements go one-by-one to the lowest ranks.

THE THREE BUGS IN THE FAULTY SNIPPET
 1) ELEMENT LOSS (counts/displs):
    counts = [L // size] * size ignores the remainder L % size, so
    sum(counts) = L - L % size. The last L % size elements are never
    scattered and never gathered back; out_arr keeps whatever garbage
    (np.empty) / NaN was there. displs = i*(L//size) is only correct when
    L % size == 0; with the remainder distributed to low ranks, every rank
    r > 0 must shift by min(r, L % size).
 2) BUFFER SIZING:
    local_buf = np.empty(L // size) is too small for ranks that should get
    an extra element. If you only fix counts, ranks 0..rem-1 receive
    L//size+1 elements into an L//size buffer -> MPI_ERR_TRUNCATE (or a
    heap overwrite in C). The receive buffer must be sized counts[rank].
 3) TYPE / LAYOUT ASSUMPTIONS:
    The snippet hard-codes MPI.DOUBLE for global_arr and out_arr but never
    guarantees they are float64, C-contiguous, and that they exist only on
    root. A typical student global_arr = np.arange(L) is int64 -> MPI reads
    the int64 bit pattern as doubles (denormals ~1e-321) -> silent garbage.
    Also counts/displs are in ELEMENTS of the given MPI datatype, not bytes,
    and non-root ranks must pass None (or a dummy) for the root-only buffers.

FIX
    base, rem = divmod(L, P)
    counts = [base + (r < rem) for r in range(P)]
    displs = [r*base + min(r, rem) for r in range(P)]   (= exclusive prefix sum)
    local_buf = np.empty(counts[rank], dtype=np.float64)
    global_arr = np.ascontiguousarray(..., dtype=np.float64) on root only.
    Verification: np.array_equal (zero tolerance, bitwise) against a serial
    NumPy computation of sin(x) + owner_rank(x).

OUTPUT FOR -np 3 / 5 / 7 ON MY MACHINE (paste here)
    $ (lab06_np3.log)
    ./run_all.sh: line 9: mpirun: command not found

    $ (lab06_np5.log)
    ./run_all.sh: line 9: mpirun: command not found

    $ (lab06_np7.log)
    ./run_all.sh: line 9: mpirun: command not found
"""
import getpass
import hashlib
import os
import socket

import numpy as np
from mpi4py import MPI


def machine_seed():
    user, host = getpass.getuser(), socket.gethostname()
    return user, host, int(hashlib.sha256(f"{user}@{host}".encode()).hexdigest()[:8], 16)


def faulty(comm, L, S):
    """Reconstruction of the broken code (int64 source array, as students write it)."""
    rank, size = comm.Get_rank(), comm.Get_size()
    if rank == 0:
        global_arr = np.arange(L)                       # int64! (bug 3)
        out_arr = np.full(L, np.nan, dtype=np.float64)
    else:
        global_arr = out_arr = None
    counts = [L // size] * size                         # bug 1
    displs = [i * (L // size) for i in range(size)]
    local_buf = np.empty(L // size, dtype=np.float64)   # bug 2
    comm.Scatterv([global_arr, counts, displs, MPI.DOUBLE] if rank == 0 else None,
                  local_buf, root=0)
    local_buf = np.sin(local_buf) + rank
    comm.Gatherv(local_buf, [out_arr, counts, displs, MPI.DOUBLE] if rank == 0 else None,
                 root=0)
    if rank == 0:
        lost = int(np.isnan(out_arr).sum())
        ref = np.sin(np.arange(L, dtype=np.float64))
        sample = global_arr[:3].view(np.float64)
        print(f"[faulty] sum(counts)={sum(counts)} of L={L} -> {lost} elements lost (NaN)")
        print(f"[faulty] int64 [0,1,2] read as MPI.DOUBLE = {sample} (denormal garbage)")
        print(f"[faulty] out_arr[:4]={out_arr[:4]} vs intended sin(x)+r={ref[:4]}")

    # demonstrate bug 2 in isolation: correct counts, but wrong buffer size
    base, rem = divmod(L, size)
    good_counts = [base + (r < rem) for r in range(size)]
    good_displs = [r * base + min(r, rem) for r in range(size)]
    small = np.empty(base, dtype=np.float64)
    src = np.arange(L, dtype=np.float64) if rank == 0 else None
    comm.Set_errhandler(MPI.ERRORS_RETURN)
    err = "ok"
    try:
        comm.Scatterv([src, good_counts, good_displs, MPI.DOUBLE] if rank == 0 else None,
                      small, root=0)
    except MPI.Exception as e:
        err = MPI.Get_error_string(e.Get_error_code()).strip()
    comm.Set_errhandler(MPI.ERRORS_ARE_FATAL)
    errs = comm.gather(err, root=0)
    if rank == 0:
        bad = {r: e for r, e in enumerate(errs) if e != "ok"}
        print(f"[faulty] counts fixed but local_buf=L//size: errors on ranks {bad or 'none (rem=0)'}")
    comm.Barrier()


def fixed(comm, L, S):
    rank, size = comm.Get_rank(), comm.Get_size()
    base, rem = divmod(L, size)
    counts = [base + (1 if r < rem else 0) for r in range(size)]
    displs = [r * base + min(r, rem) for r in range(size)]
    assert sum(counts) == L and displs[-1] + counts[-1] == L

    if rank == 0:
        global_arr = np.ascontiguousarray(
            np.random.default_rng(S).uniform(-10, 10, L), dtype=np.float64)
        out_arr = np.empty(L, dtype=np.float64)
        sendspec = [global_arr, counts, displs, MPI.DOUBLE]
        recvspec = [out_arr, counts, displs, MPI.DOUBLE]
    else:
        sendspec = recvspec = None

    local_buf = np.empty(counts[rank], dtype=np.float64)
    comm.Scatterv(sendspec, local_buf, root=0)
    local_res = np.sin(local_buf) + rank
    comm.Gatherv(local_res, recvspec, root=0)

    table = comm.gather((rank, os.getpid(), counts[rank], displs[rank]), root=0)
    if rank == 0:
        owner = np.repeat(np.arange(size), counts).astype(np.float64)
        serial = np.sin(global_arr) + owner
        exact = np.array_equal(out_arr, serial)
        print(f"[fixed] counts={counts}")
        print(f"[fixed] displs={displs}")
        for r, pid, c, d in table:
            print(f"   rank {r} pid {pid}: elements [{d}, {d+c}) count={c}")
        print(f"[fixed] max|diff|={np.max(np.abs(out_arr - serial)):.1e}  "
              f"bitwise array_equal={exact}")
        assert exact, "zero-tolerance verification failed"
        print(f"[fixed] PASS for np={size}, L={L}")


def main():
    comm = MPI.COMM_WORLD
    rank, size = comm.Get_rank(), comm.Get_size()
    user, host, S = machine_seed()
    L = 1000 + (S % 313)
    if rank == 0:
        print(f"user={user} host={host} S={S} np={size} L={L} "
              f"(L//P={L//size}, L%P={L%size})")
    faulty(comm, L, S)
    fixed(comm, L, S)


if __name__ == "__main__":
    main()
