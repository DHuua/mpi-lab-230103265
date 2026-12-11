r"""
Lab 3.1 — Custom MPI Reduction Operator (Top-K Distributed Merge)
=================================================================

Run:  mpirun -np 6 --oversubscribe python3 lab08_custom_op.py   (Windows: mpiexec -n 6 python ...)

Each rank draws 50,000 uniform floats from default_rng(S + rank*7919), keeps
its local top-12 UNIQUE values (descending), and the 12-vectors are reduced
to rank 0 with a user-defined operator registered by
    op = MPI.Op.Create(topk_merge, commute=True)

OPERATOR CONTRACT  inoutbuf <- merge(inbuf, inoutbuf)
    * concatenate the two 12-vectors, drop duplicates, sort descending,
      keep the first 12.
    * Associative: top12(top12(a∪b)∪c) = top12(a∪b∪c) because any value
      in the global top-12 is also in the top-12 of every subset that
      contains it. Commutative: set union is symmetric.
      -> MPI may apply it in any tree order (binomial, etc.).

DATATYPE SUBTLETY
    If you reduce 12 x MPI.DOUBLE, MPI is allowed to treat it as 12
    independent elements and may call the op on SEGMENTS of the buffer
    (pipelined/segmented reduce algorithms do this). A top-K merge is not
    element-wise, so the whole vector must be ONE element: a contiguous
    derived datatype  ktype = MPI.DOUBLE.Create_contiguous(12).Commit()
    and the reduce is called with count=1 of ktype.

CLEANUP
    op.Free() and ktype.Free() are called before the script ends
    (mpi4py finalizes MPI at interpreter exit).

OUTPUT ON MY MACHINE (paste here)
    $ (lab08.log)
    ./run_all.sh: line 9: mpirun: command not found
"""
import getpass
import hashlib
import os
import socket

import numpy as np
from mpi4py import MPI

K = 12
NLOCAL = 50_000


def machine_seed():
    user, host = getpass.getuser(), socket.gethostname()
    return user, host, int(hashlib.sha256(f"{user}@{host}".encode()).hexdigest()[:8], 16)


def topk_unique(values, k=K):
    u = np.unique(values)                 # sorted ascending, unique
    return np.ascontiguousarray(u[::-1][:k])


CALLS = {"n": 0}


def topk_merge(inbuf, inoutbuf, datatype):
    a = np.frombuffer(inbuf, dtype=np.float64)
    b = np.frombuffer(inoutbuf, dtype=np.float64)
    merged = topk_unique(np.concatenate([a, b]))
    b[:] = merged                         # write result in place
    CALLS["n"] += 1


def main():
    comm = MPI.COMM_WORLD
    rank, size = comm.Get_rank(), comm.Get_size()
    user, host, S = machine_seed()

    data = np.random.default_rng(S + rank * 7919).random(NLOCAL)
    local_top = topk_unique(data)
    assert local_top.size == K

    ktype = MPI.DOUBLE.Create_contiguous(K).Commit()
    op = MPI.Op.Create(topk_merge, commute=True)

    result = np.empty(K, dtype=np.float64) if rank == 0 else None
    t0 = MPI.Wtime()
    comm.Reduce([local_top, 1, ktype], [result, 1, ktype] if rank == 0 else None,
                op=op, root=0)
    t_red = MPI.Wtime() - t0

    calls = comm.gather((rank, os.getpid(), CALLS["n"], local_top[0]), root=0)
    alldata = comm.gather(data, root=0)       # for central verification only

    if rank == 0:
        print(f"user={user} host={host} S={S} np={size} K={K} n_per_rank={NLOCAL}")
        print(f"custom op: {op}  commutative={op.Is_commutative()}  "
              f"vector datatype size={ktype.Get_size()} bytes")
        for r, pid, n, top1 in calls:
            print(f"   rank {r} pid {pid}: local max={top1:.12f}  op invocations={n}")
        central = topk_unique(np.concatenate(alldata))
        print(f"\nreduced top-{K} (rank 0, {t_red*1e3:.3f} ms):")
        for i, (x, y) in enumerate(zip(result, central)):
            print(f"   {i+1:2d}: {x:.15f}   central={y:.15f}   {'==' if x == y else '!='}")
        match = np.array_equal(result, central)
        print(f"central sort of {sum(len(a) for a in alldata):,} values -> exact match: {match}")
        assert match

    op.Free()
    ktype.Free()
    if rank == 0:
        print(f"op.Free() / ktype.Free() done -> op is MPI.OP_NULL: {op == MPI.OP_NULL}")


if __name__ == "__main__":
    main()
