r"""
Lab 4.1 — Strided Column Extraction via MPI Derived Vector Datatypes
====================================================================

Run:  mpirun -np 2 python3 lab11_derived_vector.py   (Windows: mpiexec -n 2 python ...)

PROBLEM
    In a C-order (1000, 1000) float64 matrix, column c lives at byte offsets
    8*c, 8*(c+1000), 8*(c+2000), ... -> 1000 doubles with stride 8000 bytes.
    M[:, c] is a strided view; comm.Send(M[:, c]) is rejected (not
    contiguous) and np.ascontiguousarray(M[:, c]) would make a copy.

DERIVED DATATYPE
    col_t = MPI.DOUBLE.Create_vector(count=1000, blocklength=1, stride=1000)
    col_t.Commit()
    -> describes "1 double, skip 999, 1 double, ..." (1000 times). The MPI
    library walks the original memory itself (packing internally, or
    directly via the transport), Python creates no intermediate copy.

ZERO-COPY START ADDRESS
    The vector type starts at the buffer's first byte, so we hand MPI a
    buffer that begins at element (0, c):  M.reshape(-1)[c:]
    reshape(-1) of a C-contiguous array and the slice [c:] are both VIEWS
    (no allocation). We prove it: same base object and the data pointer
    equals M.ctypes.data + 8*c. The type's extent is (999*1000 + 1)*8 bytes,
    which fits in the remaining 10^6 - c elements for any c <= 999.

RECEIVE SIDE
    Rank 1 receives into a contiguous np.empty(1000) with MPI.DOUBLE x 1000.
    The type signatures match (1000 doubles), only the layout differs.

VERIFY
    Rank 1 regenerates the same matrix from S and compares bit patterns
    (view as uint64) -> exact bit-for-bit equality, plus a SHA-256 echo.

OUTPUT ON MY MACHINE (paste here)
    $ (lab11.log)
    ./run_all.sh: line 9: mpirun: command not found
"""
import getpass
import hashlib
import os
import socket

import numpy as np
from mpi4py import MPI

ROWS = COLS = 1000


def machine_seed():
    user, host = getpass.getuser(), socket.gethostname()
    return user, host, int(hashlib.sha256(f"{user}@{host}".encode()).hexdigest()[:8], 16)


def make_matrix(S):
    return np.random.default_rng(S).standard_normal((ROWS, COLS))


def main():
    comm = MPI.COMM_WORLD
    rank, size = comm.Get_rank(), comm.Get_size()
    assert size == 2, "run with -np 2"
    user, host, S = machine_seed()
    c = S % 1000

    col_t = MPI.DOUBLE.Create_vector(count=ROWS, blocklength=1, stride=COLS)
    col_t.Commit()
    lb, extent = col_t.Get_extent()

    if rank == 0:
        M = make_matrix(S)
        start = M.reshape(-1)[c:]                     # view, no copy
        zero_copy = (np.shares_memory(start, M)
                     and start.__array_interface__["data"][0] == M.ctypes.data + 8 * c
                     and not start.flags["OWNDATA"])
        print(f"user={user} host={host} S={S} pid={os.getpid()} column c = S % 1000 = {c}")
        print(f"vector type: count={ROWS} blocklen=1 stride={COLS}  size={col_t.Get_size()} B  "
              f"extent={extent} B (lb={lb})")
        print(f"send buffer is a view into M (no copy): {zero_copy}  "
              f"[M @ {hex(M.ctypes.data)}, start @ {hex(start.__array_interface__['data'][0])}]")
        t0 = MPI.Wtime()
        comm.Send([start, 1, col_t], dest=1, tag=11)
        dt = MPI.Wtime() - t0
        echo = comm.recv(source=1, tag=12)
        mine = hashlib.sha256(M[:, c].tobytes()).hexdigest()
        print(f"Send time {dt*1e6:.1f} us; rank1 sha256={echo[:24]}...  "
              f"rank0 sha256(M[:,c])={mine[:24]}...  match={echo == mine}")
    else:
        recv = np.empty(ROWS, dtype=np.float64)
        st = MPI.Status()
        comm.Recv([recv, ROWS, MPI.DOUBLE], source=0, tag=11, status=st)
        ref = make_matrix(S)[:, c]
        bit_equal = np.array_equal(recv.view(np.uint64), ref.view(np.uint64))
        print(f"[rank 1 pid {os.getpid()}] received {st.Get_count(MPI.DOUBLE)} doubles, "
              f"first 3 = {recv[:3]}, bit-for-bit equal to column {c}: {bit_equal}", flush=True)
        comm.send(hashlib.sha256(recv.tobytes()).hexdigest(), dest=0, tag=12)
        assert bit_equal

    col_t.Free()
    comm.Barrier()
    if rank == 0:
        print(f"col_t.Free() -> datatype is MPI.DATATYPE_NULL: {col_t == MPI.DATATYPE_NULL}")


if __name__ == "__main__":
    main()
