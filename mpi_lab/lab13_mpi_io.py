r"""
Lab 4.3 — Parallel Binary File I/O with Collective File Views
=============================================================

Run:  mpirun -np 4 python3 lab13_mpi_io.py   (Windows: mpiexec -n 4 python ...)

    rank r writes int64[25,000] with element k = S + r*100_000 + k
    into ONE shared file  output_<S>.bin

FILE VIEW
    fh.Set_view(disp=rank * 25_000 * 8, etype=MPI.INT64_T, filetype=MPI.INT64_T)
    disp is in BYTES; after it the file is seen as a stream of int64
    elements starting at the rank's own region, so every rank writes at
    view offset 0 and the four regions tile the file without overlap:
        [0, 200000) bytes rank 0 | [200000, 400000) rank 1 | ...
    fh.Write_all(local_arr) is COLLECTIVE: all ranks call it together and
    the MPI-IO layer (ROMIO / OMPIO) can merge requests (two-phase I/O)
    instead of 4 uncoordinated small writes -> no per-process files, no
    metadata storm on a parallel file system.

VERIFY (rank 0, plain NumPy)
    np.fromfile(name, dtype=np.int64)
      * size == 100,000 elements == 800,000 bytes on disk
      * equals the concatenation of the four expected blocks
      * strictly increasing (np.all(np.diff(a) > 0)); the jump at each
        block border is 100_000 - 24_999 = 75_001
    then the file is deleted (os.remove) and its absence is checked.

OUTPUT ON MY MACHINE (paste here)
    $ (lab13.log)
    ./run_all.sh: line 9: mpirun: command not found
"""
import getpass
import hashlib
import os
import socket

import numpy as np
from mpi4py import MPI

NLOC = 25_000


def machine_seed():
    user, host = getpass.getuser(), socket.gethostname()
    return user, host, int(hashlib.sha256(f"{user}@{host}".encode()).hexdigest()[:8], 16)


def main():
    comm = MPI.COMM_WORLD
    rank, size = comm.Get_rank(), comm.Get_size()
    user, host, S = machine_seed()
    fname = f"output_{S}.bin"

    local_arr = S + rank * 100_000 + np.arange(NLOC, dtype=np.int64)

    amode = MPI.MODE_CREATE | MPI.MODE_WRONLY
    if rank == 0 and os.path.exists(fname):
        os.remove(fname)
    comm.Barrier()
    fh = MPI.File.Open(comm, fname, amode)
    disp = rank * NLOC * 8
    fh.Set_view(disp=disp, etype=MPI.INT64_T, filetype=MPI.INT64_T)
    t0 = MPI.Wtime()
    fh.Write_all(local_arr)
    t_w = MPI.Wtime() - t0
    fh.Close()                                       # collective, flushes

    info = comm.gather((rank, os.getpid(), disp, int(local_arr[0]), int(local_arr[-1]), t_w), root=0)
    if rank == 0:
        print(f"user={user} host={host} S={S} np={size} file={fname}")
        print(f"{'rank':>4} {'pid':>8} {'disp [B]':>9} {'first':>12} {'last':>12} {'Write_all [ms]':>15}")
        for r, pid, d, a, b, t in info:
            print(f"{r:>4} {pid:>8} {d:>9} {a:>12} {b:>12} {t*1e3:>15.3f}")

        data = np.fromfile(fname, dtype=np.int64)
        expected = np.concatenate([S + r * 100_000 + np.arange(NLOC, dtype=np.int64)
                                   for r in range(size)])
        nbytes = os.path.getsize(fname)
        exact = np.array_equal(data, expected)
        increasing = bool(np.all(np.diff(data) > 0))
        jumps = np.unique(np.diff(data))
        print(f"read back {data.size:,} int64 ({nbytes:,} bytes on disk)")
        print(f"exact layout match = {exact}; strictly increasing = {increasing}; "
              f"distinct steps = {jumps.tolist()}")
        print(f"first/last = {data[0]} / {data[-1]}")
        assert exact and increasing and data.size == size * NLOC
        os.remove(fname)
        print(f"deleted {fname}: exists now = {os.path.exists(fname)}")


if __name__ == "__main__":
    main()
