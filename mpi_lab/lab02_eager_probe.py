r"""
Lab 1.2 — Eager Limit Threshold & The Synchronous Deadlock Trap
===============================================================

HOW TO RUN
    Driver mode (recommended, does the whole search automatically):
        python3 lab02_eager_probe.py                  # uses mpirun
        python  lab02_eager_probe.py --launcher mpiexec   # Windows / MS-MPI
    It repeatedly launches  `mpirun -np 2 python3 lab02_eager_probe.py --child N`
    and finally `... --fix N` for the Sendrecv repair.

    You can also run the pieces by hand:
        mpirun -np 2 python3 lab02_eager_probe.py --child 512     # head-to-head Send
        mpirun -np 2 python3 lab02_eager_probe.py --fix 1048576   # Sendrecv repair

WHAT HAPPENS
    Both ranks call blocking comm.Send(buf, dest=peer, tag=10) BEFORE comm.Recv.
    * Small messages go through the EAGER protocol: the library copies the
      payload into an internal/peer buffer and Send returns immediately,
      so both ranks reach Recv and everything works "by luck".
    * Above the eager threshold the library switches to RENDEZVOUS: Send
      waits for the matching Recv to be posted (RTS/CTS handshake). Both
      ranks are stuck in Send waiting for each other -> circular wait ->
      deadlock.

WATCHDOG
    Inside each child a threading.Timer(2.0) is armed before Send. If the
    exchange has not completed after 2 s the timer calls os._exit(42),
    killing that rank; mpirun then aborts the job and the driver records
    the size as DEADLOCK. The driver additionally uses a subprocess timeout
    as a second safety net.

SEARCH
    1) binary search over k in [4, 20] for the smallest N = 2**k that deadlocks
    2) binary search over element counts in (2**(k-1), 2**k] to get the exact
       element count -> exact byte boundary = N_elems * 8 bytes (int64).

FIX
    comm.Sendrecv(sendbuf, dest=peer, recvbuf=..., source=peer) lets the MPI
    library schedule send and receive together, so there is no circular wait.
    Each rank fills its buffer with arange(N) + (S + rank); the receiver
    rebuilds the expected array for S + peer and compares SHA-256 digests.

RESULT ON MY MACHINE  (paste your driver output here)
    $ (lab02.log)
    Traceback (most recent call last):
      File "/mnt/c/Users/GUN/Downloads/MPI_Lab_mpi4py/mpi_lab/lab02_eager_probe.py", line 65, in <module>
        import numpy as np
    ModuleNotFoundError: No module named 'numpy'

    Reference run (Open MPI 4.1.6, shared-memory 'vader' BTL, Linux VM):
        last OK = 505 int64 = 4040 bytes, first deadlock = 506 int64 = 4048 bytes.
    vader's eager limit is 4096 bytes PER FRAGMENT, and that includes the
    ~56-byte match header, so the usable payload tops out at 4040 bytes.
    MS-MPI on Windows uses a different (larger) shm eager limit; and if
    nothing deadlocks up to 2**20 elements the driver says so explicitly.
"""
import argparse
import getpass
import hashlib
import os
import shutil
import socket
import subprocess
import sys
import threading
import time

import numpy as np

TAG = 10
WATCHDOG_S = 2.0


def machine_seed():
    user, host = getpass.getuser(), socket.gethostname()
    s = int(hashlib.sha256(f"{user}@{host}".encode()).hexdigest()[:8], 16)
    return user, host, s


def sha(arr):
    return hashlib.sha256(np.ascontiguousarray(arr).tobytes()).hexdigest()


# --------------------------------------------------------------------------
# child: the deadlock-prone head-to-head exchange
# --------------------------------------------------------------------------
def child(n):
    from mpi4py import MPI
    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    assert comm.Get_size() == 2, "run with -np 2"
    peer = 1 - rank
    _, _, S = machine_seed()

    sendbuf = np.arange(n, dtype=np.int64) + (S + rank)
    recvbuf = np.empty(n, dtype=np.int64)
    comm.Barrier()

    watchdog = threading.Timer(WATCHDOG_S, os._exit, args=(42,))
    watchdog.daemon = True
    watchdog.start()

    t0 = MPI.Wtime()
    comm.Send(sendbuf, dest=peer, tag=TAG)       # <-- both ranks send first
    comm.Recv(recvbuf, source=peer, tag=TAG)
    dt = MPI.Wtime() - t0
    watchdog.cancel()

    ok = np.array_equal(recvbuf, np.arange(n, dtype=np.int64) + (S + peer))
    print(f"[child rank {rank} pid {os.getpid()}] N={n} bytes={n*8} OK "
          f"in {dt*1e6:.1f} us, data_ok={ok}", flush=True)


# --------------------------------------------------------------------------
# fix: Sendrecv with checksum verification
# --------------------------------------------------------------------------
def fix(n):
    from mpi4py import MPI
    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    peer = 1 - rank
    user, host, S = machine_seed()

    sendbuf = np.arange(n, dtype=np.int64) + (S + rank)
    recvbuf = np.empty(n, dtype=np.int64)

    t0 = MPI.Wtime()
    comm.Sendrecv(sendbuf, dest=peer, sendtag=TAG,
                  recvbuf=recvbuf, source=peer, recvtag=TAG)
    dt = MPI.Wtime() - t0

    expected = np.arange(n, dtype=np.int64) + (S + peer)
    got, exp = sha(recvbuf), sha(expected)
    status = "MATCH" if got == exp else "MISMATCH"
    line = (f"[Sendrecv rank {rank} pid {os.getpid()} host {host}] N={n} "
            f"bytes={n*8} t={dt*1e3:.3f} ms  recv_sha256={got[:16]}...  "
            f"expected(S+{peer})={exp[:16]}...  -> {status}")
    lines = comm.gather(line, root=0)
    if rank == 0:
        for l in lines:
            print(l, flush=True)
    assert got == exp


# --------------------------------------------------------------------------
# driver
# --------------------------------------------------------------------------
def launch(args, mode, n):
    cmd = [args.launcher, "-np" if "mpirun" in args.launcher else "-n", "2"]
    if "mpirun" in args.launcher:
        cmd += ["--oversubscribe"]
    cmd += [sys.executable, os.path.abspath(__file__), f"--{mode}", str(n)]
    t0 = time.perf_counter()
    try:
        p = subprocess.run(cmd, capture_output=True, text=True,
                           timeout=args.hard_timeout)
        rc, out = p.returncode, p.stdout + p.stderr
    except subprocess.TimeoutExpired as e:
        rc, out = -999, (e.stdout or b"").decode(errors="ignore") if isinstance(e.stdout, bytes) else (e.stdout or "")
    return rc, out, time.perf_counter() - t0


def deadlocks(args, n, cache):
    if n not in cache:
        rc, out, wall = launch(args, "child", n)
        cache[n] = rc != 0
        verdict = "DEADLOCK (watchdog fired)" if rc != 0 else "completes"
        print(f"  probe N={n:>8} elems = {n*8:>9} bytes -> {verdict:<26} "
              f"[rc={rc}, wall {wall:.2f}s]", flush=True)
        if rc not in (0, 42) and args.verbose:
            print(out)
    return cache[n]


def driver(args):
    user, host, S = machine_seed()
    print(f"user={user} host={host} S={S} driver_pid={os.getpid()}")
    print(f"launcher={args.launcher}  watchdog={WATCHDOG_S}s per step")
    cache = {}

    # step 1: binary search over exponent k
    lo, hi = 4, 20
    if not deadlocks(args, 2 ** hi, cache):
        print(f"No deadlock up to 2**{hi} elements ({2**hi*8} bytes): this MPI "
              f"build buffers everything eagerly at these sizes.")
        first_bad = None
    elif deadlocks(args, 2 ** lo, cache):
        first_bad = 2 ** lo
        print("Deadlocks already at 2**4 elements.")
    else:
        while hi - lo > 1:
            mid = (lo + hi) // 2
            if deadlocks(args, 2 ** mid, cache):
                hi = mid
            else:
                lo = mid
        print(f"=> 2**{lo} completes, 2**{hi} deadlocks. Refining element count...")
        # step 2: exact element count in (2**lo, 2**hi]
        a, b = 2 ** lo, 2 ** hi          # a ok, b bad
        while b - a > 1:
            m = (a + b) // 2
            if deadlocks(args, m, cache):
                b = m
            else:
                a = m
        first_bad = b
        print("=" * 70)
        print(f"EAGER LIMIT: last OK payload = {a} int64 = {a*8} bytes; "
              f"first deadlock = {b} int64 = {b*8} bytes")
        print("=" * 70)

    # step 3: the fix
    for n in sorted({first_bad or 2 ** 20, 2 ** 20}):
        rc, out, _ = launch(args, "fix", n)
        print(out.strip())
        print(f"Sendrecv at N={n}: {'PASS' if rc == 0 else 'FAIL rc=' + str(rc)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--child", type=int)
    ap.add_argument("--fix", type=int)
    ap.add_argument("--launcher", default=shutil.which("mpirun") or "mpiexec")
    ap.add_argument("--hard-timeout", type=float, default=30.0)
    ap.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args()
    if args.child is not None:
        child(args.child)
    elif args.fix is not None:
        fix(args.fix)
    else:
        driver(args)


if __name__ == "__main__":
    main()
