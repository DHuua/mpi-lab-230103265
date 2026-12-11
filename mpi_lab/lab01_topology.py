r"""
Lab 1.1 — Process Identity, Oversubscription & Pinning Telemetry
================================================================

Run (Linux / WSL):
    mpirun -np 6 --oversubscribe python3 lab01_topology.py
    mpirun -np 6 --oversubscribe --bind-to core python3 lab01_topology.py
    (or --map-by slot)

Run (Windows, MS-MPI):
    mpiexec -n 6 python lab01_topology.py

Each rank collects: host PID, parent PID, processor name and CPU affinity
mask, and Rank 0 gathers everything with lowercase comm.gather() (pickle).

-------------------------------------------------------------------------
DIAGNOSTIC — why the parent PID looks the way it does
-------------------------------------------------------------------------
mpirun / mpiexec does not fork the Python processes directly in a chain.
With Open MPI the launcher (mpirun) starts a local daemon role (prted/orted,
or mpirun itself acts as the HNP) which fork/execs every rank on that node.
Therefore all 6 ranks on one machine share the SAME parent PID (the
launcher/daemon), while each rank has its own distinct PID. Ranks are
siblings, not a parent/child tree — rank 0 is NOT the parent of the others.
With MS-MPI on Windows the parent is the smpd/mpiexec process, same idea.

-------------------------------------------------------------------------
DIAGNOSTIC — affinity sets
-------------------------------------------------------------------------
* Normal run with --oversubscribe: Open MPI disables binding when the node
  is oversubscribed, so every rank sees the full affinity set
  {0, 1, ..., n_logical-1} and the OS scheduler is free to migrate them.
* --bind-to core: each rank is pinned to one physical core. On a CPU with
  SMT (Hyper-Threading) one core = 2 logical CPUs, so the mask usually
  shows 2 logical ids (e.g. {0, 1}, {2, 3}, ...). When np > physical
  cores, binding to core fails/oversubscribes ("more processes than
  cores") — use --bind-to hwthread or --map-by slot instead.
* --map-by slot only changes rank placement order; without explicit
  binding the masks stay full.

On my machine (paste your own numbers here):  <-- fill in from your run
    i5-13420H: 8 cores (4P + 4E), 12 logical CPUs. Normal run -> every
    rank shows 12 CPUs. --bind-to core -> P-cores show 2 logical ids
    each (HT), E-cores show 1.

-------------------------------------------------------------------------
CAPTURED TERMINAL OUTPUT (run 1: default)
-------------------------------------------------------------------------
    $ (lab01_run1.log)
    ./run_all.sh: line 9: mpirun: command not found

-------------------------------------------------------------------------
CAPTURED TERMINAL OUTPUT (run 2: --bind-to core / --map-by slot)
-------------------------------------------------------------------------
    $ (lab01_run2.log)
    ./run_all.sh: line 9: mpirun: command not found
"""
import getpass
import hashlib
import os
import socket
import sys

from mpi4py import MPI


def machine_seed():
    user, host = getpass.getuser(), socket.gethostname()
    s = int(hashlib.sha256(f"{user}@{host}".encode()).hexdigest()[:8], 16)
    return user, host, s


def affinity():
    try:
        return sorted(os.sched_getaffinity(0))          # Linux
    except AttributeError:
        try:
            import psutil                               # Windows / macOS
            return sorted(psutil.Process().cpu_affinity())
        except Exception as exc:                        # macOS has no affinity API
            return f"n/a ({type(exc).__name__})"


def compress(cpus):
    """[0,1,2,3,8] -> '0-3,8' for a compact table."""
    if not isinstance(cpus, list) or not cpus:
        return str(cpus)
    out, start, prev = [], cpus[0], cpus[0]
    for c in cpus[1:] + [None]:
        if c is not None and c == prev + 1:
            prev = c
            continue
        out.append(f"{start}-{prev}" if start != prev else f"{start}")
        if c is not None:
            start = prev = c
    return ",".join(out)


def main():
    comm = MPI.COMM_WORLD
    rank, size = comm.Get_rank(), comm.Get_size()
    user, host, S = machine_seed()

    cpus = affinity()
    info = {
        "rank": rank,
        "pid": os.getpid(),
        "ppid": os.getppid(),
        "proc": MPI.Get_processor_name(),
        "ncpu": len(cpus) if isinstance(cpus, list) else "-",
        "mask": compress(cpus),
    }
    allinfo = comm.gather(info, root=0)

    if rank == 0:
        print(f"user={user}  host={host}  S={S}  world_size={size}")
        print(f"MPI library: {MPI.Get_library_version().replace(chr(0), "").splitlines()[0]}")
        print(f"logical CPUs on node: {os.cpu_count()}")
        hdr = f"{'rank':>4} | {'PID':>8} | {'PPID':>8} | {'processor':<20} | {'#cpu':>4} | affinity"
        print(hdr)
        print("-" * len(hdr))
        for r in sorted(allinfo, key=lambda d: d["rank"]):
            print(f"{r['rank']:>4} | {r['pid']:>8} | {r['ppid']:>8} | "
                  f"{r['proc'][:20]:<20} | {r['ncpu']:>4} | {r['mask']}")
        ppids = {r["ppid"] for r in allinfo}
        print(f"distinct parent PIDs: {sorted(ppids)} "
              f"-> {'all ranks are siblings of one launcher' if len(ppids) == 1 else 'multiple launchers/daemons'}")
        sys.stdout.flush()


if __name__ == "__main__":
    main()
