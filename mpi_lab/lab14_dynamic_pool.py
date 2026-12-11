r"""
Lab 4.4 — Master-Worker Dynamic Task Pool with Poison-Pill Termination
======================================================================

Run:  mpirun -np 6 --oversubscribe python3 lab14_dynamic_pool.py   (Windows: mpiexec -n 6 python ...)
      option --no-serial skips the serial baseline (faster)

TASKS
    64 tasks, N_t = 10**12 + (S % 10**6) + t * 9973, t = 0..63.
    Each task = full factorisation by trial division up to sqrt(remaining N)
    (primality falls out: N is prime iff the only factor is N itself).
    Cost is wildly uneven: an N with a small factor finishes in
    microseconds, a prime or a semiprime with two ~10^6 factors needs ~5*10^5
    divisions -> static block decomposition would leave some workers idle.

PROTOCOL  (TAG_WORK = 1, TAG_STOP = 2)
    Rank 0 (scheduler):
      1. send one task to every worker (TAG_WORK)
      2. loop: comm.probe(source=ANY_SOURCE, tag=TAG_WORK, status=st)
               -> recv the result from st.Get_source()
               -> record result + worker busy time
               -> immediately send that worker the next unscheduled task
      3. after all 64 results are in, send a poison pill (TAG_STOP, None)
         to every worker
    Workers: loop { probe; if tag == TAG_STOP: recv and exit;
                    else recv task, compute, send result with TAG_WORK }
    Workers that never get a task (more workers than tasks) are still
    stopped cleanly by the pill.

METRICS
    per worker: tasks processed, busy CPU time (time.process_time inside the
    task), share of total work; load imbalance = max busy / mean busy;
    parallel wall time vs. serial baseline (rank 0 recomputes all 64 tasks
    alone) -> speedup and efficiency = speedup / #workers.

OUTPUT ON MY MACHINE (paste here)
    $ (lab14.log)
    ./run_all.sh: line 9: mpirun: command not found
"""
import argparse
import getpass
import hashlib
import math
import os
import socket
import time

from mpi4py import MPI

TAG_WORK, TAG_STOP = 1, 2
NTASKS = 64


def machine_seed():
    user, host = getpass.getuser(), socket.gethostname()
    return user, host, int(hashlib.sha256(f"{user}@{host}".encode()).hexdigest()[:8], 16)


def factorize(n):
    factors = []
    while n % 2 == 0:
        factors.append(2); n //= 2
    d = 3
    limit = math.isqrt(n)
    while d <= limit:
        if n % d == 0:
            factors.append(d); n //= d
            limit = math.isqrt(n)
        else:
            d += 2
    if n > 1:
        factors.append(n)
    return factors


def run_task(t, n):
    c0 = time.process_time()
    f = factorize(n)
    return {"t": t, "N": n, "factors": f, "prime": len(f) == 1,
            "cpu": time.process_time() - c0, "pid": os.getpid()}


def scheduler(comm, tasks, serial):
    nworkers = comm.Get_size() - 1
    stats = {w: {"tasks": 0, "busy": 0.0} for w in range(1, nworkers + 1)}
    results = {}
    nxt = 0
    t0 = MPI.Wtime()
    for w in range(1, nworkers + 1):              # initial dispatch
        if nxt < len(tasks):
            comm.send(tasks[nxt], dest=w, tag=TAG_WORK); nxt += 1
    while len(results) < len(tasks):              # event loop
        st = MPI.Status()
        comm.probe(source=MPI.ANY_SOURCE, tag=TAG_WORK, status=st)
        w = st.Get_source()
        res = comm.recv(source=w, tag=TAG_WORK)
        results[res["t"]] = (w, res)
        stats[w]["tasks"] += 1
        stats[w]["busy"] += res["cpu"]
        if nxt < len(tasks):
            comm.send(tasks[nxt], dest=w, tag=TAG_WORK); nxt += 1
    t_par = MPI.Wtime() - t0
    for w in range(1, nworkers + 1):              # poison pills
        comm.send(None, dest=w, tag=TAG_STOP)

    t_ser = None
    if serial:
        s0 = time.perf_counter()
        for t, n in tasks:
            assert factorize(n) == results[t][1]["factors"]
        t_ser = time.perf_counter() - s0
    return results, stats, t_par, t_ser


def worker(comm):
    while True:
        st = MPI.Status()
        comm.probe(source=0, tag=MPI.ANY_TAG, status=st)
        if st.Get_tag() == TAG_STOP:
            comm.recv(source=0, tag=TAG_STOP)
            return
        t, n = comm.recv(source=0, tag=TAG_WORK)
        comm.send(run_task(t, n), dest=0, tag=TAG_WORK)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-serial", action="store_true")
    args = ap.parse_args()

    comm = MPI.COMM_WORLD
    rank, size = comm.Get_rank(), comm.Get_size()
    assert size >= 2, "need at least 1 worker"
    user, host, S = machine_seed()
    pids = comm.gather(os.getpid(), root=0)

    if rank == 0:
        tasks = [(t, 10**12 + (S % 10**6) + t * 9973) for t in range(NTASKS)]
        print(f"user={user} host={host} S={S} np={size} (1 scheduler + {size-1} workers) pids={pids}")
        print(f"tasks: N_0={tasks[0][1]} ... N_63={tasks[-1][1]} (step 9973)")
        results, stats, t_par, t_ser = scheduler(comm, tasks, not args.no_serial)

        print(f"\n{'t':>3} {'N':>14} {'worker':>6} {'cpu [ms]':>9}  factors")
        for t in range(NTASKS):
            w, r = results[t]
            fs = "PRIME" if r["prime"] else " x ".join(map(str, r["factors"]))
            print(f"{t:>3} {r['N']:>14} {w:>6} {r['cpu']*1e3:>9.2f}  {fs}")

        busy = [s["busy"] for s in stats.values()]
        total_busy = sum(busy)
        print(f"\n{'worker':>6} {'tasks':>6} {'busy CPU [s]':>13} {'share':>7}")
        for w, s in stats.items():
            print(f"{w:>6} {s['tasks']:>6} {s['busy']:>13.3f} "
                  f"{100*s['busy']/total_busy if total_busy else 0:>6.1f}%")
        mean_busy = total_busy / len(busy)
        print(f"load imbalance (max/mean busy) = {max(busy)/mean_busy:.3f}; "
              f"primes found = {sum(r['prime'] for _, r in results.values())}")
        print(f"parallel wall time = {t_par:.3f} s; sum of task CPU = {total_busy:.3f} s")
        if t_ser is not None:
            sp = t_ser / t_par
            print(f"serial baseline    = {t_ser:.3f} s  -> speedup = {sp:.2f}x, "
                  f"efficiency = {100*sp/(size-1):.1f}% over {size-1} workers")
        print("all workers received TAG_STOP poison pill -> clean shutdown")
    else:
        worker(comm)


if __name__ == "__main__":
    main()
