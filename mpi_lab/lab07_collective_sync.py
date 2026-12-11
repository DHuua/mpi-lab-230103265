r"""
Lab 2.3 — Collective Divergence & Conditional Barrier Deadlock
==============================================================

Run:  mpirun -np 4 python3 lab07_collective_sync.py   (Windows: mpiexec -n 4 python ...)

FAULTY LOGIC
    for it in range(1, 500):
        res = abs(np.sin(S + rank * it))
        if res < 0.05: break                       # <-- LOCAL decision
        global_max = comm.allreduce(res, op=MPI.MAX)
    Collectives must be called by ALL ranks of the communicator, the same
    number of times, in the same order. The first rank whose own residual
    drops below 0.05 leaves the loop and never calls allreduce again; the
    other ranks enter allreduce for that iteration and wait forever for a
    contribution that never comes -> collective hang (deadlock), no error.

REPRODUCTION WITHOUT FREEZING THE TERMINAL
    The faulty loop runs on a duplicated communicator using the
    non-blocking comm.Iallreduce + a 2-second polling watchdog, so the
    script can detect "stuck in allreduce at iteration X" and keep going.
    Afterwards the abandoned collectives are drained (every rank tops up its
    number of posted Iallreduce calls to the global maximum) so MPI_Finalize
    is clean. The exact exit iteration is also predicted analytically
    (first it with |sin(S + r*it)| < 0.05 per rank) and both must agree.

    Side observation: for rank 0 the residual |sin(S + 0*it)| = |sin(S)| is
    CONSTANT, so rank 0 can never converge unless |sin(S)| < 0.05.

FIXED TERMINATION PROTOCOLS (all ranks decide together, every iteration)
  A) "stop when ANY rank converges" (same intent as the faulty early exit):
        stop = comm.allreduce(res < tol, op=MPI.LOR)
  B) "stop when ALL ranks have converged" (sticky per-rank flag, residual
     frozen once converged):
        stop = comm.allreduce(done, op=MPI.LAND)
  In both cases the converged global residual is reported with an
  allreduce(MPI.MAX) in the same iteration, so every rank exits at the
  identical iteration with the identical value.

OUTPUT ON MY MACHINE (paste here)
    $ (lab07.log)
    ./run_all.sh: line 9: mpirun: command not found
"""
import getpass
import hashlib
import os
import socket

import numpy as np
from mpi4py import MPI

TOL = 0.05
MAX_IT = 500
WATCHDOG = 2.0


def machine_seed():
    user, host = getpass.getuser(), socket.gethostname()
    return user, host, int(hashlib.sha256(f"{user}@{host}".encode()).hexdigest()[:8], 16)


def residual(S, rank, it):
    return abs(np.sin(S + rank * it))


def first_exit(S, rank):
    for it in range(1, MAX_IT):
        if residual(S, rank, it) < TOL:
            return it
    return None


def faulty(world, S):
    rank = world.Get_rank()
    comm = world.Dup()                      # sacrificial communicator
    posted, state = 0, ("finished all iterations", None)
    for it in range(1, MAX_IT):
        res = residual(S, rank, it)
        if res < TOL:
            state = ("EXITED loop (own res < tol)", it)
            break
        sb = np.array([res]); rb = np.empty(1)
        req = comm.Iallreduce(sb, rb, op=MPI.MAX)
        posted += 1
        t0 = MPI.Wtime()
        while not req.Test():
            if MPI.Wtime() - t0 > WATCHDOG:
                break
        else:
            continue
        state = ("HUNG inside allreduce", it)
        pending = req
        break
    # ---- drain abandoned collectives so Finalize is clean ----------------
    need = world.allreduce(posted, op=MPI.MAX)
    reqs = []
    if state[0].startswith("HUNG"):
        reqs.append(pending)
    keep = []
    for _ in range(need - posted):
        sb = np.zeros(1); rb = np.empty(1)
        keep.append((sb, rb))
        reqs.append(comm.Iallreduce(sb, rb, op=MPI.MAX))
    MPI.Request.Waitall(reqs)
    comm.Free()
    return state, posted


def fixed_any(comm, S):
    rank = comm.Get_rank()
    for it in range(1, MAX_IT):
        res = residual(S, rank, it)
        stop = comm.allreduce(res < TOL, op=MPI.LOR)
        gmax = comm.allreduce(res, op=MPI.MAX)
        gmin = comm.allreduce(res, op=MPI.MIN)
        if stop:
            return it, gmin, gmax
    return None, gmin, gmax


def fixed_all(comm, S):
    rank = comm.Get_rank()
    done, frozen = False, None
    trace = []
    for it in range(1, MAX_IT):
        if not done:
            res = residual(S, rank, it)
            if res < TOL:
                done, frozen = True, res
        cur = frozen if done else res
        all_done = comm.allreduce(done, op=MPI.LAND)
        n_done = comm.allreduce(int(done), op=MPI.SUM)
        gmax = comm.allreduce(cur, op=MPI.MAX)
        if not trace or n_done != trace[-1][1]:
            trace.append((it, n_done, gmax))
        if all_done:
            return it, gmax, trace
    return None, gmax, trace


def main():
    comm = MPI.COMM_WORLD
    rank, size = comm.Get_rank(), comm.Get_size()
    user, host, S = machine_seed()

    predicted = comm.gather((rank, os.getpid(), first_exit(S, rank),
                             float(residual(S, rank, first_exit(S, rank) or 1))), root=0)
    if rank == 0:
        print(f"user={user} host={host} S={S} np={size} tol={TOL}")
        print(f"|sin(S)| = {abs(np.sin(S)):.6f}  (rank 0 residual is constant)")
        print("analytic first local exit per rank:")
        for r, pid, it, res in predicted:
            print(f"   rank {r} pid {pid}: " +
                  (f"it={it} res={res:.6f}" if it else "never below tol in 1..499"))
        exits = [p[2] for p in predicted if p[2]]
        print(f"=> first rank to leave the loop exits at iteration {min(exits) if exits else None}")
        print("\n--- FAULTY run (Iallreduce + 2 s watchdog) ---")

    state, posted = faulty(comm, S)
    states = comm.gather((rank, state, posted), root=0)
    if rank == 0:
        for r, (what, it), p in states:
            print(f"   rank {r}: {what:<30} at it={it}  (collectives posted={p})")
        hung = [s for s in states if s[1][0].startswith("HUNG")]
        print(f"=> {len(hung)} rank(s) deadlocked in allreduce at iteration "
              f"{hung[0][1][1] if hung else '-'}")

    it_a, gmin_a, gmax_a = fixed_any(comm, S)
    it_b, gmax_b, trace = fixed_all(comm, S)
    if rank == 0:
        print("\n--- FIXED A: stop when ANY rank converged (MPI.LOR) ---")
        print(f"   all ranks stop together at it={it_a}; global min res={gmin_a:.6f}, "
              f"global max res={gmax_a:.6f}")
        print("--- FIXED B: stop when ALL ranks converged (MPI.LAND, sticky flags) ---")
        for it, nd, gm in trace:
            print(f"   it={it:3d}: converged ranks={nd}/{size}  global max res={gm:.6f}")
        if it_b:
            print(f"   all ranks stop together at it={it_b}; converged global residual={gmax_b:.6f}")
        else:
            print(f"   NOT converged within {MAX_IT-1} iterations (loop ended synchronously, no hang); "
                  f"final global max res={gmax_b:.6f}")


if __name__ == "__main__":
    main()
