r"""
Lab 3.2 — Parallel Monte Carlo Integration with Sub-Stream Independence
=======================================================================

Run:  mpirun -np 8 --oversubscribe python3 lab09_mc_integral.py   (Windows: mpiexec -n 8 python ...)

    I = ∫_[0,1]^5 exp(-(x1²+x2²+x3²+x4²+x5²)) · cos(x1·x2 + x3 - x4·x5) dx

STREAMS
    SeedSequence(S).spawn(size) produces `size` child SeedSequences with
    spawn_key (0,), (1,), ... Each child hashes (entropy=S, spawn_key) into
    a 128-bit+ state for PCG64, so streams are statistically independent
    by construction, unlike seeding with S or S + rank (identical streams or
    correlated low-entropy seeds in legacy generators such as MT19937
    seeded via np.random.seed). Every rank builds the same list and takes
    child[rank]; no communication needed.

ESTIMATOR
    Each rank draws 2,500,000 points (in chunks to limit RAM), and
    accumulates  n,  Σf,  Σf².  ONE comm.Allreduce(SUM) on the 3-vector
    gives the global sums on every rank:
        mean  = Σf / N
        s²    = (Σf² - N·mean²) / (N - 1)        (pooled sample variance)
        SE    = sqrt(s² / N)
        99% CI = mean ± z_0.995 · SE,  z_0.995 = 2.5758293035489
    (For very large N, Σf² - N·mean² is numerically fine here because
    f ∈ [-1, 1] and the variance is O(0.1); Kahan/Welford is not needed.)

OUTPUT ON MY MACHINE (paste here)
    $ (lab09.log)
    ./run_all.sh: line 9: mpirun: command not found
"""
import getpass
import hashlib
import os
import socket

import numpy as np
from mpi4py import MPI

N_PER_RANK = 2_500_000
CHUNK = 250_000
Z99 = 2.5758293035489004


def machine_seed():
    user, host = getpass.getuser(), socket.gethostname()
    return user, host, int(hashlib.sha256(f"{user}@{host}".encode()).hexdigest()[:8], 16)


def f(x):
    r2 = np.einsum("ij,ij->i", x, x)
    phase = x[:, 0] * x[:, 1] + x[:, 2] - x[:, 3] * x[:, 4]
    return np.exp(-r2) * np.cos(phase)


def main():
    comm = MPI.COMM_WORLD
    rank, size = comm.Get_rank(), comm.Get_size()
    user, host, S = machine_seed()

    children = np.random.SeedSequence(S).spawn(size)
    mine = children[rank]
    rng = np.random.Generator(np.random.PCG64(mine))

    t0 = MPI.Wtime()
    acc = np.zeros(3, dtype=np.float64)       # n, sum f, sum f^2
    done = 0
    while done < N_PER_RANK:
        m = min(CHUNK, N_PER_RANK - done)
        v = f(rng.random((m, 5)))
        acc += (m, v.sum(), np.dot(v, v))
        done += m
    t_local = MPI.Wtime() - t0

    tot = np.empty(3, dtype=np.float64)
    comm.Allreduce(acc, tot, op=MPI.SUM)      # the single reduction pass

    N, s1, s2 = tot
    mean = s1 / N
    var = (s2 - N * mean * mean) / (N - 1)
    se = np.sqrt(var / N)

    info = comm.gather((rank, os.getpid(), mine.spawn_key, int(mine.generate_state(1)[0]),
                        acc[1] / acc[0], t_local), root=0)
    if rank == 0:
        print(f"user={user} host={host} S={S} np={size} samples/rank={N_PER_RANK:,} total={int(N):,}")
        print(f"{'rank':>4} {'pid':>8} {'spawn_key':>10} {'state[0]':>12} {'local mean':>12} {'t [s]':>7}")
        for r, pid, key, st, lm, t in info:
            print(f"{r:>4} {pid:>8} {str(key):>10} {st:>12} {lm:>12.8f} {t:>7.2f}")
        print()
        print(f"I  ≈ {mean:.10f}")
        print(f"pooled sample variance s² = {var:.10f}   std error = {se:.3e}")
        print(f"99% CI = [{mean - Z99*se:.10f}, {mean + Z99*se:.10f}]  (±{Z99*se:.2e})")
    # every rank has the same numbers after Allreduce
    assert comm.allreduce(mean, op=MPI.MAX) == comm.allreduce(mean, op=MPI.MIN)


if __name__ == "__main__":
    main()
