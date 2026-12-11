r"""
Lab 2.1 — Wildcard Tag Collision & Out-of-Order Envelope Matching
=================================================================

Run:  mpirun -np 5 python3 lab05_tag_forensics.py   (Windows: mpiexec -n 5 python ...)
      optional: --trials 20 --jitter 0.002  (random worker delay in seconds)

FAULTY PATTERN
    Rank 0 receives 8 messages with (ANY_SOURCE, ANY_TAG) and stores them as
    results[(source, step)] where `step` is just the arrival counter 0..7.
    MPI only guarantees non-overtaking order between ONE sender/receiver pair
    on the same communicator. Across different senders there is no ordering
    at all, so worker 3's phase-2 message can be matched before worker 1's
    phase-1 message. Consequences:
      * `step` has no relation to the phase -> keys like (3, 2) may hold a
        phase-1 value or a phase-2 value depending on timing;
      * any code that assumes steps 0..3 == phase 1 and 4..7 == phase 2 is
        silently corrupted (no crash, no error, just wrong aggregation).

DIAGNOSTIC METRICS (per trial)
    out_of_order : at least one phase-2 message was received while a
                   phase-1 message from a DIFFERENT worker was still pending
    misaligned   : number of steps 0..3 that hold a phase-2 payload
                   (= the step-aligned aggregation is wrong)

FIX
    Strict phase barrier on the receiver, asynchronous arrival inside a phase:
        for phase in (1, 2):
            for _ in workers:
                comm.probe(source=ANY_SOURCE, tag=phase, status=st)
                src = st.Get_source()
                val = comm.recv(source=src, tag=phase)
    probe with an explicit tag only matches envelopes of the current phase,
    so phase-2 messages wait in the unexpected-message queue until phase 1
    is complete, while workers inside a phase are still served first-come
    first-served. Results are keyed by (source, phase) and checked against
    S + source*100 + phase.

OUTPUT ON MY MACHINE (paste here)
    $ (lab05.log)
    ./run_all.sh: line 9: mpirun: command not found
"""
import argparse
import getpass
import hashlib
import os
import socket
import time

import numpy as np
from mpi4py import MPI


def machine_seed():
    user, host = getpass.getuser(), socket.gethostname()
    return user, host, int(hashlib.sha256(f"{user}@{host}".encode()).hexdigest()[:8], 16)


def worker(comm, rank, S, rng, jitter):
    for phase in [1, 2]:
        if jitter > 0:
            time.sleep(rng.uniform(0, jitter))
        payload = (S + rank * 100 + phase)
        comm.send(payload, dest=0, tag=phase)


def faulty_collector(comm, nworkers):
    results, order = {}, []
    for step in range(2 * nworkers):
        status = MPI.Status()
        val = comm.recv(source=MPI.ANY_SOURCE, tag=MPI.ANY_TAG, status=status)
        results[(status.Get_source(), step)] = val
        order.append((status.Get_source(), status.Get_tag()))
    return results, order


def fixed_collector(comm, nworkers):
    results, order = {}, []
    for phase in (1, 2):
        for _ in range(nworkers):
            st = MPI.Status()
            comm.probe(source=MPI.ANY_SOURCE, tag=phase, status=st)
            src = st.Get_source()
            val = comm.recv(source=src, tag=phase)
            results[(src, phase)] = val
            order.append((src, phase))
    return results, order


def analyse(order, nworkers):
    """return (out_of_order flag, #misaligned steps)."""
    pending_p1 = set(range(1, nworkers + 1))
    ooo = False
    for src, tag in order:
        if tag == 1:
            pending_p1.discard(src)
        elif tag == 2 and (pending_p1 - {src}):
            ooo = True
    misaligned = sum(1 for src, tag in order[:nworkers] if tag == 2)
    return ooo, misaligned


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=20)
    ap.add_argument("--jitter", type=float, default=0.0)
    args = ap.parse_args()

    comm = MPI.COMM_WORLD
    rank, size = comm.Get_rank(), comm.Get_size()
    assert size == 5, "this lab is defined for -np 5"
    nworkers = size - 1
    user, host, S = machine_seed()
    rng = np.random.default_rng(S + rank)
    pids = comm.gather(os.getpid(), root=0)

    if rank == 0:
        print(f"user={user} host={host} S={S} pids={pids} trials={args.trials} jitter={args.jitter}s")
        print("\n--- FAULTY collector (ANY_SOURCE + ANY_TAG, step-indexed) ---")

    n_ooo, total_mis = 0, 0
    for trial in range(args.trials):
        comm.Barrier()
        if rank == 0:
            _, order = faulty_collector(comm, nworkers)
            ooo, mis = analyse(order, nworkers)
            n_ooo += ooo
            total_mis += mis
            seq = " ".join(f"{s}:p{t}" for s, t in order)
            print(f"trial {trial:2d}: {seq}   out_of_order={'YES' if ooo else 'no '} misaligned_steps={mis}")
        else:
            worker(comm, rank, S, rng, args.jitter)
    if rank == 0:
        print(f"==> phase-2 overtook a pending phase-1 (other worker) in {n_ooo}/{args.trials} "
              f"trials ({100*n_ooo/args.trials:.0f}%), misaligned steps total={total_mis}")
        print("\n--- FIXED collector (probe with explicit phase tag) ---")

    all_ok = True
    for trial in range(args.trials):
        comm.Barrier()
        if rank == 0:
            res, order = fixed_collector(comm, nworkers)
            ooo, mis = analyse(order, nworkers)
            expected = {(w, p): S + w * 100 + p for w in range(1, nworkers + 1) for p in (1, 2)}
            ok = (res == expected) and not ooo and mis == 0
            all_ok &= ok
            if trial < 5 or not ok:
                seq = " ".join(f"{s}:p{t}" for s, t in order)
                print(f"trial {trial:2d}: {seq}   values_ok={res == expected} out_of_order={ooo}")
        else:
            worker(comm, rank, S, rng, args.jitter)
    if rank == 0:
        print(f"... ({args.trials} trials) deterministic phase reconstruction: "
              f"{'ALL PASS' if all_ok else 'FAILURES'}")
        print("reconstructed table (source, phase) -> payload:")
        for k in sorted(res):
            print(f"   {k} -> {res[k]}")


if __name__ == "__main__":
    main()
