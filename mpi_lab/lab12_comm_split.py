r"""
Lab 4.2 — Communicator Splitting & Hierarchical Aggregation
===========================================================

Run:  mpirun -np 8 --oversubscribe python3 lab12_comm_split.py   (Windows: mpiexec -n 8 python ...)

STEPS
 1) sub_comm = comm.Split(color=rank % 2, key=rank)
       even world ranks {0,2,4,6} -> color 0, sub_rank 0..3
       odd  world ranks {1,3,5,7} -> color 1, sub_rank 0..3
    shm_comm = comm.Split_type(MPI.COMM_TYPE_SHARED)
       groups ranks that can share memory = same node. On a laptop all 8
       ranks are on one node -> shm_size = 8, shm_rank = world rank.
 2) Each rank: v = default_rng(S + rank).random(500); local total = v.sum().
 3) sub_comm.Exscan(v, prefix, MPI.SUM): rank i gets v_0 + ... + v_{i-1}
    (element-wise, exclusive). On sub_rank 0 the result is UNDEFINED by the
    MPI standard, so we set it to zeros explicitly. Verified against a
    gathered serial np.cumsum.
    The group total is obtained without another reduction: the LAST
    sub_rank computes prefix_total + own_total and broadcasts it.
 4) intercomm = sub_comm.Create_intercomm(local_leader=0, peer_comm=comm,
                                          remote_leader=<world rank of the
                                          other group's sub_rank 0>, tag=77)
    Only the two leaders (sub_rank 0, i.e. world 0 and world 1) exchange
    their group totals with intercomm.sendrecv (dest/source = rank 0 of the
    REMOTE group). Leaders then Bcast the remote total inside sub_comm.
    inter-group checksum = own_group_total + remote_group_total, which must
    equal the world-wide total (checked with comm.allreduce).

OUTPUT ON MY MACHINE (paste here)
    $ (lab12.log)
    ./run_all.sh: line 9: mpirun: command not found
"""
import getpass
import hashlib
import os
import socket

import numpy as np
from mpi4py import MPI

VLEN = 500


def machine_seed():
    user, host = getpass.getuser(), socket.gethostname()
    return user, host, int(hashlib.sha256(f"{user}@{host}".encode()).hexdigest()[:8], 16)


def main():
    comm = MPI.COMM_WORLD
    rank, size = comm.Get_rank(), comm.Get_size()
    user, host, S = machine_seed()
    assert size >= 2

    color = rank % 2
    sub_comm = comm.Split(color, key=rank)
    shm_comm = comm.Split_type(MPI.COMM_TYPE_SHARED, key=rank)
    sub_rank, sub_size = sub_comm.Get_rank(), sub_comm.Get_size()
    shm_rank, shm_size = shm_comm.Get_rank(), shm_comm.Get_size()

    v = np.random.default_rng(S + rank).random(VLEN)
    local_total = float(v.sum())

    prefix = np.zeros(VLEN)
    sub_comm.Exscan(v, prefix, op=MPI.SUM)
    if sub_rank == 0:
        prefix[:] = 0.0                       # undefined on rank 0 -> define it
    prefix_total = float(prefix.sum())

    # verify exscan against serial cumsum
    allv = sub_comm.gather(v, root=0)
    ok_scan = True
    if sub_rank == 0:
        ref = np.vstack([np.zeros(VLEN), np.cumsum(np.vstack(allv), axis=0)[:-1]])
    else:
        ref = None
    ref = sub_comm.bcast(ref, root=0)
    ok_scan = np.allclose(prefix, ref[sub_rank], rtol=0, atol=1e-9)

    # group total from the last rank of the group (prefix + own)
    group_total = sub_comm.bcast(prefix_total + local_total if sub_rank == sub_size - 1 else None,
                                 root=sub_size - 1)

    # inter-communicator between the two colour groups
    remote_leader = 1 if color == 0 else 0           # world rank of the other group's sub_rank 0
    inter = sub_comm.Create_intercomm(0, comm, remote_leader, tag=77)
    remote_total = None
    if sub_rank == 0:
        remote_total = inter.sendrecv(group_total, dest=0, sendtag=5, source=0, recvtag=5)
    remote_total = sub_comm.bcast(remote_total, root=0)
    checksum = group_total + remote_total

    world_total = comm.allreduce(local_total, op=MPI.SUM)
    ok_sum = abs(checksum - world_total) < 1e-8

    row = (rank, os.getpid(), color, sub_rank, shm_rank, shm_size, local_total, prefix_total,
           group_total, remote_total, checksum, ok_scan, ok_sum, inter.Get_remote_size())
    rows = comm.gather(row, root=0)
    if rank == 0:
        print(f"user={user} host={host} S={S} np={size} vector length={VLEN} "
              f"node={MPI.Get_processor_name()}")
        hdr = (f"{'world':>5} {'pid':>7} {'color':>5} {'sub':>4} {'shm':>4} {'shm_sz':>6} "
               f"{'local Σ':>10} {'Exscan Σ':>10} {'group Σ':>10} {'remote Σ':>10} "
               f"{'checksum':>11} {'scan':>5} {'sum':>5} {'rsize':>5}")
        print(hdr)
        print("-" * len(hdr))
        for r in rows:
            print(f"{r[0]:>5} {r[1]:>7} {r[2]:>5} {r[3]:>4} {r[4]:>4} {r[5]:>6} "
                  f"{r[6]:>10.4f} {r[7]:>10.4f} {r[8]:>10.4f} {r[9]:>10.4f} "
                  f"{r[10]:>11.4f} {str(r[11]):>5} {str(r[12]):>5} {r[13]:>5}")
        print(f"world total (comm.allreduce) = {world_total:.6f}; "
              f"inter-group checksum on all ranks matches: {all(r[12] for r in rows)}; "
              f"all Exscan checks pass: {all(r[11] for r in rows)}")

    inter.Free()
    sub_comm.Free()
    shm_comm.Free()


if __name__ == "__main__":
    main()
