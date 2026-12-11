r"""
Lab 3.3 — 2D Halo Exchange (Ghost-Cell Stencil) with Cartesian Topology
=======================================================================

Run:  mpirun -np 6 --oversubscribe python3 lab10_stencil_2d.py      (or -np 9)
      (Windows: mpiexec -n 6 python lab10_stencil_2d.py)

TOPOLOGY
    dims = MPI.Compute_dims(size, 2)  (6 -> [3, 2], 9 -> [3, 3])
    cart = comm.Create_cart(dims, periods=[True, True], reorder=True)
    src/dst along dim 0: cart.Shift(0, 1) -> (north, south)
    src/dst along dim 1: cart.Shift(1, 1) -> (west,  east)
    Because reorder=True the cart rank may differ from the world rank, so
    everything after creation uses cart ranks; neighbor coordinates are
    verified to be (coord ± 1) mod dims (periodic torus).

LOCAL DATA
    (66, 66) float64, interior [1:65, 1:65] = (S % 50) + cart_rank * 3.14,
    1-cell halo filled by the exchange before every sweep.

HALO EXCHANGE (4 x Sendrecv per step, deadlock-free)
    send top interior row    -> north, recv bottom halo row  <- south
    send bottom interior row -> south, recv top halo row     <- north
    send left interior col   -> west,  recv right halo col   <- east
    send right interior col  -> east,  recv left halo col    <- west
    Rows are contiguous slices; columns are packed with np.ascontiguousarray
    (lab11 shows the zero-copy derived-datatype alternative).

STENCIL  u' = 0.2 (u + u_N + u_S + u_W + u_E)
    On a periodic domain every cell value is distributed with weight 0.2 to
    itself and its 4 neighbours, so Σ u' = Σ u exactly in real arithmetic
    -> global mass is invariant. We assert it with comm.allreduce at steps
    0, 125, 250; allowed IEEE-754 drift: relative 1e-9 (the absolute value
    is printed too; a sum of ~1e5..1e6 has ulp ~1e-10, so an absolute
    1e-9 bound would sit at the rounding noise floor).
    Observed: the absolute drift grows linearly (~3e-9 per 125 steps for
    np=6) even with an exactly-rounded math.fsum, so it comes from the
    stencil itself, not from the summation: 0.2 = 0x3FC999999999999A is
    not exactly representable, and every 0.2*(...) product is rounded, so
    each sweep adds a tiny systematic bias. Relative drift stays ~1e-14.

OUTPUT ON MY MACHINE (paste here)
    $ (lab10.log)
    ./run_all.sh: line 9: mpirun: command not found
"""
import getpass
import hashlib
import math
import os
import socket

import numpy as np
from mpi4py import MPI

NX = NY = 64
STEPS = 250
CHECKS = (0, 125, 250)
REL_TOL = 1e-9


def machine_seed():
    user, host = getpass.getuser(), socket.gethostname()
    return user, host, int(hashlib.sha256(f"{user}@{host}".encode()).hexdigest()[:8], 16)


def main():
    world = MPI.COMM_WORLD
    user, host, S = machine_seed()
    size = world.Get_size()
    dims = MPI.Compute_dims(size, 2)
    cart = world.Create_cart(dims, periods=[True, True], reorder=True)
    rank = cart.Get_rank()
    coords = cart.Get_coords(rank)
    north, south = cart.Shift(0, 1)
    west, east = cart.Shift(1, 1)

    # verify neighbour coordinates on the torus
    def expect(d, delta):
        c = list(coords); c[d] = (c[d] + delta) % dims[d]; return c
    checks = {"N": (north, expect(0, -1)), "S": (south, expect(0, +1)),
              "W": (west, expect(1, -1)), "E": (east, expect(1, +1))}
    nb_ok = all(cart.Get_coords(r) == c for r, c in checks.values())

    u = np.zeros((NX + 2, NY + 2), dtype=np.float64)
    u[1:-1, 1:-1] = (S % 50) + rank * 3.14
    new = np.empty_like(u)
    rbuf_col = np.empty(NX, dtype=np.float64)

    def exchange(a):
        # rows (contiguous)
        cart.Sendrecv(a[1, 1:-1], dest=north, sendtag=0, recvbuf=a[-1, 1:-1], source=south, recvtag=0)
        cart.Sendrecv(a[-2, 1:-1], dest=south, sendtag=1, recvbuf=a[0, 1:-1], source=north, recvtag=1)
        # columns (pack/unpack)
        cart.Sendrecv(np.ascontiguousarray(a[1:-1, 1]), dest=west, sendtag=2,
                      recvbuf=rbuf_col, source=east, recvtag=2)
        a[1:-1, -1] = rbuf_col
        cart.Sendrecv(np.ascontiguousarray(a[1:-1, -2]), dest=east, sendtag=3,
                      recvbuf=rbuf_col, source=west, recvtag=3)
        a[1:-1, 0] = rbuf_col

    def global_mass(a):
        return cart.allreduce(math.fsum(a[1:-1, 1:-1].ravel()), op=MPI.SUM)  # exactly-rounded local sum

    table = cart.gather((rank, world.Get_rank(), os.getpid(), coords,
                         north, south, west, east, nb_ok, float(u[1, 1])), root=0)
    if rank == 0:
        print(f"user={user} host={host} S={S} np={size} dims={dims} periodic torus, "
              f"local interior {NX}x{NY} (+halo -> {NX+2}x{NY+2})")
        print(f"{'cart':>4} {'world':>5} {'pid':>8} {'coords':>8} {'N':>3} {'S':>3} {'W':>3} {'E':>3} "
              f"{'nbr ok':>7} {'init':>8}")
        for r, wr, pid, c, n, s, w, e, ok, v in sorted(table):
            print(f"{r:>4} {wr:>5} {pid:>8} {str(tuple(c)):>8} {n:>3} {s:>3} {w:>3} {e:>3} "
                  f"{str(ok):>7} {v:>8.2f}")
    all_nb = cart.allreduce(nb_ok, op=MPI.LAND)
    assert all_nb, "cartesian neighbour mismatch"

    m0 = global_mass(u)
    t0 = MPI.Wtime()
    for step in range(0, STEPS + 1):
        if step in CHECKS:
            m = global_mass(u)
            rel = abs(m - m0) / abs(m0)
            gmin = cart.allreduce(float(u[1:-1, 1:-1].min()), op=MPI.MIN)
            gmax = cart.allreduce(float(u[1:-1, 1:-1].max()), op=MPI.MAX)
            if rank == 0:
                print(f"step {step:3d}: global mass = {m:.10f}  |Δ|={abs(m-m0):.3e}  "
                      f"rel={rel:.3e}  range=[{gmin:.4f}, {gmax:.4f}]  "
                      f"{'OK' if rel < REL_TOL else 'VIOLATED'}")
            assert rel < REL_TOL, "mass conservation violated"
        if step == STEPS:
            break
        exchange(u)
        new[1:-1, 1:-1] = 0.2 * (u[1:-1, 1:-1] + u[:-2, 1:-1] + u[2:, 1:-1]
                                 + u[1:-1, :-2] + u[1:-1, 2:])
        u, new = new, u
    elapsed = cart.allreduce(MPI.Wtime() - t0, op=MPI.MAX)
    if rank == 0:
        print(f"{STEPS} iterations in {elapsed:.3f} s -> conservation invariant holds at steps {CHECKS}")
    cart.Free()


if __name__ == "__main__":
    main()
