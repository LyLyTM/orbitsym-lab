"""Benchmark tables for orbitsym-lab (exact Fraction arithmetic)."""
import collections
import random
import time
from fractions import Fraction as F

from orbitsym.core import (
    alltoall, alltoall_offset, check_reduction, data_parallel, dp_tp_grid,
    master_worker, naive_finish_estimate, node_delays, orbits_of,
    pipeline, placement_delays, random_programs, ring, ring_bidir,
    rotation_gen, orbits_from_generators, simulate_full,
    simulate_reduced, simulate_shared_channel, symmetry_group,
    symmetry_group_reorder, torus2d, tree_broadcast, uniform_delays,
    with_barriers, barrier,
)


def table(title):
    print(f"\n## {title}")


def fmt(vals):
    return "[" + ", ".join(str(v) for v in vals) + "]"


def main():
    t0 = time.time()
    table("1. Structured families: group, orbits, events full -> reduced")
    fams = [("ring6", ring(6)), ("ring_bidir6", ring_bidir(6)),
            ("alltoall_offset6", alltoall_offset(6)),
            ("alltoall_id6", alltoall(6)),
            ("master_worker6", master_worker(6)),
            ("pipeline6", pipeline(6)),
            ("tree7", tree_broadcast(7)),
            ("data_parallel6", data_parallel(6)),
            ("dp2x_tp3", dp_tp_grid(2, 3))]
    for name, progs in fams:
        n = len(progs)
        r = check_reduction(progs, uniform_delays(n))
        print(f"{name:18s} |G|={r['group_size']:4d} orbits={len(r['orbits'])} "
              f"events {r['events_full']}->{r['events_reduced']} "
              f"exact={r['timelines_equal']}")

    table("2. Trace order: exact group vs reorder-insensitive group")
    for name, progs in fams:
        n = len(progs)
        d = uniform_delays(n)
        print(f"{name:18s} exact={len(symmetry_group(progs, d)):4d} "
              f"reorder={len(symmetry_group_reorder(progs, d)):4d}")
    progs, d = master_worker(6), uniform_delays(6)
    gr = symmetry_group_reorder(progs, d)
    for inj in (F(0), F(1, 2)):
        print(f"master_worker inject={inj} full="
              f"{fmt(simulate_full(progs, d, inject=inj)[0])} "
              f"reorder-reduced="
              f"{fmt(simulate_reduced(progs, d, gr, inject=inj)[0])}")

    table("3. Placement: delay structure splits orbits")
    cases = [("ring8 uniform", ring(8), uniform_delays(8)),
             ("ring8 node4", ring(8), node_delays(8, 4)),
             ("ring8 node2", ring(8), node_delays(8, 2)),
             ("a2a_offset6 node3", alltoall_offset(6), node_delays(6, 3)),
             ("dp2x_tp3 node3", dp_tp_grid(2, 3), node_delays(6, 3)),
             ("ring6 line", ring(6), placement_delays(range(6)))]
    for name, progs, d in cases:
        r = check_reduction(progs, d)
        print(f"{name:20s} |G|={r['group_size']:3d} orbits={r['orbits']} "
              f"finish={fmt(r['finish_full'])} exact={r['timelines_equal']}")

    table("4. Placement-blind (program-only) orbits: how wrong?")
    wrong = 0
    maxerr = F(0)
    groups = collections.Counter()
    for seed in range(100):
        rng = random.Random(seed)
        pos = rng.sample(range(20), 6)
        progs, d = ring(6), placement_delays(pos)
        groups[len(symmetry_group(progs, d))]+=1
        f = simulate_full(progs, d)[0]
        est = naive_finish_estimate(progs, d, "program_only")
        err = max(abs(a - b) for a, b in zip(f, est))
        maxerr = max(maxerr, err)
        wrong += err > 0
    print(f"ring6 random line placement x100: true |G| dist={dict(groups)} "
          f"naive wrong {wrong}/100 max finish error={maxerr}")

    table("5. One slow link (ring6)")
    progs, d0 = ring(6), uniform_delays(6)
    for slow in (F(2), F(5), F(10), F(20)):
        d = [list(row) for row in d0]
        d[0][1] = slow
        d = tuple(tuple(row) for row in d)
        print(f"link 0->1 delay={slow}: |G|={len(symmetry_group(progs, d))} "
              f"finish={fmt(simulate_full(progs, d)[0])}")
    pb = tuple(p + (barrier(F(1, 2)),)
               for p in with_barriers(ring(6, rounds=3), every=3))
    d = [list(row) for row in d0]
    d[0][1] = F(10)
    d = tuple(tuple(row) for row in d)
    print(f"same + barriers + final barrier: finish="
          f"{fmt(simulate_full(pb, d)[0])}")

    table("6. Traffic-dependent delay (shared channel, rank-id ties)")
    for n in (2, 3, 4, 5, 6):
        progs, d = alltoall(n), uniform_delays(n)
        print(f"alltoall n={n}: independent={fmt(simulate_full(progs, d)[0])} "
              f"shared={fmt(simulate_shared_channel(progs, d)[0])}")

    table("7. Pipeline: one representative per stage shape is wrong")
    for n in (4, 5, 6, 8):
        progs, d = pipeline(n), uniform_delays(n)
        f = simulate_full(progs, d)[0]
        est = naive_finish_estimate(progs, d, "one_per_shape")
        print(f"pipeline{n}: full={fmt(f)} naive={fmt(est)} "
              f"maxerr={max(abs(a-b) for a, b in zip(f, est))}")

    table("8. Scaling by generators + random-program census")
    for n in (16, 64, 256, 1024, 4096):
        orb = orbits_from_generators([rotation_gen(n)], n)
        print(f"ring n={n}: orbits={len(orb)} events {9*n}->9 "
              f"ratio={n}x")
    for a, b in ((4, 4), (16, 16), (64, 64)):
        gens = [tuple(((x + 1) % a) * b + y for x in range(a)
                      for y in range(b)),
                tuple(x * b + (y + 1) % b for x in range(a)
                      for y in range(b))]
        print(f"torus {a}x{b}: orbits="
              f"{len(orbits_from_generators(gens, a*b))} "
              f"events {18*a*b}->18 ratio={a*b}x")
    for n, pairs in ((4, 6), (5, 8)):
        gs = collections.Counter()
        exact = 0
        for seed in range(200):
            progs = random_programs(n, pairs, seed=seed)
            r = check_reduction(progs, uniform_delays(n))
            gs[r["group_size"]] += 1
            exact += r["timelines_equal"]
        print(f"random programs n={n} x200: |G| dist={dict(sorted(gs.items()))} "
              f"reduction exact {exact}/200")

    print(f"\nTotal {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
