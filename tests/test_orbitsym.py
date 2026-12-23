import unittest
from fractions import Fraction as F

from orbitsym.core import (
    alltoall, alltoall_offset, barrier, check_reduction, data_parallel,
    dp_tp_grid, heterogeneous_compute, is_symmetry, master_worker,
    naive_finish_estimate, node_delays, orbit_finish_spread,
    orbits_from_generators, orbits_of, pipeline, placement_delays,
    random_programs, ring, ring_bidir, rotation_gen, send, recv,
    simulate_full, simulate_reduced, simulate_shared_channel,
    symmetry_group, symmetry_group_reorder, torus2d, tree_broadcast,
    uniform_delays, with_barriers,
)


class TestExactReduction(unittest.TestCase):
    def assert_exact(self, progs, delays, **kw):
        r = check_reduction(progs, delays, **kw)
        self.assertTrue(r["timelines_equal"])
        self.assertEqual(r["finish_full"], r["finish_reduced"])
        return r

    def test_ring_one_orbit(self):
        r = self.assert_exact(ring(6), uniform_delays(6))
        self.assertEqual(r["group_size"], 6)
        self.assertEqual(r["orbits"], [[0, 1, 2, 3, 4, 5]])
        self.assertEqual(r["events_full"], 54)
        self.assertEqual(r["events_reduced"], 9)
        self.assertEqual(r["finish_full"], [F(9)] * 6)

    def test_ring_bidir(self):
        r = self.assert_exact(ring_bidir(6), uniform_delays(6))
        self.assertEqual(r["group_size"], 6)
        self.assertEqual(r["finish_full"], [F(6)] * 6)

    def test_alltoall_offset_rotations(self):
        r = self.assert_exact(alltoall_offset(5), uniform_delays(5))
        self.assertEqual(r["group_size"], 5)
        self.assertEqual(len(r["orbits"]), 1)

    def test_data_parallel_full_symmetric(self):
        r = self.assert_exact(data_parallel(5), uniform_delays(5))
        self.assertEqual(r["group_size"], 120)
        self.assertEqual(r["finish_full"], [F(15)] * 5)
        self.assertEqual(r["events_reduced"], 6)

    def test_dp_tp_grid_one_orbit(self):
        r = self.assert_exact(dp_tp_grid(2, 3), uniform_delays(6))
        self.assertEqual(r["group_size"], 6)
        self.assertEqual(len(r["orbits"]), 1)

    def test_dp_tp_node_placement_keeps_symmetry(self):
        r = self.assert_exact(dp_tp_grid(2, 3), node_delays(6, 3))
        self.assertEqual(r["group_size"], 6)
        self.assertEqual(r["finish_full"], [F(18)] * 6)

    def test_barriers(self):
        progs = with_barriers(ring(5, rounds=2), every=3)
        r = self.assert_exact(progs, uniform_delays(5))
        self.assertEqual(r["group_size"], 5)
        self.assertEqual(r["finish_full"], [F(13, 2)] * 5)

    def test_ring_node_placement_splits_orbits(self):
        r = self.assert_exact(ring(8), node_delays(8, 4))
        self.assertEqual(r["group_size"], 2)
        self.assertEqual(r["orbits"], [[0, 4], [1, 5], [2, 6], [3, 7]])
        self.assertEqual(r["finish_full"],
                         [F(13), F(13), F(13), F(9)] * 2)

    def test_choice_of_pi_does_not_matter(self):
        for progs in (data_parallel(5), dp_tp_grid(2, 3)):
            n = len(progs)
            d = uniform_delays(n)
            g = symmetry_group(progs, d)
            f1, t1, _ = simulate_reduced(progs, d, g)
            f2, t2, _ = simulate_reduced(
                progs, d, g, choose=lambda r, j, c: c[-1])
            self.assertEqual((f1, t1), (f2, t2))

    def test_random_programs_exact_but_trivial_group(self):
        for seed in range(30):
            progs = random_programs(5, 8, seed=seed)
            r = self.assert_exact(progs, uniform_delays(5))
            self.assertEqual(r["group_size"], 1)
            self.assertEqual(len(r["orbits"]), 5)

    def test_structured_census_exact(self):
        for n, per in ((4, 2), (6, 2), (8, 4)):
            self.assert_exact(ring(n), node_delays(n, per))


class TestOrderBreaksSymmetry(unittest.TestCase):
    def test_rank_id_order_kills_alltoall_symmetry(self):
        progs, d = alltoall(5), uniform_delays(5)
        self.assertEqual(len(symmetry_group(progs, d)), 1)
        self.assertEqual(len(symmetry_group_reorder(progs, d)), 120)

    def test_rank_id_order_kills_master_worker_symmetry(self):
        progs, d = master_worker(6), uniform_delays(6)
        self.assertEqual(len(symmetry_group(progs, d)), 1)
        gr = symmetry_group_reorder(progs, d)
        self.assertEqual(len(gr), 120)
        self.assertEqual(orbits_of(gr, 6), [[0], [1, 2, 3, 4, 5]])

    def test_reorder_symmetry_exact_only_without_injection(self):
        progs, d = master_worker(6), uniform_delays(6)
        gr = symmetry_group_reorder(progs, d)
        f, _, _ = simulate_full(progs, d, inject=F(0))
        fr, _, _ = simulate_reduced(progs, d, gr, inject=F(0))
        self.assertEqual(f, fr)
        f, _, _ = simulate_full(progs, d, inject=F(1, 2))
        fr, _, _ = simulate_reduced(progs, d, gr, inject=F(1, 2))
        self.assertNotEqual(f, fr)
        self.assertEqual(f, [F(8), F(9, 2), F(5), F(11, 2), F(6), F(13, 2)])

    def test_tree_reorder_orbits_are_depths(self):
        progs, d = tree_broadcast(7), uniform_delays(7)
        self.assertEqual(len(symmetry_group(progs, d)), 1)
        self.assertEqual(orbits_of(symmetry_group_reorder(progs, d), 7),
                         [[0], [1, 2], [3, 4, 5, 6]])


class TestBreakingConditions(unittest.TestCase):
    def test_shared_channel_minimal_counterexample(self):
        # Perfect program + delay symmetry, traffic-dependent delay with
        # rank-id tie-breaking: orbit inference is simply wrong.
        progs = ((send(1, 0, 4), recv(1, 0)), (send(0, 0, 4), recv(0, 0)))
        d = uniform_delays(2)
        self.assertEqual(len(symmetry_group(progs, d)), 2)
        self.assertEqual(simulate_full(progs, d)[0], [F(5), F(5)])
        self.assertEqual(simulate_shared_channel(progs, d)[0],
                         [F(9), F(5)])

    def test_shared_channel_alltoall_spread(self):
        progs, d = alltoall(6), uniform_delays(6)
        self.assertEqual(simulate_full(progs, d)[0], [F(3)] * 6)
        self.assertEqual(simulate_shared_channel(progs, d)[0],
                         [F(28), F(29), F(30), F(31), F(32), F(27)])

    def test_placement_blind_orbits_wrong(self):
        progs = ring(6)
        d = placement_delays([0, 1, 2, 3, 4, 5])
        self.assertEqual(len(symmetry_group(progs, d)), 1)
        self.assertEqual(
            len(symmetry_group(progs, d, check_delays=False)), 6)
        self.assertEqual(simulate_full(progs, d)[0],
                         [F(13)] * 3 + [F(9)] * 3)
        self.assertEqual(
            naive_finish_estimate(progs, d, "program_only"), [F(9)] * 6)
        self.assertEqual(orbit_finish_spread(progs, d,
                                             simulate_full(progs, d)[0]),
                         [F(4)])

    def test_one_slow_link(self):
        progs = ring(6)
        d = [list(row) for row in uniform_delays(6)]
        d[0][1] = F(10)
        d = tuple(tuple(row) for row in d)
        self.assertEqual(len(symmetry_group(progs, d)), 1)
        self.assertEqual(simulate_full(progs, d)[0],
                         [F(9), F(18), F(18), F(18), F(9), F(9)])

    def test_pipeline_one_per_shape_wrong_even_uniform(self):
        progs, d = pipeline(5), uniform_delays(5)
        self.assertEqual(simulate_full(progs, d)[0],
                         [F(3), F(6), F(9), F(12), F(15)])
        self.assertEqual(
            naive_finish_estimate(progs, d, "one_per_shape"),
            [F(3), F(6), F(6), F(6), F(15)])

    def test_final_barrier_restores_finish_equality(self):
        progs = ring(6, rounds=3)
        d = [list(row) for row in uniform_delays(6)]
        d[0][1] = F(10)
        d = tuple(tuple(row) for row in d)
        pb = tuple(p + (barrier(F(1, 2)),)
                   for p in with_barriers(progs, every=3))
        self.assertEqual(simulate_full(pb, d)[0], [F(75, 2)] * 6)

    def test_slow_rank_data_parallel_finish_still_equal(self):
        progs = heterogeneous_compute(data_parallel(5), 0, 3)
        d = uniform_delays(5)
        self.assertEqual(len(symmetry_group(progs, d)), 24)
        self.assertEqual(simulate_full(progs, d)[0], [F(27)] * 5)


class TestGeneratorsScaling(unittest.TestCase):
    def test_ring_rotation_generator(self):
        progs, d = ring(8), uniform_delays(8)
        self.assertTrue(is_symmetry(progs, d, rotation_gen(8)))
        self.assertEqual(orbits_from_generators([rotation_gen(4096)], 4096),
                         [list(range(4096))])

    def test_torus_translation_generators(self):
        progs, d = torus2d(3, 4), uniform_delays(12)
        gens = [tuple(((x + 1) % 3) * 4 + y for x in range(3)
                      for y in range(4)),
                tuple(x * 4 + (y + 1) % 4 for x in range(3)
                      for y in range(4))]
        for g in gens:
            self.assertTrue(is_symmetry(progs, d, g))
        self.assertEqual(orbits_from_generators(gens, 12),
                         [list(range(12))])


if __name__ == "__main__":
    unittest.main()
