"""Exact symmetry reduction for message-level distributed simulation.

Lab model (defined here, inspired by the abstract of arXiv:2612.36121):

* ``n`` ranks, each with a fixed program: a tuple of ops
  ``("compute", dur)``, ``("send", dst, tag, size)``,
  ``("recv", src, tag)`` and ``("barrier", dur)``.
* A send is non-blocking: it occupies the sender for ``inject`` time and
  the message arrives at ``start + delay(src, dst, size)`` where
  ``delay = base[src][dst] + size / bw`` (all ``Fraction``).
* A recv blocks until the matching send (same src/dst/tag, same
  occurrence index) has arrived.  A barrier releases every rank at
  ``max(arrival times) + dur``.
* A *symmetry* is a permutation pi of ranks preserving every program
  (program of pi(i) is program of i with peers mapped by pi) and every
  delay (``base[pi a][pi b] == base[a][b]``).  Ranks in one orbit of the
  symmetry group act at identical times, so the reduced simulator runs
  one representative per orbit and infers the rest -- the ORBIT idea.
* Two conditions from the abstract are load-bearing and are broken on
  purpose in dedicated variants: delays must not depend on traffic, and
  the simulator must treat all ranks alike (no rank-id tie-breaking).
"""
from fractions import Fraction as F
from itertools import permutations
import random

# ---------------------------------------------------------------- programs

def compute(dur):
    return ("compute", F(dur))


def send(dst, tag=0, size=1):
    return ("send", dst, tag, F(size))


def recv(src, tag=0):
    return ("recv", src, tag)


def barrier(dur=0):
    return ("barrier", F(dur))


def map_program(prog, pi):
    """Program with every peer rank mapped through permutation pi."""
    out = []
    for op in prog:
        if op[0] == "send":
            out.append(("send", pi[op[1]], op[2], op[3]))
        elif op[0] == "recv":
            out.append(("recv", pi[op[1]], op[2]))
        else:
            out.append(op)
    return tuple(out)


def uniform_delays(n, base=F(1)):
    return tuple(tuple(F(0) if i == j else F(base) for j in range(n))
                 for i in range(n))


def placement_delays(positions, per_unit=F(1), base=F(0)):
    """Delay proportional to distance between placed ranks (1-D)."""
    n = len(positions)
    return tuple(tuple(F(base) + F(per_unit) * abs(positions[i] - positions[j])
                       for j in range(n)) for i in range(n))


# ---------------------------------------------------------------- families

def ring(n, rounds=3, comp=F(1), size=1):
    """Each rank: compute, send right, recv left, per round."""
    progs = []
    for i in range(n):
        ops = []
        for r in range(rounds):
            ops += [compute(comp), send((i + 1) % n, r, size),
                    recv((i - 1) % n, r)]
        progs.append(tuple(ops))
    return tuple(progs)


def ring_bidir(n, rounds=2, comp=F(1), size=1):
    progs = []
    for i in range(n):
        ops = []
        for r in range(rounds):
            ops += [compute(comp), send((i + 1) % n, r, size),
                    send((i - 1) % n, n + r, size),
                    recv((i - 1) % n, r), recv((i + 1) % n, n + r)]
        progs.append(tuple(ops))
    return tuple(progs)


def alltoall(n, comp=F(1), size=1):
    progs = []
    for i in range(n):
        ops = [compute(comp)]
        ops += [send(j, 0, size) for j in range(n) if j != i]
        ops += [recv(j, 0) for j in range(n) if j != i]
        progs.append(tuple(ops))
    return tuple(progs)


def master_worker(n, comp=F(2), size=1):
    """Rank 0 scatters then gathers; workers recv, compute, send."""
    progs = []
    master = [send(w, 0, size) for w in range(1, n)]
    master += [recv(w, 1) for w in range(1, n)]
    progs.append(tuple(master))
    for w in range(1, n):
        progs.append((recv(0, 0), compute(comp), send(0, 1, size)))
    return tuple(progs)


def pipeline(n, micro=3, comp=F(1), size=1):
    """Chain of stages; micro-batches flow 0 -> 1 -> ... -> n-1."""
    progs = []
    for i in range(n):
        ops = []
        for m in range(micro):
            if i > 0:
                ops.append(recv(i - 1, m))
            ops.append(compute(comp))
            if i < n - 1:
                ops.append(send(i + 1, m, size))
        progs.append(tuple(ops))
    return tuple(progs)


def torus2d(a, b, rounds=2, comp=F(1), size=1):
    """a x b torus stencil: send to 4 neighbours, recv from 4."""
    def idx(x, y):
        return (x % a) * b + (y % b)
    progs = []
    for x in range(a):
        for y in range(b):
            ops = []
            for r in range(rounds):
                ops.append(compute(comp))
                for d, (dx, dy) in enumerate(((1, 0), (-1, 0), (0, 1), (0, -1))):
                    ops.append(send(idx(x + dx, y + dy), 10 * r + d, size))
                for d, (dx, dy) in enumerate(((-1, 0), (1, 0), (0, -1), (0, 1))):
                    ops.append(recv(idx(x + dx, y + dy), 10 * r + d))
            progs.append(tuple(ops))
    return tuple(progs)


def tree_broadcast(n, comp=F(1), size=1):
    """Binary-tree broadcast from rank 0."""
    progs = []
    for i in range(n):
        ops = []
        if i > 0:
            ops.append(recv((i - 1) // 2, 0))
        ops.append(compute(comp))
        for c in (2 * i + 1, 2 * i + 2):
            if c < n:
                ops.append(send(c, 0, size))
        progs.append(tuple(ops))
    return tuple(progs)


def dp_tp_grid(dp, tp, rounds=2, comp=F(1), size=1):
    """Data-parallel x tensor-parallel grid: ring inside each TP row,
    point exchange inside each DP column (training-like placement)."""
    def idx(d, t):
        return d * tp + t
    progs = []
    for d in range(dp):
        for t in range(tp):
            ops = []
            for r in range(rounds):
                ops += [compute(comp),
                        send(idx(d, (t + 1) % tp), 10 * r, size),
                        recv(idx(d, (t - 1) % tp), 10 * r),
                        send(idx((d + 1) % dp, t), 10 * r + 1, size),
                        recv(idx((d - 1) % dp, t), 10 * r + 1)]
            progs.append(tuple(ops))
    return tuple(progs)


def with_barriers(progs, every=1, dur=F(1, 2)):
    """Insert a barrier after each block of ops (same for all ranks)."""
    out = []
    for prog in progs:
        ops = []
        for k, op in enumerate(prog):
            ops.append(op)
            if (k + 1) % every == 0 and k + 1 < len(prog):
                ops.append(barrier(dur))
        out.append(tuple(ops))
    return tuple(out)


def random_programs(n, pairs, seed=0, comp_choices=(F(0), F(1), F(2))):
    """Random matched send/recv pairs; recv order shuffled per rank but
    every send has exactly one matching recv (deadlock-free by making
    all sends precede all recvs on every rank)."""
    rng = random.Random(seed)
    sends = [[] for _ in range(n)]
    recvs = [[] for _ in range(n)]
    for tag in range(pairs):
        a, b = rng.sample(range(n), 2)
        sends[a].append(send(b, tag, rng.choice((1, 2, 4))))
        recvs[b].append(recv(a, tag))
    progs = []
    for i in range(n):
        rng.shuffle(sends[i])
        rng.shuffle(recvs[i])
        ops = [compute(rng.choice(comp_choices))]
        ops += sends[i] + recvs[i] + [compute(rng.choice(comp_choices))]
        progs.append(tuple(ops))
    return tuple(progs)


# ---------------------------------------------------------------- symmetry

def is_symmetry(progs, delays, pi, check_delays=True):
    n = len(progs)
    for i in range(n):
        if map_program(progs[i], pi) != progs[pi[i]]:
            return False
    if check_delays:
        for a in range(n):
            for b in range(n):
                if delays[pi[a]][pi[b]] != delays[a][b]:
                    return False
    return True


def symmetry_group(progs, delays, check_delays=True):
    """Brute-force automorphism group (n <= 8 is comfortable)."""
    n = len(progs)
    return [pi for pi in permutations(range(n))
            if is_symmetry(progs, delays, pi, check_delays)]


def orbits_of(group, n):
    seen = [False] * n
    orbits = []
    for i in range(n):
        if seen[i]:
            continue
        orb = sorted({pi[i] for pi in group})
        for j in orb:
            seen[j] = True
        orbits.append(orb)
    return orbits


def orbits_from_generators(gens, n):
    """Orbits under the group generated by gens (for large structured
    families where brute force over S_n is impossible)."""
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for g in gens:
        for i in range(n):
            ra, rb = find(i), find(g[i])
            if ra != rb:
                parent[ra] = rb
    groups = {}
    for i in range(n):
        groups.setdefault(find(i), []).append(i)
    return sorted(groups.values(), key=lambda o: o[0])


def rotation_gen(n, step=1):
    return tuple((i + step) % n for i in range(n))


# ---------------------------------------------------------------- full sim

class Deadlock(Exception):
    pass


def simulate_full(progs, delays, bw=F(1), inject=F(0)):
    """Deterministic exact simulator over all ranks (the oracle).

    Returns (finish, timeline, events): finish[i] Fraction,
    timeline[i] list of (start, end, op), events = total ops executed.
    """
    n = len(progs)
    pc = [0] * n
    now = [F(0)] * n
    timeline = [[] for _ in range(n)]
    arrivals = {}          # (src, dst, tag) -> list of arrival times
    recv_seen = {}
    barrier_arrival = {}   # barrier index -> {rank: time}
    barrier_count = [0] * n
    events = 0
    remaining = sum(len(p) for p in progs)
    while remaining:
        progressed = False
        for i in range(n):
            while pc[i] < len(progs[i]):
                op = progs[i][pc[i]]
                kind = op[0]
                if kind == "compute":
                    timeline[i].append((now[i], now[i] + op[1], op))
                    now[i] += op[1]
                elif kind == "send":
                    dst, tag, size = op[1], op[2], op[3]
                    arr = now[i] + delays[i][dst] + size / bw
                    arrivals.setdefault((i, dst, tag), []).append(arr)
                    timeline[i].append((now[i], now[i] + inject, op))
                    now[i] += inject
                elif kind == "recv":
                    src, tag = op[1], op[2]
                    k = recv_seen.get((i, src, tag), 0)
                    lst = arrivals.get((src, i, tag), [])
                    if k >= len(lst):
                        break
                    recv_seen[(i, src, tag)] = k + 1
                    end = max(now[i], lst[k])
                    timeline[i].append((now[i], end, op))
                    now[i] = end
                elif kind == "barrier":
                    b = barrier_count[i]
                    barrier_arrival.setdefault(b, {})[i] = now[i]
                    if len(barrier_arrival[b]) < n:
                        break
                    release = max(barrier_arrival[b].values()) + op[1]
                    timeline[i].append((now[i], release, op))
                    now[i] = release
                    barrier_count[i] += 1
                else:
                    raise ValueError(op)
                pc[i] += 1
                events += 1
                remaining -= 1
                progressed = True
        if not progressed:
            raise Deadlock(f"stuck pcs={pc}")
    return now, timeline, events


# ---------------------------------------------------------------- reduced

def simulate_reduced(progs, delays, group, bw=F(1), inject=F(0),
                     choose=None):
    """Simulate one representative per orbit; infer the other timelines.

    ``choose(rep, target)`` may pick which group element maps rep ->
    target (default: first found); the result must not depend on it.
    Returns (finish, timeline, events) with timeline inferred for all.
    """
    n = len(progs)
    orbits = orbits_of(group, n)
    reps = [orb[0] for orb in orbits]
    rep_of = {}
    for orb in orbits:
        for j in orb:
            rep_of[j] = orb[0]
    # pi_j : rep_of[j] -> j, and its inverse
    pi_of = {}
    for j in range(n):
        cands = [pi for pi in group if pi[rep_of[j]] == j]
        pi = choose(rep_of[j], j, cands) if choose else cands[0]
        inv = [0] * n
        for a in range(n):
            inv[pi[a]] = a
        pi_of[j] = (pi, tuple(inv))

    pc = {r: 0 for r in reps}
    now = {r: F(0) for r in reps}
    timeline = {r: [] for r in reps}
    arrivals = {}   # (rep_src, dst_rank, tag) -> [arrival times]
    recv_seen = {}
    barrier_arrival = {}
    barrier_count = {r: 0 for r in reps}
    events = 0
    remaining = sum(len(progs[r]) for r in reps)
    while remaining:
        progressed = False
        for i in reps:
            while pc[i] < len(progs[i]):
                op = progs[i][pc[i]]
                kind = op[0]
                if kind == "compute":
                    timeline[i].append((now[i], now[i] + op[1], op))
                    now[i] += op[1]
                elif kind == "send":
                    dst, tag, size = op[1], op[2], op[3]
                    arr = now[i] + delays[i][dst] + size / bw
                    arrivals.setdefault((i, dst, tag), []).append(arr)
                    timeline[i].append((now[i], now[i] + inject, op))
                    now[i] += inject
                elif kind == "recv":
                    src, tag = op[1], op[2]
                    rep_src = rep_of[src]
                    _, inv = pi_of[src]
                    # arrival of src->i equals arrival of rep_src->inv[i]
                    key = (rep_src, inv[i], tag)
                    k = recv_seen.get((i, src, tag), 0)
                    lst = arrivals.get(key, [])
                    if k >= len(lst):
                        break
                    recv_seen[(i, src, tag)] = k + 1
                    end = max(now[i], lst[k])
                    timeline[i].append((now[i], end, op))
                    now[i] = end
                elif kind == "barrier":
                    b = barrier_count[i]
                    barrier_arrival.setdefault(b, {})[i] = now[i]
                    if len(barrier_arrival[b]) < len(reps):
                        break
                    release = max(barrier_arrival[b].values()) + op[1]
                    timeline[i].append((now[i], release, op))
                    now[i] = release
                    barrier_count[i] += 1
                else:
                    raise ValueError(op)
                pc[i] += 1
                events += 1
                remaining -= 1
                progressed = True
        if not progressed:
            raise Deadlock(f"reduced stuck pcs={pc}")
    # infer every rank's timeline from its representative
    full_timeline = [None] * n
    finish = [None] * n
    for j in range(n):
        pi, _ = pi_of[j]
        rep = rep_of[j]
        full_timeline[j] = [(s, e, map_program((op,), pi)[0])
                            for (s, e, op) in timeline[rep]]
        finish[j] = now[rep]
    return finish, full_timeline, events


def check_reduction(progs, delays, bw=F(1), inject=F(0)):
    """Full vs reduced: exact equality of finish times and timelines."""
    group = symmetry_group(progs, delays)
    f_full, t_full, e_full = simulate_full(progs, delays, bw, inject)
    f_red, t_red, e_red = simulate_reduced(progs, delays, group, bw, inject)
    return {
        "group_size": len(group),
        "orbits": orbits_of(group, len(progs)),
        "finish_full": f_full,
        "finish_reduced": f_red,
        "timelines_equal": t_full == t_red,
        "events_full": e_full,
        "events_reduced": e_red,
    }


# ------------------------------------------------------- naive reductions

def program_shape(prog):
    """Program text with peer identities erased (stage-like signature)."""
    out = []
    for op in prog:
        if op[0] in ("send", "recv"):
            out.append((op[0], op[2]))
        else:
            out.append(op)
    return tuple(out)


def naive_finish_estimate(progs, delays, mode, bw=F(1), inject=F(0)):
    """Wrong-on-purpose reductions, to measure how wrong they are.

    mode="program_only": orbits from program symmetry only,
        delays ignored when finding orbits (placement-blind).
    mode="one_per_shape": one representative per program shape, orbits
        from shape equality; inference as in simulate_reduced but with
        the (possibly non-symmetry) mapping built from shape classes --
        here simply: every rank inherits its shape representative's
        finish time from a reduced run on program-only orbits.
    Returns estimated finish list.
    """
    n = len(progs)
    if mode == "program_only":
        group = symmetry_group(progs, delays, check_delays=False)
        finish, _, _ = simulate_reduced(progs, delays, group, bw, inject)
        return finish
    if mode == "one_per_shape":
        shapes = {}
        for i, p in enumerate(progs):
            shapes.setdefault(program_shape(p), []).append(i)
        # reduced run with program-only symmetry gives rep finishes;
        # shape classes then copy the first member's finish
        group = symmetry_group(progs, delays, check_delays=False)
        finish, _, _ = simulate_reduced(progs, delays, group, bw, inject)
        est = [None] * n
        for members in shapes.values():
            for j in members:
                est[j] = finish[members[0]]
        return est
    raise ValueError(mode)


# ------------------------------------------- breaking the two conditions

def simulate_shared_channel(progs, delays, bw=F(1), inject=F(0),
                            tie_break="rank_id"):
    """Traffic-dependent delay: one shared channel serialises all sends.

    A send occupies the channel for size/bw; concurrent sends queue.
    Queue order at equal ready times is by sender rank id (the
    simulator does NOT treat ranks alike) or, with tie_break="arrival",
    by ready time then rank id -- still id-dependent.  Arrival =
    channel_release + base delay.  This breaks both abstract
    conditions at once; orbit inference is then simply wrong.
    """
    n = len(progs)
    pc = [0] * n
    now = [F(0)] * n
    timeline = [[] for _ in range(n)]
    arrivals = {}
    recv_seen = {}
    pending = []  # (ready_time, src, dst, tag, size)
    channel_free = F(0)
    remaining = sum(len(p) for p in progs)
    while remaining:
        progressed = False
        for i in range(n):
            while pc[i] < len(progs[i]):
                op = progs[i][pc[i]]
                if op[0] == "compute":
                    timeline[i].append((now[i], now[i] + op[1], op))
                    now[i] += op[1]
                elif op[0] == "send":
                    pending.append((now[i], i, op[1], op[2], op[3]))
                    timeline[i].append((now[i], now[i] + inject, op))
                    now[i] += inject
                elif op[0] == "recv":
                    src, tag = op[1], op[2]
                    # flush channel queue up to what could arrive
                    pending.sort(key=lambda x: (x[0], x[1]))
                    while pending:
                        ready, s, d, t, size = pending.pop(0)
                        start = max(ready, channel_free)
                        channel_free = start + size / bw
                        arrivals.setdefault((s, d, t), []).append(
                            channel_free + delays[s][d])
                    k = recv_seen.get((i, src, tag), 0)
                    lst = arrivals.get((src, i, tag), [])
                    if k >= len(lst):
                        break
                    recv_seen[(i, src, tag)] = k + 1
                    end = max(now[i], lst[k])
                    timeline[i].append((now[i], end, op))
                    now[i] = end
                else:
                    raise ValueError(op)
                pc[i] += 1
                remaining -= 1
                progressed = True
        if not progressed:
            raise Deadlock(f"shared-channel stuck pcs={pc}")
    return now, timeline


def orbit_finish_spread(progs, delays, finish):
    """Within-orbit finish-time spread under program-only symmetry:
    zero iff orbit inference would have been exact."""
    group = symmetry_group(progs, delays, check_delays=False)
    spreads = []
    for orb in orbits_of(group, len(progs)):
        vals = [finish[j] for j in orb]
        spreads.append(max(vals) - min(vals))
    return spreads


# ------------------------------------------- order, collectives, placement

def alltoall_offset(n, comp=F(1), size=1):
    """All-to-all with peers ordered by relative offset (i+1, i+2, ...):
    rotations preserve the program, unlike rank-id order."""
    progs = []
    for i in range(n):
        ops = [compute(comp)]
        ops += [send((i + k) % n, 0, size) for k in range(1, n)]
        ops += [recv((i - k) % n, 0) for k in range(1, n)]
        progs.append(tuple(ops))
    return tuple(progs)


def data_parallel(n, rounds=3, comp=F(2), coll=F(3)):
    """Identical program on every rank: compute + allreduce (barrier)."""
    prog = tuple(op for _ in range(rounds)
                 for op in (compute(comp), barrier(coll)))
    return tuple(prog for _ in range(n))


def canonical_program(prog):
    """Sort consecutive send blocks by (tag, size) and recv blocks by
    tag, erasing peer identity inside a block: symmetry up to
    reordering of independent sends/recvs."""
    out = []
    i = 0
    while i < len(prog):
        op = prog[i]
        if op[0] in ("send", "recv"):
            j = i
            block = []
            while j < len(prog) and prog[j][0] == op[0]:
                block.append(prog[j])
                j += 1
            if op[0] == "send":
                out += sorted(block, key=lambda o: (o[2], o[3], o[1]))
            else:
                out += sorted(block, key=lambda o: (o[2], o[1]))
            i = j
        else:
            out.append(op)
            i += 1
    return tuple(out)


def symmetry_group_reorder(progs, delays, check_delays=True):
    """Symmetries of the canonical (reorder-insensitive) programs."""
    n = len(progs)
    canon = [canonical_program(p) for p in progs]
    group = []
    for pi in permutations(range(n)):
        if all(canonical_program(map_program(progs[i], pi)) == canon[pi[i]]
               for i in range(n)):
            if check_delays and any(
                    delays[pi[a]][pi[b]] != delays[a][b]
                    for a in range(n) for b in range(n)):
                continue
            group.append(pi)
    return group


def node_delays(n, per_node, intra=F(1), inter=F(5)):
    """Placement: consecutive ranks share a node; intra-node delay
    differs from inter-node delay."""
    return tuple(tuple(F(0) if i == j else
                       (F(intra) if i // per_node == j // per_node
                        else F(inter))
                       for j in range(n)) for i in range(n))


def heterogeneous_compute(progs, slow_rank, factor=2):
    """Multiply every compute duration on one rank."""
    out = []
    for i, prog in enumerate(progs):
        if i == slow_rank:
            prog = tuple(("compute", op[1] * factor) if op[0] == "compute"
                         else op for op in prog)
        out.append(prog)
    return tuple(out)
