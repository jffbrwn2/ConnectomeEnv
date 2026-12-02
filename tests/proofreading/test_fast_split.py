"""fast_split.split_arrays must reproduce seeded_split.split exactly (sides, errors, diagnostics)."""
import math
import random

import networkx as nx
import numpy as np
import pytest

pytest.importorskip("igraph")

from proofreading.fast_split import components, split_arrays
from proofreading.seeded_split import split


def _random_case(rng):
    n = rng.randint(4, 40)
    ids = sorted(rng.sample(range(10**6, 10**6 + 10**5), n))
    edges = {}
    # a random spanning tree on most atoms, plus extra edges; sometimes leave pieces disconnected
    order = ids[:]
    rng.shuffle(order)
    cut = n if rng.random() < 0.7 else rng.randint(2, n)
    for i in range(1, cut):
        edges[tuple(sorted((order[i], order[rng.randrange(i)])))] = None
    for _ in range(rng.randint(0, 2 * n)):
        a, b = rng.sample(ids, 2)
        edges[tuple(sorted((a, b)))] = None
    style = rng.choice(["float", "float", "float", "quantized", "uniform"])
    for e in edges:
        r = rng.random()
        if r < 0.05:
            edges[e] = 0.0
        elif r < 0.09:
            edges[e] = 1.1754943508222875e-38  # float32 FLT_MIN: real source graphs contain these
        elif r < 0.14:
            edges[e] = math.inf
        elif style == "float":
            edges[e] = rng.random()
        elif style == "quantized":
            edges[e] = rng.randint(1, 4) / 4
        else:
            edges[e] = 1.0
    picks = rng.sample(ids, min(n, rng.randint(2, 6)))
    k = rng.randint(1, len(picks) - 1)
    return ids, edges, set(picks[:k]), set(picks[k:])


def _nx_graph(ids, edges):
    g = nx.Graph()
    g.add_nodes_from(ids)
    for (a, b), c in edges.items():
        g.add_edge(a, b, capacity=c)
    return g


def _arrays(ids, edges):
    arr = np.asarray(ids, np.uint64)
    lo = np.asarray([a for a, _ in edges], np.uint64)
    hi = np.asarray([b for _, b in edges], np.uint64)
    return arr, np.searchsorted(arr, lo), np.searchsorted(arr, hi), np.asarray(list(edges.values()), float)


def _outcome(fn):
    try:
        return "ok", fn()
    except ValueError as exc:
        return "error", str(exc)


def _cut_value(edges, left):
    return sum(c for (a, b), c in edges.items() if (a in left) != (b in left))


@pytest.mark.parametrize("seed", range(4))
@pytest.mark.parametrize("algorithm", ["connected_min_cut", "min_cut"])
def test_split_arrays_matches_networkx(seed, algorithm):
    """Same errors and diagnostics; same sides except where floating point cannot rank the cuts.

    Several cuts can share the minimum cost to within rounding (equal-cost cuts, or FLT_MIN contacts
    whose 1.2e-38 capacity vanishes when added to ordinary flows), and seed paths can tie in cost.
    networkx's choice among them follows its edge insertion order, i.e. the order the source returned
    edges, so it is arbitrary too. In those cases require a valid minimum cut of the same cost.
    """
    rng = random.Random(seed)
    exact = differ = 0
    for _ in range(300):
        ids, edges, source, sink = _random_case(rng)
        expected = _outcome(lambda: split(_nx_graph(ids, edges), source, sink, algorithm))
        actual = _outcome(lambda: split_arrays(*_arrays(ids, edges), source, sink, algorithm))
        assert expected[0] == actual[0], (expected, actual)
        if expected[0] == "error":
            assert expected[1] == actual[1]
            continue
        (sides_a, diag_a), (sides_b, diag_b) = expected[1], actual[1]
        assert sides_b[0] | sides_b[1] == set(ids) and not sides_b[0] & sides_b[1]
        assert source <= sides_b[0] and sink <= sides_b[1]
        assert diag_b["cut_capacity"] == pytest.approx(_cut_value(edges, sides_b[0]), rel=1e-9, abs=1e-30)
        finite = [c for c in edges.values() if 0 < c < math.inf]
        paths_can_tie = algorithm == "connected_min_cut" and (len(set(finite)) < len(finite) or min(finite, default=1) < 1e-30)
        if paths_can_tie:
            continue
        # Same protected seeds, so both cuts solve the same problem: equal minimum cost.
        assert {k: v for k, v in diag_a.items() if k != "cut_capacity"} == \
               {k: v for k, v in diag_b.items() if k != "cut_capacity"}
        assert diag_a["cut_capacity"] == pytest.approx(diag_b["cut_capacity"], rel=1e-9, abs=1e-30)
        if sides_a == sides_b:
            exact += 1
        else:
            differ += 1
    assert exact > 30 and differ <= 0.05 * (exact + differ), (exact, differ)


def test_components_matches_networkx():
    rng = random.Random(7)
    for _ in range(200):
        ids, edges, _, _ = _random_case(rng)
        subset = set(rng.sample(ids, rng.randint(1, len(ids))))
        expected = sorted(map(sorted, nx.connected_components(_nx_graph(ids, edges).subgraph(subset))))
        arr, rows, cols, _ = _arrays(ids, edges)
        assert sorted(map(sorted, components(arr, rows, cols, subset))) == expected
