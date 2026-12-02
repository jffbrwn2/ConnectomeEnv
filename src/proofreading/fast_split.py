"""Seeded split on edge arrays: the same results as seeded_split.split, without networkx.

seeded_split.split runs pure-Python networkx over the whole segment. On a neuron with ~700k atoms
and ~5M edges that takes minutes and several GB, even when the cut separates a few atoms. This
module computes the same partition from edge arrays:

- protected-edge contraction, connected components and seed paths with scipy.sparse.csgraph;
- the maximum flow with igraph (compiled push-relabel).

The sides are chosen as networkx's minimum_cut chooses them: the sink side is every atom that can
reach the sink in the residual graph of a maximum flow. That set is the same for every maximum
flow, so it does not depend on which max-flow algorithm found the flow.

Graphs are given as sorted atom ids plus one entry per undirected edge (row index, column index,
capacity). igraph is a hard dependency of this path; there is no fallback.
"""
import math

import numpy as np
from scipy.sparse import coo_matrix, csr_matrix
from scipy.sparse.csgraph import breadth_first_order, connected_components, dijkstra

_CONTINUITY_NOTE = {
    'connected_min_cut': ('Same-side marks are joined by affinity paths that the cut must preserve. '
                          'These paths are inferred, not anatomical proof; inspect both preview pieces.'),
    'min_cut': 'Only the marked atoms are constrained; unmarked paths between them may be cut.',
}
_UNBOUNDED = 'Split seeds are connected by protected infinite-capacity source edges'
_NO_PATH = ('Cannot connect the marks on each side without crossing the other side. '
            'Inspect the junction from another angle and revise the seed groups, '
            'or use algorithm="min_cut" if disconnected same-side pieces are intended.')


def components(ids, rows, cols, subset):
    """Connected components of the subgraph induced by `subset` (atom ids), as sets of atom ids."""
    subset = np.asarray(sorted(subset), dtype=np.uint64)
    where = np.searchsorted(ids, subset)
    inside = np.zeros(len(ids), bool)
    inside[where] = True
    keep = inside[rows] & inside[cols]
    local = np.full(len(ids), -1, np.int64)
    local[where] = np.arange(len(where))
    n = len(where)
    graph = coo_matrix((np.ones(int(keep.sum()), np.int8), (local[rows[keep]], local[cols[keep]])), shape=(n, n))
    count, labels = connected_components(graph, directed=False)
    order = np.argsort(labels, kind='stable')
    bounds = np.searchsorted(labels[order], np.arange(count + 1))
    values = subset.tolist()
    return [{values[i] for i in order[bounds[k]:bounds[k + 1]]} for k in range(count)]


def _contract(n, rows, cols, cap):
    """Merge atoms joined by infinite-capacity (protected) edges; owner = smallest atom index."""
    if np.any(np.isnan(cap)) or np.any(cap < 0):
        raise ValueError('Split graph has invalid capacities')
    inf = np.isinf(cap)
    count, labels = connected_components(
        coo_matrix((np.ones(int(inf.sum()), np.int8), (rows[inf], cols[inf])), shape=(n, n)), directed=False)
    first = np.full(count, n, np.int64)
    np.minimum.at(first, labels, np.arange(n))
    owner = first[labels]
    a, b = owner[rows], owner[cols]
    keep = a != b
    lo, hi, c = np.minimum(a[keep], b[keep]), np.maximum(a[keep], b[keep]), cap[keep]
    pairs, inverse = np.unique(lo * n + hi, return_inverse=True)
    summed = np.zeros(len(pairs))
    np.add.at(summed, inverse, c)
    return owner, pairs // n, pairs % n, summed


def _paths(n, lo, hi, cap, component, seeds, forbidden):
    """Join marks along high-affinity paths (weight 1/capacity), never through `forbidden`."""
    allowed = np.zeros(n, bool)
    allowed[list(component)] = True
    allowed[list(forbidden)] = False
    keep = allowed[lo] & allowed[hi] & (cap > 0)  # zero-affinity contacts do not establish continuity
    weights = 1.0 / cap[keep]
    graph = csr_matrix((np.concatenate([weights, weights]),
                        (np.concatenate([lo[keep], hi[keep]]), np.concatenate([hi[keep], lo[keep]]))), shape=(n, n))
    tree = {min(seeds)}
    cost = 0.
    for target in sorted(seeds - tree):
        if target in tree:
            continue
        sources = sorted(tree)
        distance, predecessor, _ = dijkstra(graph, directed=False, indices=sources, min_only=True,
                                            return_predecessors=True)
        if not np.isfinite(distance[target]):
            raise LookupError(target)
        node = target
        while node >= 0 and node not in tree:
            tree.add(int(node))
            node = predecessor[node]
        cost += float(distance[target])
    return tree, cost


def continuity_seeds(n, rows, cols, cap, source, sink):
    """Same-side seed groups joined by affinity paths, as in seeded_split.continuity_seeds (indices)."""
    owner, lo, hi, reduced = _contract(n, rows, cols, cap)
    seeds = [{int(owner[a]) for a in side} for side in (source, sink)]
    if seeds[0] & seeds[1]:
        raise ValueError(_UNBOUNDED)
    count, labels = connected_components(
        coo_matrix((np.ones(len(lo), np.int8), (lo, hi)), shape=(n, n)), directed=False)
    protected = [set(), set()]
    for label in sorted({int(labels[a]) for side in seeds for a in side}):
        component = {a for a in np.flatnonzero(labels == label).tolist() if owner[a] == a}
        local = [side & component for side in seeds]
        candidates = []
        for order in ((0, 1), (1, 0)):
            groups = [set(side) for side in local]
            cost = 0.
            try:
                for side in order:
                    if groups[side]:
                        groups[side], distance = _paths(n, lo, hi, reduced, component, local[side], groups[1 - side])
                        cost += distance
            except LookupError:
                continue
            key = tuple(sorted(tuple(sorted(group)) for group in groups))
            candidates.append((cost, key, groups))
        if not candidates:
            raise ValueError(_NO_PATH)
        groups = min(candidates, key=lambda item: (item[0], item[1]))[2]
        for side in (0, 1):
            protected[side].update(groups[side])
    return [set(np.flatnonzero(np.isin(owner, sorted(side))).tolist()) for side in protected]


def _minimum_cut(n, rows, cols, cap, expanded):
    """Max flow with igraph; sides chosen as networkx.minimum_cut chooses them."""
    try:
        import igraph
    except ImportError as exc:
        raise ImportError('proofreading.fast_split needs python-igraph (pip install igraph)') from exc
    # networkx raises when an infinite-capacity path joins the terminals: some cluster of atoms joined
    # by infinite edges holds protected atoms of both sides. Check that structurally, not from the flow.
    inf = np.isinf(cap)
    _, cluster = connected_components(
        coo_matrix((np.ones(int(inf.sum()), np.int8), (rows[inf], cols[inf])), shape=(n, n)), directed=False)
    if {int(cluster[a]) for a in expanded[0]} & {int(cluster[a]) for a in expanded[1]}:
        raise ValueError(_UNBOUNDED)
    finite = cap[np.isfinite(cap)]
    big = 4.0 * float(finite.sum()) + 1.0  # stands in for infinity: any finite cut is below it
    s, t = n, n + 1
    terminal_rows = np.concatenate([np.full(len(expanded[0]), s), np.full(len(expanded[1]), t)]).astype(np.int64)
    terminal_cols = np.asarray(sorted(expanded[0]) + sorted(expanded[1]), np.int64)
    a = np.concatenate([rows, terminal_rows])
    b = np.concatenate([cols, terminal_cols])
    # igraph signs undirected flow by vertex id: positive runs from the smaller id to the larger.
    u, v = np.minimum(a, b), np.maximum(a, b)
    c = np.concatenate([np.where(np.isinf(cap), big, cap), np.full(len(terminal_rows), big)])
    graph = igraph.Graph(n=n + 2, edges=np.stack([u, v], axis=1), directed=False)
    flow = graph.maxflow(s, t, capacity=c.tolist())
    f = np.asarray(flow.flow)  # signed: positive means u -> v
    # networkx counts an edge as saturated only when flow == capacity. Floating-point flow is not
    # exact, so allow a tolerance relative to each edge's own capacity: real capacities include
    # float32 FLT_MIN (1.2e-38) contacts that carry no flow and must stay usable.
    tolerance = 1e-9 * c
    forward, backward = (c - f) > tolerance, (c + f) > tolerance
    # Residual edge x -> y usable; collect atoms that can reach t by searching the reversed edges.
    reverse = csr_matrix((np.ones(int(forward.sum() + backward.sum()), np.int8),
                          (np.concatenate([v[forward], u[backward]]), np.concatenate([u[forward], v[backward]]))),
                         shape=(n + 2, n + 2))
    sink_side = breadth_first_order(reverse, t, directed=True, return_predecessors=False)
    right = np.zeros(n + 2, bool)
    right[sink_side] = True
    return float(flow.value), np.flatnonzero(~right[:n]), np.flatnonzero(right[:n])


def split_arrays(ids, rows, cols, cap, source, sink, algorithm='connected_min_cut'):
    """seeded_split.split for a graph given as arrays; `source`/`sink` and the sides are atom ids."""
    if algorithm not in {'min_cut', 'connected_min_cut'}:
        raise ValueError('Unknown split algorithm')
    source, sink = set(source), set(sink)
    known = set(ids.tolist()) if len(ids) < 64 else None
    if not source or not sink or source & sink or not _all_in(ids, source | sink, known):
        raise ValueError('Seeds must lie in distinct atoms of this segment')
    n = len(ids)
    rows, cols, cap = np.asarray(rows, np.int64), np.asarray(cols, np.int64), np.asarray(cap, float)
    index = [set(np.searchsorted(ids, np.asarray(sorted(side), np.uint64)).tolist()) for side in (source, sink)]
    expanded = continuity_seeds(n, rows, cols, cap, *index) if algorithm == 'connected_min_cut' else index
    cost, left, right = _minimum_cut(n, rows, cols, cap, expanded)
    atoms = ids.tolist()
    sides = [{atoms[i] for i in left}, {atoms[i] for i in right}]
    return sides, {
        'split_algorithm': algorithm,
        'seed_atom_counts': [len(source), len(sink)],
        'protected_atom_counts': list(map(len, expanded)),
        'cut_capacity': cost,
        'continuity_note': _CONTINUITY_NOTE[algorithm],
    }


def _all_in(ids, atoms, known=None):
    if known is not None:
        return atoms <= known
    query = np.asarray(sorted(atoms), np.uint64)
    where = np.searchsorted(ids, query)
    return bool(np.all(where < len(ids)) and np.all(ids[np.minimum(where, len(ids) - 1)] == query))
