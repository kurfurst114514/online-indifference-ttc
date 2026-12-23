"""Array implementation of Appendix Algorithm S1 on capacitated schools."""
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

from OfflineIndiffTTC import _functional_cycles, _market_inputs, _move_cycles_last


def _terminal_students(favorites, held, vacant, satisfied):
    """Find closed, satisfied SCCs of the student–school graph."""
    n, m = favorites.shape
    i, h = np.nonzero(favorites)
    # All schools point to their holders. Route the extra edges from
    # undersubscribed schools to all students through a shared vertex.
    # This preserves reachability and sinks without a dense vacancy block.
    students = np.arange(n)
    free = np.flatnonzero(vacant)
    hub = n + m
    rows = np.concatenate((i, n + held, n + free, np.full(n, hub)))
    cols = np.concatenate((n + h, students, np.full(free.size, hub), students))
    graph = csr_matrix((np.ones(len(rows), dtype=bool), (rows, cols)),
                       shape=(hub + 1, hub + 1))
    count, labels = connected_components(graph, directed=True, connection="strong")
    bad = np.zeros(count, dtype=bool)
    bad[labels[:n][~satisfied]] = True
    cross = labels[rows] != labels[cols]
    bad[labels[rows[cross]]] = True
    return ~bad[labels[:n]]


def _extend_orders(favorites, held, vacant, satisfied):
    """Rows and columns already follow the preceding R and O respectively."""
    students = ~satisfied
    schools = np.zeros(favorites.shape[1], dtype=bool)
    r_layers = [np.flatnonzero(students)]
    o_layers = []
    while not (students.all() and schools.all()):
        new_h = vacant.copy()
        new_h[held[students]] = True
        new_h &= ~schools
        if not new_h.any():
            raise RuntimeError("S1 could not extend both priority orders")
        schools |= new_h
        o_layers.append(np.flatnonzero(new_h))
        new_i = ~students & favorites[:, new_h].any(axis=1)
        students |= new_i
        r_layers.append(np.flatnonzero(new_i))
    return np.concatenate(r_layers), np.concatenate(o_layers)


def offline_ttc_ranks(ranks, endowments, priority, *, capacities=None, school_order=None):
    """Run S1 using a student-by-school rank matrix and independent R and O."""
    ranks = np.asarray(ranks)
    n = len(ranks)
    mu, students, capacity, schools = _market_inputs(
        n, endowments, priority, capacities, school_order
    )
    if ranks.shape != (n, len(capacity)):
        raise ValueError("ranks must have one column per school")
    mu = np.asarray(mu, dtype=int)
    capacity = np.asarray(capacity, dtype=int)
    students = np.asarray(students, dtype=int)
    schools = np.asarray(schools, dtype=int)
    while students.size:
        schools = schools[capacity[schools] > 0]
        costs = ranks[np.ix_(students, schools)]
        favorites = costs == costs.min(axis=1, keepdims=True)
        local = np.empty(len(capacity), dtype=int)
        local[schools] = np.arange(len(schools))
        held = local[mu[students]]
        satisfied = favorites[np.arange(students.size), held]
        vacant = np.bincount(held, minlength=schools.size) < capacity[schools]

        terminal = _terminal_students(favorites, held, vacant, satisfied)
        if terminal.any():
            np.subtract.at(capacity, mu[students[terminal]], 1)
            students = students[~terminal]
            continue

        r, o = _extend_orders(favorites, held, vacant, satisfied)
        chosen = o[np.argmax(favorites[:, o], axis=1)]
        # The earliest holder in R wins at a full school. A school with
        # spare capacity points to the first student in all of R.
        first = np.full(schools.size, students.size)
        np.minimum.at(first, held[r], np.arange(students.size))
        first[vacant] = 0
        # Contract the two edges i -> h -> j only after breaking both ties.
        successor = r[first[chosen]]
        cycles = _functional_cycles({int(i): int(successor[i]) for i in r})
        for cycle in cycles:
            moving = list(cycle)
            mu[students[moving]] = schools[chosen[moving]]
        students = students[_move_cycles_last(r, cycles)]
        schools = schools[o]

    return dict(enumerate(mu.tolist()))
