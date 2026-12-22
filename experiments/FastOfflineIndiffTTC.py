"""Array implementation of the SAME graph/priority operations as Algorithm 1.

This does not alter ties, the cycle rule, or priority updates.  SciPy computes
strong components; NumPy builds the graph and tests terminality.  No traces
are accumulated.  Equivalence is verified on the server before scale runs.
"""
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from OfflineIndiffTTC import _functional_cycles


def offline_ttc_ranks(ranks, endowments, priority):
    ranks = np.asarray(ranks)
    n = len(ranks)
    assert ranks.shape == (n,n)
    mu = np.asarray(endowments,dtype=int).copy()
    assert sorted(mu.tolist()) == list(range(n))
    order = list(priority)
    assert sorted(order) == list(range(n))
    active = np.ones(n,dtype=bool)
    result = {}
    while active.any():
        agents = np.flatnonzero(active)
        costs = ranks[np.ix_(agents,mu[agents])]
        graph = costs == costs.min(axis=1)[:,None]
        satisfied = np.diag(graph)
        count, labels = connected_components(csr_matrix(graph), directed=True, connection="strong")
        cross_edge = np.any(graph & (labels[:,None] != labels[None,:]),axis=1)
        bad_component = np.zeros(count,dtype=bool)
        np.logical_or.at(bad_component,labels,cross_edge | ~satisfied)
        terminal = agents[~bad_component[labels]]
        if len(terminal):
            result.update((int(i),int(mu[i])) for i in terminal)
            active[terminal] = False
            continue
        local = np.full(n,-1,dtype=int)
        local[agents] = np.arange(len(agents))
        previous = [int(local[i]) for i in order if active[i]]
        ordered = ~satisfied.copy()
        extended = [i for i in previous if ordered[i]]
        while not ordered.all():
            new_layer = ~ordered & graph[:,ordered].any(axis=1)
            assert new_layer.any(), "priority extension stalled"
            extended.extend(i for i in previous if new_layer[i])
            ordered |= new_layer
        extended = np.asarray(extended,dtype=int)
        successor_local = extended[np.argmax(graph[:,extended],axis=1)]
        successor = {int(i):int(agents[j]) for i,j in zip(agents,successor_local)}
        cycles = _functional_cycles(successor)
        assert cycles
        moving = set().union(*cycles)
        old_mu = mu.copy()
        for i in moving:
            mu[i] = old_mu[successor[i]]
        order = [int(agents[i]) for i in extended if int(agents[i]) not in moving]
        order += [int(agents[i]) for i in extended if int(agents[i]) in moving]
    return result
