"""Edge lists that name each contact once must not silently halve the network."""

import warnings

import numpy as np
import pytest
import torch

import flashspread as fs


def _dense(graph) -> torch.Tensor:
    """Weight of every ``[target, source]`` pair, adding up repeated edges."""
    source, target = graph.to_edge_index()
    dense = torch.zeros(graph.num_nodes, graph.num_nodes)
    return dense.index_put_((target, source), graph.weights, accumulate=True)


def _ring(n: int) -> torch.Tensor:
    node = torch.arange(n)
    return torch.stack((node, (node + 1) % n))


def _build(edges, n, **kwargs):
    """Build a graph, turning any warning into an error."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        return fs.from_edges(torch.as_tensor(edges), n, device="cpu", **kwargs)


@pytest.mark.parametrize("n", [5, 1000])
def test_a_list_naming_each_contact_once_warns_unless_told_what_it_means(n):
    one_way = _ring(n)
    with pytest.warns(UserWarning, match="symmetric=True") as caught:
        graph = fs.from_edges(one_way, n, device="cpu")
    assert [w.filename for w in caught] == [__file__]
    assert graph.num_edges == n  # used as given

    assert torch.equal(_dense(_build(one_way, n, symmetric=False)), _dense(graph))
    both_ways = torch.cat((one_way, one_way.flip(0)), dim=1)
    expected = _dense(_build(both_ways, n))
    assert torch.equal(_dense(_build(one_way, n, symmetric=True)), expected)
    assert torch.equal(_dense(_build(both_ways, n, symmetric=True)), expected)


def test_lists_that_give_no_reason_to_warn():
    _build(torch.empty((2, 0), dtype=torch.long), 3)
    _build(torch.empty((2, 0), dtype=torch.long), 0, symmetric=True)
    _build([[0, 1], [0, 1]], 2)  # self-loops only
    _build([[0, 1, 1], [1, 0, 2]], 3)  # directed, partly reciprocated


@pytest.mark.parametrize("weighted", [False, True])
def test_symmetric_stores_each_contact_once_per_direction(weighted):
    rng = np.random.default_rng(3)
    for _ in range(30):
        n, count = int(rng.integers(1, 12)), int(rng.integers(1, 40))
        edges = rng.integers(0, n, (2, count))
        contact_weight = rng.integers(1, 9, (n, n)) / 4
        contact_weight = np.minimum(contact_weight, contact_weight.T)
        weights = contact_weight[edges[0], edges[1]] if weighted else np.ones(count)

        expected = torch.zeros(n, n)
        for (source, target), weight in zip(edges.T, weights):
            expected[target, source] = expected[source, target] = float(weight)
        graph = _build(
            edges, n, symmetric=True, weights=torch.as_tensor(weights) if weighted else None
        )
        assert torch.equal(_dense(graph), expected)
        assert graph.num_edges == int((expected > 0).sum())


def test_the_one_way_check_matches_an_exhaustive_search():
    from flashspread.core.graph import GraphCSR, _no_edge_has_its_reverse

    rng = np.random.default_rng(4)
    outcomes = []
    for _ in range(300):
        n = int(rng.integers(2, 40))
        edges = rng.integers(0, n, (2, int(rng.integers(1, 30))))
        pairs = {(s, t) for s, t in edges.T.tolist() if s != t}
        expected = bool(pairs) and not any((t, s) in pairs for s, t in pairs)
        graph = GraphCSR(torch.as_tensor(edges), n)
        assert _no_edge_has_its_reverse(graph) == expected
        outcomes.append(expected)
    assert 50 < sum(outcomes) < 250  # both answers are exercised


def test_symmetric_rejects_what_it_cannot_represent():
    edges = [[0, 1, 2], [1, 0, 3]]
    with pytest.raises(ValueError, match="nodes 0 and 1 .* weights (1 and 2|2 and 1)$"):
        _build(edges, 4, symmetric=True, weights=torch.tensor([1.0, 2.0, 1.0]))
    with pytest.raises(ValueError, match="node ids"):
        _build([[0, 5], [1, 0]], 4, symmetric=True)
    with pytest.raises(TypeError, match="symmetric"):
        _build(edges, 4, symmetric="yes")


def test_load_graph_handles_a_file_naming_each_contact_once(tmp_path):
    path = tmp_path / "contacts.txt"
    path.write_text("1 2 0.5\n2 3 1.5\n")
    with pytest.warns(UserWarning, match="symmetric=True") as caught:
        assert fs.load_graph(path, base=1).num_edges == 2
    assert [w.filename for w in caught] == [__file__]
    graph = fs.load_graph(path, base=1, symmetric=True)
    assert torch.equal(
        _dense(graph), torch.tensor([[0, 0.5, 0], [0.5, 0, 1.5], [0, 1.5, 0]])
    )
