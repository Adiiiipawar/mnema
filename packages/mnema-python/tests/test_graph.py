"""Tests for graph traversal (pure BFS, no backend dependency)."""

from __future__ import annotations

from collections.abc import Awaitable, Callable

import pytest

from mnema.backends.base import Edge, EdgeDirection
from mnema.graph import bfs_traverse

pytestmark = pytest.mark.asyncio


def _make_get_edges(
    all_edges: list[Edge],
) -> Callable[[str, EdgeDirection], Awaitable[list[Edge]]]:
    by_source: dict[str, list[Edge]] = {}
    by_target: dict[str, list[Edge]] = {}
    for e in all_edges:
        by_source.setdefault(e.source_id, []).append(e)
        by_target.setdefault(e.target_id, []).append(e)

    async def get_edges(
        node_id: str, direction: EdgeDirection = "both"
    ) -> list[Edge]:
        result: list[Edge] = []
        if direction in ("forward", "both"):
            result.extend(by_source.get(node_id, []))
        if direction in ("backward", "both"):
            result.extend(by_target.get(node_id, []))
        return result

    return get_edges


class TestBfsTraverse:
    async def test_empty_start_ids(self):
        get_edges = _make_get_edges([])
        result = await bfs_traverse([], get_edges, max_depth=2)
        assert result.nodes == []
        assert result.edges == []
        assert result.depths == {}

    async def test_zero_depth_returns_only_starts(self):
        get_edges = _make_get_edges([Edge("A", "B")])
        result = await bfs_traverse(["A"], get_edges, max_depth=0)
        assert result.nodes == ["A"]
        assert result.edges == []
        assert result.depths == {"A": 0}

    async def test_linear_chain(self):
        edges = [Edge("A", "B"), Edge("B", "C")]
        get_edges = _make_get_edges(edges)
        result = await bfs_traverse(["A"], get_edges, max_depth=2)
        assert result.nodes == ["A", "B", "C"]
        assert result.depths == {"A": 0, "B": 1, "C": 2}

    async def test_cycle_safety(self):
        edges = [Edge("A", "B"), Edge("B", "C"), Edge("C", "A")]
        get_edges = _make_get_edges(edges)
        result = await bfs_traverse(["A"], get_edges, max_depth=10)
        assert result.nodes == ["A", "B", "C"]
        assert len(result.nodes) == 3
        # With "both" direction, C is reachable from A in 1 step
        # via the backward edge C→A (A is C's target).
        assert result.depths == {"A": 0, "B": 1, "C": 1}

    async def test_depth_limiting(self):
        edges = [Edge("A", "B"), Edge("B", "C")]
        get_edges = _make_get_edges(edges)
        result = await bfs_traverse(["A"], get_edges, max_depth=1)
        assert result.nodes == ["A", "B"]
        assert "C" not in result.nodes
        assert result.depths == {"A": 0, "B": 1}

    async def test_multiple_starts(self):
        edges = [Edge("A", "B"), Edge("C", "D")]
        get_edges = _make_get_edges(edges)
        result = await bfs_traverse(["A", "C"], get_edges, max_depth=1)
        assert result.nodes == ["A", "C", "B", "D"]
        assert result.depths["A"] == 0
        assert result.depths["C"] == 0
        assert result.depths["B"] == 1
        assert result.depths["D"] == 1

    async def test_forward_direction_only(self):
        edges = [Edge("A", "B"), Edge("C", "B")]
        get_edges = _make_get_edges(edges)
        result = await bfs_traverse(
            ["A"], get_edges, direction="forward", max_depth=2
        )
        assert result.nodes == ["A", "B"]
        assert "C" not in result.nodes

    async def test_backward_direction_only(self):
        edges = [Edge("A", "B"), Edge("B", "C")]
        get_edges = _make_get_edges(edges)
        result = await bfs_traverse(
            ["C"], get_edges, direction="backward", max_depth=2
        )
        assert result.nodes == ["C", "B", "A"]
        assert result.depths == {"C": 0, "B": 1, "A": 2}

    async def test_both_direction_follows_any_edge(self):
        edges = [Edge("A", "B"), Edge("C", "B")]
        get_edges = _make_get_edges(edges)
        result = await bfs_traverse(
            ["A"], get_edges, direction="both", max_depth=2
        )
        assert result.nodes == ["A", "B", "C"]

    async def test_defensive_skip_of_unrelated_edge(self):
        async def get_edges_bad(
            node_id: str, direction: EdgeDirection = "both"
        ) -> list[Edge]:
            return [Edge("X", "Y")]

        result = await bfs_traverse(
            ["A"], get_edges_bad, direction="both", max_depth=1
        )
        assert result.nodes == ["A"]
        assert result.edges == []

    async def test_discovery_order_preserved(self):
        edges = [
            Edge("A", "B"),
            Edge("A", "C"),
            Edge("B", "D"),
            Edge("C", "E"),
        ]
        get_edges = _make_get_edges(edges)
        result = await bfs_traverse(["A"], get_edges, max_depth=2)
        assert result.nodes == ["A", "B", "C", "D", "E"]
        assert result.depths == {
            "A": 0, "B": 1, "C": 1, "D": 2, "E": 2,
        }
