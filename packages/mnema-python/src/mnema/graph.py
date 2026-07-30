"""Pure BFS graph traversal — no backend or service dependencies.

Designed to be backend-agnostic: the only external types used are
:class:`Edge` and :class:`EdgeDirection`, which are pure data.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Awaitable, Callable
from dataclasses import dataclass

from mnema.backends.base import Edge, EdgeDirection


@dataclass(frozen=True)
class TraversalResult:
    """Result of a BFS graph traversal.

    Attributes:
        nodes: Discovered node IDs in BFS discovery order (start_ids first,
            then nodes in the order they were first visited, deduplicated).
        edges: Edges that were traversed to discover new nodes.
        depths: Maps every discovered node ID to its distance from the
            nearest start_id (``0`` for the start nodes).
    """

    nodes: list[str]
    edges: list[Edge]
    depths: dict[str, int]


async def bfs_traverse(
    start_ids: list[str],
    get_edges: Callable[[str, EdgeDirection], Awaitable[list[Edge]]],
    *,
    direction: EdgeDirection = "both",
    max_depth: int = 2,
) -> TraversalResult:
    """BFS traversal outward from ``start_ids``.

    Each step calls ``get_edges(node_id, direction=direction)`` to discover
    neighbors. The traversal never visits a node more than once, making it
    safe for cyclic graphs.

    Args:
        start_ids: Seed node IDs to begin the traversal from.
        get_edges: Async callable returning edges for a given node.
            Must match the signature of ``VectorBackend.get_edges``.
        direction: Edge direction to follow.
        max_depth: Maximum BFS depth. ``0`` returns only the start nodes.

    Returns:
        A :class:`TraversalResult` with discovered nodes, traversed edges,
        and per-node depths.
    """
    visited: set[str] = set(start_ids)
    depths: dict[str, int] = dict.fromkeys(start_ids, 0)
    order: list[str] = list(start_ids)
    discovered_edges: list[Edge] = []
    queue: deque[tuple[str, int]] = deque((nid, 0) for nid in start_ids)

    while queue:
        current_id, depth = queue.popleft()
        if depth >= max_depth:
            continue

        edges = await get_edges(current_id, direction=direction)
        next_depth = depth + 1

        for edge in edges:
            if edge.source_id == current_id:
                neighbor = edge.target_id
            elif edge.target_id == current_id:
                neighbor = edge.source_id
            else:
                continue

            if neighbor in visited:
                continue

            visited.add(neighbor)
            depths[neighbor] = next_depth
            order.append(neighbor)
            discovered_edges.append(edge)
            queue.append((neighbor, next_depth))

    return TraversalResult(nodes=order, edges=discovered_edges, depths=depths)
