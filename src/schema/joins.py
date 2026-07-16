"""
Resolves join paths between required tables using the `relationships`
graph from the semantic schema -- pure graph traversal, no LLM. Where
multiple relationships connect the same pair of tables (e.g. CATALOG_SALES
has two separate edges to DATE_DIM, one for sold date and one for ship
date), this surfaces ALL candidates rather than silently guessing -- that
disambiguation genuinely needs context about what the visual is asking
for, which belongs to the SQL generation agent (an LLM step), not to this
deterministic resolver.
"""

from collections import deque
from dataclasses import dataclass, field


FACT_TABLE_HINTS = ("SALES", "RETURNS")


@dataclass
class JoinEdge:
    relationship_name: str
    left_table: str
    right_table: str
    columns: list[tuple[str, str]]  # [(left_column, right_column), ...]


@dataclass
class JoinHop:
    from_table: str
    to_table: str
    candidates: list[JoinEdge]  # >1 means ambiguous -- SQL agent must pick

    @property
    def is_ambiguous(self) -> bool:
        return len(self.candidates) > 1


@dataclass
class JoinPlan:
    anchor_table: str
    hops: list[JoinHop] = field(default_factory=list)
    unreachable: list[str] = field(default_factory=list)

    @property
    def is_complete(self) -> bool:
        return not self.unreachable

    @property
    def has_ambiguity(self) -> bool:
        return any(h.is_ambiguous for h in self.hops)


def _build_multigraph(relationships: list[dict]) -> dict[str, list[JoinEdge]]:
    """Undirected adjacency list. Each relationship contributes an edge
    in both directions so BFS can start from either table.
    """
    graph: dict[str, list[JoinEdge]] = {}
    for rel in relationships:
        left = rel["left_table"].upper()
        right = rel["right_table"].upper()
        cols = [
            (c["left_column"].upper(), c["right_column"].upper())
            for c in rel["relationship_columns"]
        ]
        fwd = JoinEdge(rel["name"], left, right, cols)
        bwd = JoinEdge(rel["name"], right, left, [(r, l) for l, r in cols])
        graph.setdefault(left, []).append(fwd)
        graph.setdefault(right, []).append(bwd)
    return graph


def _choose_anchor(required_tables: list[str]) -> str:
    """Prefer a fact table (sales/returns) as the join anchor since those
    are almost always the center of a star-schema query. Falls back to
    alphabetically first for determinism (stable output across runs).
    """
    for hint in FACT_TABLE_HINTS:
        for t in sorted(required_tables):
            if hint in t:
                return t
    return sorted(required_tables)[0]


def _bfs_path(graph: dict[str, list[JoinEdge]], start: str, goal: str) -> list[JoinHop] | None:
    """Shortest path start -> goal. Each step of the path becomes a
    JoinHop; if the graph has multiple parallel edges for that exact
    (from, to) pair, all of them are attached as candidates.
    """
    if start == goal:
        return []
    if start not in graph:
        return None

    visited = {start}
    queue = deque([(start, [])])

    while queue:
        node, path = queue.popleft()
        for edge in graph.get(node, []):
            destination = edge.right_table
            if destination in visited:
                continue
            new_path = path + [edge]
            if destination == goal:
                return _collapse_to_hops(new_path)
            visited.add(destination)
            queue.append((destination, new_path))
    return None


def _collapse_to_hops(edges: list[JoinEdge]) -> list[JoinHop]:
    """A raw BFS path is a list of single edges. Re-attach any parallel
    edges (other relationships connecting the same from/to pair) so the
    caller can see ambiguity, even though BFS only walked one of them.
    """
    hops = []
    for edge in edges:
        hops.append(JoinHop(from_table=edge.left_table, to_table=edge.right_table, candidates=[edge]))
    return hops


def _attach_parallel_candidates(hops: list[JoinHop], graph: dict[str, list[JoinEdge]]) -> None:
    for hop in hops:
        parallels = [
            e for e in graph.get(hop.from_table, [])
            if e.right_table == hop.to_table
        ]
        # de-dup by relationship_name in case of self-referencing weirdness
        seen = set()
        candidates = []
        for e in parallels:
            if e.relationship_name not in seen:
                seen.add(e.relationship_name)
                candidates.append(e)
        if candidates:
            hop.candidates = candidates


def resolve_join_paths(required_tables: list[str], relationships: list[dict]) -> JoinPlan:
    required = [t.upper() for t in required_tables]
    graph = _build_multigraph(relationships)

    if len(required) <= 1:
        anchor = required[0] if required else ""
        return JoinPlan(anchor_table=anchor, hops=[], unreachable=[])

    anchor = _choose_anchor(required)
    others = [t for t in required if t != anchor]

    all_hops: dict[tuple[str, str], JoinHop] = {}
    unreachable = []

    for target in others:
        path = _bfs_path(graph, anchor, target)
        if path is None:
            unreachable.append(target)
            continue
        for hop in path:
            _attach_parallel_candidates([hop], graph)
            key = (hop.from_table, hop.to_table)
            if key not in all_hops:
                all_hops[key] = hop

    return JoinPlan(
        anchor_table=anchor,
        hops=list(all_hops.values()),
        unreachable=unreachable,
    )
