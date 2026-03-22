#!/usr/bin/env python3
"""Exact maximum clique / independent-set solver with benchmarking.

Implements a recursive include/exclude backtracking strategy with pruning:
  - Vertices are considered in a fixed order (default: descending degree).
  - At each recursion step we branch on including or excluding a vertex.
  - We prune when current_size + possible_remaining <= best_size.

Supports:
  - Solving maximum clique directly.
  - Solving maximum independent set by solving clique in complement graph.
  - Random graph generation and empirical runtime benchmarking.
"""

from __future__ import annotations

import argparse
import random
import statistics
import time
from dataclasses import dataclass
from typing import List, Sequence, Tuple


def make_empty_adj(n: int) -> List[int]:
    """Return adjacency bitmasks for n vertices."""
    return [0] * n


def add_edge(adj: List[int], u: int, v: int) -> None:
    """Add an undirected edge (u, v) to bitmask adjacency list."""
    if u == v:
        return
    adj[u] |= 1 << v
    adj[v] |= 1 << u


def erdos_renyi_graph(n: int, p: float, rng: random.Random) -> List[int]:
    """Generate G(n, p) as adjacency bitmasks."""
    adj = make_empty_adj(n)
    for u in range(n):
        for v in range(u + 1, n):
            if rng.random() < p:
                add_edge(adj, u, v)
    return adj


def complement_graph(adj: Sequence[int]) -> List[int]:
    """Return complement graph adjacency bitmasks."""
    n = len(adj)
    all_mask = (1 << n) - 1
    out: List[int] = [0] * n
    for u in range(n):
        # Keep all non-self bits, then remove existing neighbors.
        out[u] = (all_mask ^ (1 << u)) & ~adj[u]
    return out


def reorder_by_degree_desc(adj: Sequence[int]) -> Tuple[List[int], List[int]]:
    """Return (order, inverse_order) sorted by descending degree."""
    n = len(adj)
    order = list(range(n))
    order.sort(key=lambda v: adj[v].bit_count(), reverse=True)
    inv = [0] * n
    for idx, v in enumerate(order):
        inv[v] = idx
    return order, inv


def reindex_graph(adj: Sequence[int], order: Sequence[int], inv: Sequence[int]) -> List[int]:
    """Reindex graph adjacency to match the given vertex order."""
    n = len(adj)
    out = [0] * n
    for new_u, old_u in enumerate(order):
        nbrs = adj[old_u]
        new_mask = 0
        x = nbrs
        while x:
            lsb = x & -x
            old_v = lsb.bit_length() - 1
            new_mask |= 1 << inv[old_v]
            x ^= lsb
        out[new_u] = new_mask
    return out


@dataclass
class SolveResult:
    size: int
    vertices: List[int]
    explored_nodes: int
    elapsed_s: float


class MaxCliqueSolver:
    """Exact max-clique via include/exclude backtracking + pruning."""

    def __init__(self, adj: Sequence[int]) -> None:
        self.adj = list(adj)
        self.n = len(adj)
        self.best_size = 0
        self.best_set_mask = 0
        self.explored_nodes = 0
        self._time_limit_s: float | None = None
        self._start = 0.0

    def _timeout(self) -> bool:
        return self._time_limit_s is not None and (time.perf_counter() - self._start) >= self._time_limit_s

    def solve(self, time_limit_s: float | None = None) -> SolveResult:
        """Compute exact maximum clique for this graph."""
        self.best_size = 0
        self.best_set_mask = 0
        self.explored_nodes = 0
        self._time_limit_s = time_limit_s
        self._start = time.perf_counter()

        candidates = (1 << self.n) - 1
        self._dfs(candidates, 0, 0)

        elapsed = time.perf_counter() - self._start
        vertices = [i for i in range(self.n) if (self.best_set_mask >> i) & 1]
        return SolveResult(self.best_size, vertices, self.explored_nodes, elapsed)

    def _dfs(self, candidates: int, current_size: int, current_mask: int) -> None:
        self.explored_nodes += 1
        if self._timeout():
            return

        if candidates == 0:
            if current_size > self.best_size:
                self.best_size = current_size
                self.best_set_mask = current_mask
            return

        # Prune when even taking all remaining candidates cannot beat best.
        if current_size + candidates.bit_count() <= self.best_size:
            return

        # Branch vertex choice: highest degree among candidates tends to shrink
        # include-branch quickly and improves pruning in practice.
        v = self._select_branch_vertex(candidates)

        # Include v: clique candidates must be neighbors of v.
        self._dfs(candidates & self.adj[v], current_size + 1, current_mask | (1 << v))
        if self._timeout():
            return

        # Exclude v: remove v from candidate set.
        self._dfs(candidates & ~(1 << v), current_size, current_mask)

    def _select_branch_vertex(self, candidates: int) -> int:
        """Pick a candidate vertex with max degree within candidate set."""
        best_v = -1
        best_deg = -1
        x = candidates
        while x:
            lsb = x & -x
            v = lsb.bit_length() - 1
            deg = (self.adj[v] & candidates).bit_count()
            if deg > best_deg:
                best_deg = deg
                best_v = v
            x ^= lsb
        return best_v


def solve_max_clique(
    adj: Sequence[int], *,
    order_heuristic: str = "degree_desc",
    time_limit_s: float | None = None,
) -> SolveResult:
    """Solve max clique and map result back to original labels."""
    n = len(adj)
    if n == 0:
        return SolveResult(0, [], 0, 0.0)

    if order_heuristic == "degree_desc":
        order, inv = reorder_by_degree_desc(adj)
    elif order_heuristic == "identity":
        order = list(range(n))
        inv = list(range(n))
    else:
        raise ValueError(f"Unknown order heuristic: {order_heuristic}")

    adj_reindexed = reindex_graph(adj, order, inv)
    solver = MaxCliqueSolver(adj_reindexed)
    res = solver.solve(time_limit_s=time_limit_s)
    # Map back to original vertex ids.
    original_vertices = sorted(order[v] for v in res.vertices)
    return SolveResult(res.size, original_vertices, res.explored_nodes, res.elapsed_s)


def solve_max_independent_set(
    adj: Sequence[int], *,
    order_heuristic: str = "degree_desc",
    time_limit_s: float | None = None,
) -> SolveResult:
    """Solve max independent set via max clique in complement graph."""
    comp = complement_graph(adj)
    return solve_max_clique(comp, order_heuristic=order_heuristic, time_limit_s=time_limit_s)


def parse_edge_list(path: str) -> List[int]:
    """Read graph from edge-list text file.

    File format:
      n m
      u v
      ...
    Vertices are 0-indexed, edges undirected.
    """
    with open(path, "r", encoding="utf-8") as f:
        first = f.readline().strip().split()
        if len(first) != 2:
            raise ValueError("First line must be: n m")
        n = int(first[0])
        m = int(first[1])
        adj = make_empty_adj(n)
        for i in range(m):
            line = f.readline()
            if not line:
                raise ValueError(f"Missing edge line {i + 1}/{m}")
            u_str, v_str = line.strip().split()
            add_edge(adj, int(u_str), int(v_str))
    return adj


def benchmark_limit(
    *,
    p: float,
    seeds_per_n: int,
    start_n: int,
    max_n: int,
    hour_budget_s: float,
    per_instance_cap_s: float,
) -> Tuple[int, List[Tuple[int, float, float]]]:
    """Empirically find largest n likely to finish within hour budget.

    For each n, run `seeds_per_n` random instances and use median runtime.
    Stop when median exceeds `hour_budget_s`.
    """
    stats: List[Tuple[int, float, float]] = []
    largest_ok = start_n - 1

    for n in range(start_n, max_n + 1):
        runtimes: List[float] = []
        timed_out = 0
        for s in range(seeds_per_n):
            rng = random.Random(10_000 * n + s)
            adj = erdos_renyi_graph(n, p, rng)
            res = solve_max_clique(adj, order_heuristic="degree_desc", time_limit_s=per_instance_cap_s)
            runtimes.append(res.elapsed_s)
            if res.elapsed_s >= per_instance_cap_s:
                timed_out += 1

        med = statistics.median(runtimes)
        mx = max(runtimes)
        stats.append((n, med, mx))
        print(f"n={n:3d}  median={med:9.3f}s  max={mx:9.3f}s  capped={timed_out}/{seeds_per_n}")

        if med <= hour_budget_s and timed_out == 0:
            largest_ok = n
        else:
            break

    return largest_ok, stats


def format_solution(label: str, res: SolveResult) -> str:
    return (
        f"{label} size: {res.size}\n"
        f"{label} set: {res.vertices}\n"
        f"explored search nodes: {res.explored_nodes}\n"
        f"elapsed: {res.elapsed_s:.6f}s"
    )


def build_cli() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Exact max clique / independent set solver.")
    sub = p.add_subparsers(dest="mode", required=True)

    solve = sub.add_parser("solve", help="Solve one graph (from file or random).")
    solve.add_argument("--target", choices=["clique", "independent"], default="clique")
    solve.add_argument("--input", type=str, default=None, help="Edge-list file path.")
    solve.add_argument("--n", type=int, default=None, help="Random graph node count if no --input.")
    solve.add_argument("--p", type=float, default=0.5, help="Random graph edge probability.")
    solve.add_argument("--seed", type=int, default=0, help="Random seed for generated graph.")
    solve.add_argument("--order", choices=["degree_desc", "identity"], default="degree_desc")
    solve.add_argument("--time-limit", type=float, default=None, help="Optional cutoff in seconds.")

    bench = sub.add_parser("benchmark", help="Benchmark random graphs by increasing n.")
    bench.add_argument("--p", type=float, default=0.5, help="Random graph edge probability.")
    bench.add_argument("--seeds-per-n", type=int, default=3)
    bench.add_argument("--start-n", type=int, default=10)
    bench.add_argument("--max-n", type=int, default=140)
    bench.add_argument("--hour-budget", type=float, default=3600.0)
    bench.add_argument(
        "--per-instance-cap",
        type=float,
        default=3600.0,
        help="Per random instance hard cutoff in seconds.",
    )
    return p


def main() -> None:
    args = build_cli().parse_args()

    if args.mode == "solve":
        if args.input:
            adj = parse_edge_list(args.input)
        else:
            if args.n is None:
                raise SystemExit("For generated graph, pass --n.")
            rng = random.Random(args.seed)
            adj = erdos_renyi_graph(args.n, args.p, rng)

        if args.target == "clique":
            res = solve_max_clique(adj, order_heuristic=args.order, time_limit_s=args.time_limit)
            print(format_solution("maximum clique", res))
        else:
            res = solve_max_independent_set(adj, order_heuristic=args.order, time_limit_s=args.time_limit)
            print(format_solution("maximum independent set", res))

    elif args.mode == "benchmark":
        largest_ok, _ = benchmark_limit(
            p=args.p,
            seeds_per_n=args.seeds_per_n,
            start_n=args.start_n,
            max_n=args.max_n,
            hour_budget_s=args.hour_budget,
            per_instance_cap_s=args.per_instance_cap,
        )
        print()
        print(f"Largest n observed within hour-budget criterion: {largest_ok}")


if __name__ == "__main__":
    main()
