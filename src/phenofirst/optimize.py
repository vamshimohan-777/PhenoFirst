"""Constrained sequential test selection.

Setting. The child's aetiology is one of a set of atoms with probability mass w (the masses sum to at
most 1; the remainder is "no diagnosis reachable"). Test t detects atom a with probability det[t, a],
independently across tests given the atom. Tests are run one at a time and testing stops at the first
diagnosis.

For a set S of tests, whatever the order:
    yield(S)          = sum_a w_a * (1 - prod_{t in S} (1 - det[t, a]))
    worst-case cost   = sum_{t in S} cost_t                       (every test negative)
For an order (t_1 .. t_k) of S:
    expected cost     = sum_i cost_{t_i} * P(no diagnosis before step i)

The solver enumerates every subset exactly (atoms with identical detection profiles are merged first,
so this is cheap), keeps subsets that respect the budget and the requires/excludes constraints, picks
the one with the highest yield (ties: lowest expected cost), and orders it by dynamic programming over
subsets to minimise expected cost.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

_EPS = 1e-12


class OptimiserError(RuntimeError):
    pass


def group_atoms(det: np.ndarray, mass: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Merge atoms that every test treats identically. Returns (det_groups [tests x G], mass_groups [G])."""
    live = mass > 0
    if det.shape[1] == 0 or not live.any():
        return np.zeros((det.shape[0], 0)), np.zeros(0)
    det, mass = det[:, live], mass[live]
    profiles, inverse = np.unique(np.round(det.T, 6), axis=0, return_inverse=True)
    grouped = np.bincount(np.asarray(inverse).ravel(), weights=mass, minlength=len(profiles))
    return profiles.T.copy(), grouped


@dataclass
class SubsetTables:
    """Exact yield / cost tables over all subsets of n tests (subset = bitmask over test positions)."""

    n: int
    costs: np.ndarray
    total_mass: float
    yield_: np.ndarray  # P(diagnosis) if every test in the subset is done
    worst_cost: np.ndarray
    expected_cost: np.ndarray  # under the best order; inf where the subset violates a constraint
    last: np.ndarray  # last test of the best order
    valid: np.ndarray

    def order(self, subset: int) -> list[int]:
        out: list[int] = []
        while subset:
            t = int(self.last[subset])
            if t < 0:
                raise OptimiserError("internal error: no feasible order for subset")
            out.append(t)
            subset ^= 1 << t
        return out[::-1]


def build_tables(
    det: np.ndarray,
    mass: np.ndarray,
    costs: np.ndarray,
    requires: list[list[int]] | None = None,
    excludes: list[list[int]] | None = None,
    max_tests: int = 14,
) -> SubsetTables:
    n = det.shape[0]
    if n > max_tests:
        raise OptimiserError(
            f"{n} candidate tests exceed the exact-search limit of {max_tests}; mark fewer tests as available "
            "or raise optimiser.max_exact_tests in config/model.yaml"
        )
    requires = requires or [[] for _ in range(n)]
    excludes = excludes or [[] for _ in range(n)]
    size = 1 << n
    costs = np.asarray(costs, dtype=float)

    # missed[S] = probability mass still undiagnosed after all tests in S, built by doubling
    missed = np.zeros(size)
    n_groups = det.shape[1]
    block = max(1, int(4e7 // size))
    for lo in range(0, n_groups, block):
        hi = min(lo + block, n_groups)
        miss = np.ones((1, hi - lo))
        for t in range(n):
            miss = np.vstack([miss, miss * (1.0 - det[t, lo:hi])])
        missed += miss @ mass[lo:hi]
    total_mass = float(mass.sum())
    yield_ = np.clip(total_mass - missed, 0.0, None)
    residual = 1.0 - yield_  # P(no diagnosis yet)

    masks = np.arange(size)
    worst = np.zeros(size)
    for t in range(n):
        worst[(masks >> t) & 1 == 1] += costs[t]

    valid = np.ones(size, dtype=bool)
    for t in range(n):
        has_t = (masks >> t) & 1 == 1
        for r in requires[t]:
            valid &= ~has_t | ((masks >> r) & 1 == 1)
        for e in excludes[t]:
            valid &= ~(has_t & ((masks >> e) & 1 == 1))

    # dependants[t] = bitmask of tests that require t (t cannot be last while any of them is present)
    dependants = [0] * n
    for t in range(n):
        for r in requires[t]:
            dependants[r] |= 1 << t

    expected = np.full(size, np.inf)
    expected[0] = 0.0
    last = np.full(size, -1, dtype=int)
    popcount = np.zeros(size, dtype=int)
    for t in range(n):
        popcount += (masks >> t) & 1
    for k in range(1, n + 1):
        layer = masks[(popcount == k) & valid]
        for t in range(n):
            sel = layer[((layer >> t) & 1 == 1) & ((layer & dependants[t]) == 0)]
            if sel.size == 0:
                continue
            prev = sel ^ (1 << t)
            cand = expected[prev] + costs[t] * residual[prev]
            better = cand < expected[sel] - _EPS
            expected[sel[better]] = cand[better]
            last[sel[better]] = t
    return SubsetTables(n, costs, total_mass, yield_, worst, expected, last, valid)


@dataclass
class Step:
    test: int
    cost: float
    p_reach: float  # probability the pathway gets this far (no diagnosis from earlier steps)
    step_yield: float  # unconditional probability the diagnosis is made at this step
    cumulative_yield: float
    expected_cumulative_cost: float


@dataclass
class Pathway:
    order: list[int]
    steps: list[Step] = field(default_factory=list)
    expected_yield: float = 0.0
    expected_cost: float = 0.0
    worst_case_cost: float = 0.0

    @property
    def cost_per_diagnosis(self) -> float | None:
        return self.expected_cost / self.expected_yield if self.expected_yield > _EPS else None


def pathway_from_order(order: list[int], tables: SubsetTables) -> Pathway:
    steps, subset, spent = [], 0, 0.0
    for t in order:
        p_reach = 1.0 - float(tables.yield_[subset])
        nxt = subset | (1 << t)
        spent += tables.costs[t] * p_reach
        steps.append(
            Step(
                test=t,
                cost=float(tables.costs[t]),
                p_reach=p_reach,
                step_yield=float(tables.yield_[nxt] - tables.yield_[subset]),
                cumulative_yield=float(tables.yield_[nxt]),
                expected_cumulative_cost=spent,
            )
        )
        subset = nxt
    return Pathway(order, steps, float(tables.yield_[subset]), spent, float(tables.worst_cost[subset]))


def best_pathway(tables: SubsetTables, budget: float, min_step_yield: float = 0.0) -> Pathway:
    """Highest-yield feasible subset within the budget, in its cheapest order."""
    feasible = tables.valid & np.isfinite(tables.expected_cost) & (tables.worst_cost <= budget + 1e-9)
    idx = np.flatnonzero(feasible)
    top = tables.yield_[idx].max()
    ties = idx[tables.yield_[idx] >= top - _EPS]
    subset = int(ties[np.argmin(tables.expected_cost[ties])])

    # drop steps whose marginal contribution is negligible (never one that another kept test requires)
    while subset and min_step_yield > 0:
        candidates = []
        for t in range(tables.n):
            if not (subset >> t) & 1:
                continue
            smaller = subset ^ (1 << t)
            if not feasible[smaller]:
                continue
            gain = tables.yield_[subset] - tables.yield_[smaller]
            if gain < min_step_yield:
                candidates.append((gain, t, smaller))
        if not candidates:
            break
        subset = min(candidates)[2]
    return pathway_from_order(tables.order(subset), tables)


def fixed_order_pathway(preference: list[int], tables: SubsetTables, budget: float) -> Pathway:
    """A guideline-style strategy: take tests in the given order, skipping any that does not fit the
    remaining budget or breaks a constraint."""
    order: list[int] = []
    subset, spent = 0, 0.0
    for t in preference:
        nxt = subset | (1 << t)
        if spent + tables.costs[t] > budget + 1e-9 or not tables.valid[nxt]:
            continue
        order.append(t)
        subset, spent = nxt, spent + float(tables.costs[t])
    return pathway_from_order(order, tables)


def frontier(tables: SubsetTables, cost_basis: str = "worst_case", max_cost: float | None = None) -> list[dict[str, float | int]]:
    """Pareto-efficient subsets: no other feasible subset is both cheaper and higher-yield."""
    cost = tables.worst_cost if cost_basis == "worst_case" else tables.expected_cost
    ok = tables.valid & np.isfinite(tables.expected_cost)
    if max_cost is not None:
        ok &= tables.worst_cost <= max_cost + 1e-9
    idx = np.flatnonzero(ok)
    idx = idx[np.lexsort((-tables.yield_[idx], cost[idx]))]
    out: list[dict[str, float | int]] = []
    best = -1.0
    for s in idx:
        if tables.yield_[s] > best + 1e-9:
            best = float(tables.yield_[s])
            out.append(
                {
                    "subset": int(s),
                    "cost": float(cost[s]),
                    "yield": best,
                    "worst_case_cost": float(tables.worst_cost[s]),
                    "expected_cost": float(tables.expected_cost[s]),
                }
            )
    return out


def allocate_budget(frontiers: list[list[dict[str, float | int]]], total_budget: float) -> list[int]:
    """Choose one frontier point per patient to maximise total expected diagnoses within a shared budget.

    Multiple-choice knapsack solved by the standard greedy on the upper concave hull of each patient's
    frontier (optimal for the LP relaxation; the integrality gap is at most one hull step).
    Returns the chosen index into each patient's frontier.
    """
    increments: list[tuple[float, int, int, float]] = []  # (efficiency, patient, hull position, extra cost)
    hulls: list[list[int]] = []
    for p, points in enumerate(frontiers):
        hull = _concave_hull(points)
        hulls.append(hull)
        for pos in range(1, len(hull)):
            a, b = points[hull[pos - 1]], points[hull[pos]]
            d_cost, d_yield = float(b["cost"]) - float(a["cost"]), float(b["yield"]) - float(a["yield"])
            if d_cost > 0 and d_yield > 0:
                increments.append((d_yield / d_cost, p, pos, d_cost))
    level = [0] * len(frontiers)
    spent = sum(float(points[hull[0]]["cost"]) for points, hull in zip(frontiers, hulls) if hull)
    for _eff, p, pos, d_cost in sorted(increments, key=lambda x: -x[0]):
        if level[p] == pos - 1 and spent + d_cost <= total_budget + 1e-9:
            level[p] = pos
            spent += d_cost
    return [hull[lv] if hull else -1 for hull, lv in zip(hulls, level)]


def _concave_hull(points: list[dict[str, float | int]]) -> list[int]:
    """Indices of the frontier points on the upper concave hull, starting from the cheapest."""
    hull: list[int] = []
    for i, pt in enumerate(points):
        while len(hull) >= 2:
            a, b = points[hull[-2]], points[hull[-1]]
            cross = (float(b["cost"]) - float(a["cost"])) * (float(pt["yield"]) - float(a["yield"])) - (
                float(b["yield"]) - float(a["yield"])
            ) * (float(pt["cost"]) - float(a["cost"]))
            if cross >= 0:  # b lies on or below the chord a -> pt
                hull.pop()
            else:
                break
        hull.append(i)
    return hull
