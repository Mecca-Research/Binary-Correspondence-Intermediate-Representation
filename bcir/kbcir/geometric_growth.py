"""Exact geometric growth generators, Ford/Farey refinement, dual-graph tracking,
and persistent-homology instruments for BCIR (G1–G5 reference oracle).

Pure Python stdlib (zero external dependencies). All structural invariants
(V_t = (3^t + 5)/2, E_t = 3 V_t - 6, Farey determinants |ad - bc| = 1,
Ford circle centers/radii, exact DAG topological ordering, and GF(2) boundary
reduction for persistent homology) use exact integer or rational arithmetic.

This module is an opt-in research/verification instrument (quarantined off the
hot planning/lowering path in tools/perf/import_graph.py). A geometric
construction proposes candidate topologies or tracks checkpoint organization;
it never asserts that added nodes or higher degree automatically improve
learning or prove numerical sensitivity without an explicit validation gate.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from fractions import Fraction
import hashlib
import math
from typing import Mapping, Sequence


class GeometricGrowthError(ValueError):
    """Invalid geometric growth construction, DAG violation, or unverified growth acceptance."""


# --- G1: Exact Apollonian & Matched-Budget Sparse Graph Generators ---


@dataclass(frozen=True)
class GeometricGraph:
    """Undirected graph + canonical topological DAG orientation (u < v) and structural stats."""

    kind: str
    num_nodes: int
    edges: tuple[tuple[int, int], ...]  # canonical undirected pairs (u < v)
    faces: tuple[tuple[int, int, int], ...]  # active triangular faces (Apollonian) or empty
    generations: int

    def adjacency(self) -> list[list[int]]:
        adj: list[list[int]] = [[] for _ in range(self.num_nodes)]
        for u, v in self.edges:
            adj[u].append(v)
            adj[v].append(u)
        return adj

    def dag_predecessors(self) -> list[tuple[int, ...]]:
        """Valid topological DAG orientation u -> v (strictly u < v)."""
        preds: list[list[int]] = [[] for _ in range(self.num_nodes)]
        for u, v in self.edges:
            preds[v].append(u)
        return [tuple(sorted(p)) for p in preds]

    def degrees(self) -> list[int]:
        deg = [0] * self.num_nodes
        for u, v in self.edges:
            deg[u] += 1
            deg[v] += 1
        return deg

    def exact_diameter(self) -> int:
        """Exact unweighted graph diameter via all-pairs BFS (-1 if disconnected)."""
        if self.num_nodes <= 1:
            return 0
        adj = self.adjacency()
        diam = 0
        for src in range(self.num_nodes):
            dist = [-1] * self.num_nodes
            dist[src] = 0
            q = deque([src])
            seen = 1
            while q:
                u = q.popleft()
                du = dist[u]
                if du > diam:
                    diam = du
                for w in adj[u]:
                    if dist[w] == -1:
                        dist[w] = du + 1
                        seen += 1
                        q.append(w)
            if seen != self.num_nodes:
                return -1
        return diam

    def mean_clustering(self) -> float:
        """Exact average local clustering coefficient across all vertices."""
        adj_sets = [set(nbrs) for nbrs in self.adjacency()]
        total = 0.0
        for u in range(self.num_nodes):
            nbrs = list(adj_sets[u])
            k = len(nbrs)
            if k < 2:
                continue
            tri = 0
            for i in range(k):
                ni = nbrs[i]
                si = adj_sets[ni]
                for j in range(i + 1, k):
                    if nbrs[j] in si:
                        tri += 1
            total += (2.0 * tri) / (k * (k - 1))
        return total / max(1, self.num_nodes)

    def hub_concentration_top10(self) -> float:
        """Share of total degree carried by the top 10% (at least 1) highest-degree nodes."""
        degs = sorted(self.degrees(), reverse=True)
        tot = sum(degs)
        if tot == 0:
            return 0.0
        top_k = max(1, (self.num_nodes + 9) // 10)
        return sum(degs[:top_k]) / tot

    def digest(self) -> str:
        h = hashlib.sha256()
        h.update(f"{self.kind}:{self.num_nodes}:{len(self.edges)}:".encode("ascii"))
        for u, v in self.edges:
            h.update(f"{u}-{v},".encode("ascii"))
        return h.hexdigest()[:16]


def generate_apollonian_graph(generations: int) -> GeometricGraph:
    """Generate the exact deterministic 2D Apollonian network at `generations` >= 0.

    Starts at t=0 with triangle (0, 1, 2) (V_0 = 3, E_0 = 3, 1 inner face).
    Each generation subdivides every active triangular face (a, b, c) by adding
    one new vertex w connected to (a, b, c), replacing (a, b, c) with three new
    faces (a, b, w), (b, c, w), (c, a, w).

    Exact mathematical invariants for every t >= 0:
        V_t = (3^t + 5) / 2
        E_t = 3 * V_t - 6   (planar maximal triangulation for t >= 1; V_0=3, E_0=3)
        active faces F_t = 3^t
    """
    if type(generations) is not int or not 0 <= generations <= 8:
        raise GeometricGrowthError("generations must be an integer in [0, 8]")
    edges: set[tuple[int, int]] = {(0, 1), (0, 2), (1, 2)}
    faces: list[tuple[int, int, int]] = [(0, 1, 2)]
    next_v = 3
    for _ in range(generations):
        new_faces: list[tuple[int, int, int]] = []
        for a, b, c in faces:
            w = next_v
            next_v += 1
            for p in (a, b, c):
                u, v = (p, w) if p < w else (w, p)
                edges.add((u, v))
            new_faces.append((a, b, w))
            new_faces.append((b, c, w))
            new_faces.append((c, a, w))
        faces = new_faces

    expected_v = (3**generations + 5) // 2
    expected_e = 3 if generations == 0 else (3 * expected_v - 6)
    if next_v != expected_v or len(edges) != expected_e:
        raise GeometricGrowthError("Apollonian invariant check failed")
    return GeometricGraph(
        kind="apollonian_det",
        num_nodes=next_v,
        edges=tuple(sorted(edges)),
        faces=tuple(faces),
        generations=generations,
    )


def _lcg_next(state: int) -> int:
    return (state * 6364136223846793005 + 1442695040888963407) & ((1 << 64) - 1)


def generate_random_apollonian_graph(target_nodes: int, *, seed: int = 42) -> GeometricGraph:
    """Deterministic seeded Random Apollonian Network (RAN) with exact E = 3V - 6."""
    if type(target_nodes) is not int or target_nodes < 4:
        raise GeometricGrowthError("target_nodes must be an integer >= 4")
    if type(seed) is not int:
        raise GeometricGrowthError("seed must be an integer")
    edges: set[tuple[int, int]] = {(0, 1), (0, 2), (1, 2)}
    faces: list[tuple[int, int, int]] = [(0, 1, 2)]
    rng = seed & ((1 << 64) - 1)
    next_v = 3
    while next_v < target_nodes:
        rng = _lcg_next(rng)
        idx = (rng >> 16) % len(faces)
        a, b, c = faces.pop(idx)
        w = next_v
        next_v += 1
        for p in (a, b, c):
            u, v = (p, w) if p < w else (w, p)
            edges.add((u, v))
        faces.append((a, b, w))
        faces.append((b, c, w))
        faces.append((c, a, w))
    if len(edges) != 3 * target_nodes - 6:
        raise GeometricGrowthError("Random Apollonian edge count invariant failed")
    return GeometricGraph(
        kind="apollonian_rand",
        num_nodes=target_nodes,
        edges=tuple(sorted(edges)),
        faces=tuple(faces),
        generations=target_nodes - 3,
    )


def generate_matched_budget_dag(
    kind: str, num_nodes: int, target_edges: int, *, seed: int = 42
) -> GeometricGraph:
    """Generate a connected matched-edge-budget baseline graph oriented as a valid DAG (u < v).

    Supported kinds:
      - 'expander': deterministic pseudorandom multi-permutation sparse expander
      - 'preferential_attachment': Barabasi-Albert hub-driven attachment (non-planar)
      - 'local_strided': conventional sliding-window + power-of-two strided sparse graph
    """
    if type(num_nodes) is not int or num_nodes < 4:
        raise GeometricGrowthError("num_nodes must be an integer >= 4")
    max_edges = num_nodes * (num_nodes - 1) // 2
    if type(target_edges) is not int or not (num_nodes - 1) <= target_edges <= max_edges:
        raise GeometricGrowthError(
            f"target_edges must be in [{num_nodes - 1}, {max_edges}], got {target_edges}"
        )
    edges: set[tuple[int, int]] = set()
    # Spine ensures every node > 0 has >= 1 predecessor and graph is connected
    for i in range(1, num_nodes):
        edges.add((i - 1, i))

    rng = (seed * 0x9E3779B97F4A7C15 + 17) & ((1 << 64) - 1)

    if kind == "local_strided":
        # Add local window edges then power-of-two dilated strides until exact target_edges
        strides = [2, 3, 4, 8, 16, 32, 64, 5, 6, 7, 12, 24]
        for s in strides:
            for v in range(s, num_nodes):
                if len(edges) >= target_edges:
                    break
                edges.add((v - s, v))
            if len(edges) >= target_edges:
                break
    elif kind == "preferential_attachment":
        deg_bag: list[int] = [0, 1]
        for i in range(2, num_nodes):
            deg_bag.extend([i - 1, i])
        m_per = max(1, (target_edges - len(edges)) // max(1, num_nodes - 3))
        for v in range(2, num_nodes):
            added = 0
            tries = 0
            while added < m_per and len(edges) < target_edges and tries < v * 4:
                rng = _lcg_next(rng)
                cand = deg_bag[(rng >> 16) % len(deg_bag)]
                if cand < v and (cand, v) not in edges:
                    edges.add((cand, v))
                    deg_bag.extend([cand, v])
                    added += 1
                tries += 1
    elif kind == "expander":
        # Union of deterministic seeded random Hamiltonian cycles (multi-permutation expander):
        # preserves near-uniform degree, O(log N) diameter, and Omega(1) cut conductance.
        max_rounds = max(8, (target_edges // num_nodes) * 4 + 4)
        for _ in range(max_rounds):
            if len(edges) >= target_edges:
                break
            perm = list(range(num_nodes))
            for k in range(num_nodes - 1, 0, -1):
                rng = _lcg_next(rng)
                j = (rng >> 16) % (k + 1)
                perm[k], perm[j] = perm[j], perm[k]
            for k in range(num_nodes):
                if len(edges) >= target_edges:
                    break
                a = perm[k]
                b = perm[(k + 1) % num_nodes]
                if a != b:
                    u, v = (a, b) if a < b else (b, a)
                    edges.add((u, v))
    else:
        raise GeometricGrowthError(f"unsupported matched-budget graph kind {kind!r}")

    # Deterministic fill to hit EXACT target_edges without violating u < v
    guard = 0
    while len(edges) < target_edges and guard < target_edges * 20:
        rng = _lcg_next(rng)
        a = (rng >> 16) % num_nodes
        rng = _lcg_next(rng)
        b = (rng >> 16) % num_nodes
        if a != b:
            u, v = (a, b) if a < b else (b, a)
            edges.add((u, v))
        guard += 1
    if len(edges) != target_edges:
        for u in range(num_nodes):
            for v in range(u + 1, num_nodes):
                if len(edges) >= target_edges:
                    break
                edges.add((u, v))

    return GeometricGraph(
        kind=kind,
        num_nodes=num_nodes,
        edges=tuple(sorted(edges)),
        faces=(),
        generations=0,
    )


# --- G1: Exact Ford Circles & Farey / Stern-Brocot Generator ---


@dataclass(frozen=True)
class FordCircle:
    """Exact Ford circle for reduced fraction a/b: center (a/b, 1/(2b^2)), radius 1/(2b^2)."""

    numerator: int
    denominator: int

    def __post_init__(self) -> None:
        if type(self.numerator) is not int or type(self.denominator) is not int:
            raise GeometricGrowthError("FordCircle numerator and denominator must be exact ints")
        if self.denominator <= 0:
            raise GeometricGrowthError("FordCircle denominator must be positive")
        if math.gcd(abs(self.numerator), self.denominator) != 1:
            raise GeometricGrowthError(
                f"{self.numerator}/{self.denominator} is not reduced (gcd != 1)"
            )

    @property
    def fraction(self) -> Fraction:
        return Fraction(self.numerator, self.denominator)

    @property
    def radius(self) -> Fraction:
        return Fraction(1, 2 * self.denominator * self.denominator)

    @property
    def center(self) -> tuple[Fraction, Fraction]:
        return (self.fraction, self.radius)

    def is_tangent(self, other: FordCircle) -> bool:
        return abs(self.numerator * other.denominator - self.denominator * other.numerator) == 1


def generate_farey_ford_sequence(max_denominator: int) -> tuple[FordCircle, ...]:
    """Generate the exact Farey sequence F_N on [0, 1] as tangent FordCircle entries."""
    if type(max_denominator) is not int or not 1 <= max_denominator <= 256:
        raise GeometricGrowthError("max_denominator must be an integer in [1, 256]")
    a, b, c, d = 0, 1, 1, max_denominator
    out = [FordCircle(a, b)]
    while c <= max_denominator:
        k = (max_denominator + b) // d
        a, b, c, d = c, d, k * c - a, k * d - b
        out.append(FordCircle(a, b))
        if a == 1 and b == 1:
            break
    # Verify exact adjacency determinant |ad - bc| == 1 on every adjacent pair
    for left, right in zip(out, out[1:]):
        if not left.is_tangent(right):
            raise GeometricGrowthError("Farey sequence tangency invariant violated")
    return tuple(out)


def stern_brocot_mediant(left: FordCircle, right: FordCircle) -> FordCircle:
    """Insert the exact mediant (a+c)/(b+d) tangent to both Farey neighbors."""
    if not left.is_tangent(right):
        raise GeometricGrowthError("mediant insertion requires tangent Farey neighbors")
    return FordCircle(left.numerator + right.numerator, left.denominator + right.denominator)


# --- G3: Traceable Geometry-Governed Adaptive Growth Objective & Registry ---


@dataclass(frozen=True)
class GrowthEvent:
    """Traceable BCIR architectural transformation event N_t -> N_{t+1}."""

    event_id: str
    parent_graph_digest: str
    new_graph_digest: str
    op_kind: str  # e.g. 'apollonian_face_split', 'net2net_widen', 'rigl_rewire'
    delta_quality: Fraction  # positive = quality improvement (e.g. -delta_val_ce)
    delta_compute: Fraction  # added normalized compute cost
    delta_memory: Fraction  # added normalized memory cost
    delta_numerical: Fraction  # added numerical error under explicit precision contract
    validation_passed: bool
    heldout_test_used_for_selection: bool = False
    degree_proxy_used_as_sensitivity: bool = False


def score_growth_candidate(
    event: GrowthEvent,
    *,
    alpha: Fraction = Fraction(1, 10),
    beta: Fraction = Fraction(1, 10),
    gamma: Fraction = Fraction(1, 2),
) -> tuple[Fraction, bool]:
    """Evaluate BCIR growth objective S(g) = dQ - alpha*dC_comp - beta*dC_mem - gamma*dE_num.

    Refuses:
      - using the final held-out test set to select growth decisions,
      - substituting raw node degree for an actual numerical-contract error delta,
      - accepting a transformation without passing the validation gate or with S(g) <= 0.
    """
    if event.heldout_test_used_for_selection:
        raise GeometricGrowthError("held-out test set must never be used to select growth events")
    if event.degree_proxy_used_as_sensitivity:
        raise GeometricGrowthError("high node degree alone does not prove numerical sensitivity")
    score = (
        event.delta_quality
        - alpha * event.delta_compute
        - beta * event.delta_memory
        - gamma * event.delta_numerical
    )
    accepted = event.validation_passed and (score > 0)
    return score, accepted


# --- G4: Dual-Graph (G_s, G_f), Effective Rank & Exact Vietoris-Rips Persistent Homology ---


@dataclass(frozen=True)
class PersistenceSummary:
    """Exact Vietoris-Rips persistence summary for H_0 (components) and H_1 (1D loops)."""

    num_points: int
    h0_pairs: tuple[tuple[float, float], ...]  # finite (birth, death) pairs
    h1_pairs: tuple[tuple[float, float], ...]  # finite (birth, death) pairs
    h0_total_persistence: float
    h1_total_persistence: float
    h1_max_persistence: float
    h0_entropy: float
    h1_entropy: float


def _persistence_entropy(pairs: Sequence[tuple[float, float]]) -> float:
    lens = [d - b for b, d in pairs if d > b]
    tot = sum(lens)
    if tot <= 0.0:
        return 0.0
    ent = 0.0
    for length in lens:
        p = length / tot
        if p > 0.0:
            ent -= p * math.log(p)
    return ent


def compute_vietoris_rips_persistence(
    dist_matrix: Sequence[Sequence[float]],
    *,
    max_edge_radius: float | None = None,
) -> PersistenceSummary:
    """Exact Vietoris-Rips H_0 (union-find) and H_1 (GF(2) boundary-matrix reduction).

    Pure Python stdlib exact algorithm:
      - H_0: Kruskal union-find over sorted edges gives exact finite 0-dim deaths.
      - H_1: Standard persistence reduction over GF(2) (bitmask columns) on the
        2-skeleton (edges + triangles) gives exact 1-dim cycle births and triangle deaths.
    """
    n = len(dist_matrix)
    if n < 2 or any(len(row) != n for row in dist_matrix):
        raise GeometricGrowthError("dist_matrix must be a square matrix of size >= 2")

    edges: list[tuple[float, int, int]] = []
    for i in range(n):
        for j in range(i + 1, n):
            w = float(dist_matrix[i][j])
            if w < 0.0:
                raise GeometricGrowthError("distances must be nonnegative")
            if max_edge_radius is None or w <= max_edge_radius:
                edges.append((w, i, j))
    edges.sort()

    # Exact H_0 via union-find (all vertices born at t = 0)
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    h0_pairs: list[tuple[float, float]] = []
    edge_idx: dict[tuple[int, int], int] = {}
    cycle_edges: list[tuple[int, float]] = []  # edges that create H_1 cycles

    for idx, (w, u, v) in enumerate(edges):
        edge_idx[(u, v)] = idx
        ru, rv = find(u), find(v)
        if ru != rv:
            if ru < rv:
                parent[rv] = ru
            else:
                parent[ru] = rv
            if w > 0.0:
                h0_pairs.append((0.0, w))
        else:
            cycle_edges.append((idx, w))

    # Build triangles whose 3 edges are present, ordered by max edge weight (filtration time)
    triangles: list[tuple[float, int, int, int]] = []
    for i in range(n):
        for j in range(i + 1, n):
            e_ij = edge_idx.get((i, j))
            if e_ij is None:
                continue
            w_ij = edges[e_ij][0]
            for k in range(j + 1, n):
                e_ik = edge_idx.get((i, k))
                e_jk = edge_idx.get((j, k))
                if e_ik is None or e_jk is None:
                    continue
                w_tri = max(w_ij, edges[e_ik][0], edges[e_jk][0])
                triangles.append((w_tri, e_ij, e_ik, e_jk))
    triangles.sort()

    # Standard GF(2) column reduction on boundary_2 (each triangle column is an int bitmask over edges)
    low_to_col: dict[int, int] = {}
    h1_pairs: list[tuple[float, float]] = []
    for w_tri, e0, e1, e2 in triangles:
        col = (1 << e0) | (1 << e1) | (1 << e2)
        while col != 0:
            pivot = col.bit_length() - 1
            prev = low_to_col.get(pivot)
            if prev is None:
                low_to_col[pivot] = col
                birth = edges[pivot][0]
                if w_tri > birth:
                    h1_pairs.append((birth, w_tri))
                break
            col ^= prev

    h0_tot = sum(d - b for b, d in h0_pairs)
    h1_tot = sum(d - b for b, d in h1_pairs)
    h1_max = max((d - b for b, d in h1_pairs), default=0.0)
    return PersistenceSummary(
        num_points=n,
        h0_pairs=tuple(h0_pairs),
        h1_pairs=tuple(h1_pairs),
        h0_total_persistence=h0_tot,
        h1_total_persistence=h1_tot,
        h1_max_persistence=h1_max,
        h0_entropy=_persistence_entropy(h0_pairs),
        h1_entropy=_persistence_entropy(h1_pairs),
    )


def effective_rank_from_singular_values(singular_values: Sequence[float]) -> float:
    """Roy-Vetterli spectral effective rank exp(H(p)) for singular value spectrum."""
    pos: list[float] = []
    for raw in singular_values:
        val = float(raw)
        if not math.isfinite(val) or val < 0.0:
            raise GeometricGrowthError(
                f"singular values must be finite and non-negative, got {raw!r}"
            )
        if val > 0.0:
            pos.append(val)
    if not pos:
        return 0.0
    s_max = max(pos)
    scaled = [s / s_max for s in pos]
    tot = math.fsum(scaled)
    if tot <= 0.0:
        return 0.0
    terms: list[float] = []
    for s in scaled:
        p = s / tot
        if p > 0.0:
            terms.append(-p * math.log(p))
    return math.exp(math.fsum(terms))


def gromov_delta_hyperbolicity(dist_matrix: Sequence[Sequence[float]]) -> float:
    """Exact 4-point Gromov delta-hyperbolicity normalized by max distance (0 = exact tree)."""
    n = len(dist_matrix)
    if n < 4:
        return 0.0
    max_d = max(float(dist_matrix[i][j]) for i in range(n) for j in range(n))
    if max_d <= 0.0:
        return 0.0
    worst = 0.0
    for a in range(n):
        da = dist_matrix[a]
        for b in range(a + 1, n):
            db = dist_matrix[b]
            dab = da[b]
            for c in range(b + 1, n):
                dc = dist_matrix[c]
                for d in range(c + 1, n):
                    s1 = dab + dc[d]
                    s2 = da[c] + db[d]
                    s3 = da[d] + db[c]
                    if s1 >= s2 and s1 >= s3:
                        gap = s1 - (s2 if s2 >= s3 else s3)
                    elif s2 >= s1 and s2 >= s3:
                        gap = s2 - (s1 if s1 >= s3 else s3)
                    else:
                        gap = s3 - (s1 if s1 >= s2 else s2)
                    if gap > worst:
                        worst = gap
    return (0.5 * worst) / max_d
