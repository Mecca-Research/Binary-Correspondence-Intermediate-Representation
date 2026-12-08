"""Exact geometric growth generators (G1), traceable growth registry (G3),
and Vietoris-Rips persistent homology / hyperbolicity (G4) tests.

Pure Python stdlib (no pytest dependency).
"""

from __future__ import annotations

from contextlib import contextmanager
from fractions import Fraction
import math
import re

from bcir.kbcir.geometric_growth import (
    FordCircle,
    GeometricGrowthError,
    GrowthEvent,
    compute_vietoris_rips_persistence,
    effective_rank_from_singular_values,
    generate_apollonian_graph,
    generate_farey_ford_sequence,
    generate_matched_budget_dag,
    generate_random_apollonian_graph,
    gromov_delta_hyperbolicity,
    score_growth_candidate,
    stern_brocot_mediant,
)


@contextmanager
def _raises(exc_type, match=None):
    try:
        yield
    except exc_type as exc:
        if match is not None and not re.search(match, str(exc)):
            raise AssertionError(f"Expected {match!r} in {str(exc)!r}") from exc
        return
    raise AssertionError(f"Expected {exc_type.__name__} to be raised")


def test_g1_deterministic_apollonian_exact_invariants_through_gen7():
    # Exact V_t = (3^t + 5) / 2, E_t = 3 V_t - 6 (for t >= 1), active faces = 3^t
    for t in range(8):
        g = generate_apollonian_graph(t)
        expected_v = (3**t + 5) // 2
        expected_e = 3 if t == 0 else (3 * expected_v - 6)
        assert g.num_nodes == expected_v
        assert len(g.edges) == expected_e
        assert len(g.faces) == 3**t
        # Valid topological DAG orientation (strictly u < v on every edge)
        assert all(u < v for u, v in g.edges)
        preds = g.dag_predecessors()
        assert len(preds[0]) == 0
        for v in range(1, g.num_nodes):
            assert all(u < v for u in preds[v])

    # Specific values cited in G1: generation 7 -> 1,096 nodes, 3,282 edges
    g7 = generate_apollonian_graph(7)
    assert g7.num_nodes == 1096
    assert len(g7.edges) == 3282

    # Structural metrics on gen 4 (43 nodes, 123 edges): high clustering, small diameter, hub concentration
    g4 = generate_apollonian_graph(4)
    assert g4.num_nodes == 43 and len(g4.edges) == 123
    assert g4.exact_diameter() <= 5
    assert g4.mean_clustering() > 0.75
    assert g4.hub_concentration_top10() > 0.30


def test_g1_random_apollonian_and_matched_budget_dags():
    ran = generate_random_apollonian_graph(43, seed=42)
    assert ran.num_nodes == 43
    assert len(ran.edges) == 3 * 43 - 6 == 123
    assert ran.exact_diameter() > 0

    for kind in ("expander", "preferential_attachment", "local_strided"):
        dg = generate_matched_budget_dag(kind, 43, 123, seed=42)
        assert dg.num_nodes == 43
        assert len(dg.edges) == 123
        assert all(u < v for u, v in dg.edges)
        assert dg.exact_diameter() > 0

    # Expander expansion witness at N=512, E=3*512-6=1530: O(log N) diameter & Omega(1) half-cut conductance
    exp512 = generate_matched_budget_dag("expander", 512, 3 * 512 - 6, seed=42)
    assert len(exp512.edges) == 1530
    assert exp512.exact_diameter() <= 8
    half_cross = sum(1 for u, v in exp512.edges if (u < 256) != (v < 256))
    half_vol = sum(1 for u, v in exp512.edges for x in (u, v) if x < 256)
    assert half_cross >= 400
    assert half_cross / half_vol >= 0.25


def test_g1_ford_circles_and_farey_mediants():
    f5 = generate_farey_ford_sequence(5)
    # F_5 has 11 reduced fractions in [0, 1]
    assert len(f5) == 11
    assert f5[0].fraction == Fraction(0, 1)
    assert f5[-1].fraction == Fraction(1, 1)
    for a, b in zip(f5, f5[1:]):
        assert a.fraction < b.fraction
        assert a.is_tangent(b)

    # Mediant of 1/3 and 1/2 is 2/5 with radius 1/(2*25) = 1/50, tangent to both parents
    c1 = FordCircle(1, 3)
    c2 = FordCircle(1, 2)
    med = stern_brocot_mediant(c1, c2)
    assert med.fraction == Fraction(2, 5)
    assert med.radius == Fraction(1, 50)
    assert med.center == (Fraction(2, 5), Fraction(1, 50))
    assert c1.is_tangent(med) and med.is_tangent(c2)

    with _raises(GeometricGrowthError, match="not reduced"):
        FordCircle(2, 6)
    with _raises(GeometricGrowthError, match="tangent"):
        stern_brocot_mediant(FordCircle(1, 4), FordCircle(1, 2))


def test_g3_growth_objective_registry_and_refusals():
    good = GrowthEvent(
        event_id="ev_001",
        parent_graph_digest="aaa",
        new_graph_digest="bbb",
        op_kind="apollonian_face_split",
        delta_quality=Fraction(1, 10),
        delta_compute=Fraction(1, 20),
        delta_memory=Fraction(1, 20),
        delta_numerical=Fraction(1, 100),
        validation_passed=True,
    )
    score, accepted = score_growth_candidate(good)
    assert score > 0 and accepted is True

    # Fails validation gate -> rejected even with positive score
    unval = GrowthEvent(
        event_id="ev_002",
        parent_graph_digest="aaa",
        new_graph_digest="ccc",
        op_kind="apollonian_face_split",
        delta_quality=Fraction(1, 10),
        delta_compute=Fraction(0),
        delta_memory=Fraction(0),
        delta_numerical=Fraction(0),
        validation_passed=False,
    )
    _, acc_unval = score_growth_candidate(unval)
    assert acc_unval is False

    # Refuses held-out test leakage and degree-as-sensitivity proxy
    with _raises(GeometricGrowthError, match="held-out test"):
        score_growth_candidate(
            GrowthEvent(
                "ev_bad1",
                "a",
                "b",
                "op",
                Fraction(1),
                Fraction(0),
                Fraction(0),
                Fraction(0),
                True,
                heldout_test_used_for_selection=True,
            )
        )
    with _raises(GeometricGrowthError, match="high node degree"):
        score_growth_candidate(
            GrowthEvent(
                "ev_bad2",
                "a",
                "b",
                "op",
                Fraction(1),
                Fraction(0),
                Fraction(0),
                Fraction(0),
                True,
                degree_proxy_used_as_sensitivity=True,
            )
        )


def test_g4_vietoris_rips_persistent_homology_and_hyperbolicity():
    # Regular 12-gon on unit circle: MUST have exactly 1 dominant H_1 loop!
    n = 12
    pts = [(math.cos(2.0 * math.pi * i / n), math.sin(2.0 * math.pi * i / n)) for i in range(n)]
    dist = [
        [math.hypot(pts[i][0] - pts[j][0], pts[i][1] - pts[j][1]) for j in range(n)]
        for i in range(n)
    ]
    ph_circle = compute_vietoris_rips_persistence(dist)
    assert len(ph_circle.h0_pairs) == n - 1
    # Regular 12-gon: side length 2*sin(pi/12) ≈ 0.5176, chord killing loop = sqrt(3) ≈ 1.7321
    assert ph_circle.h1_max_persistence > 1.15

    # Adding a center point fills the 1D cavity (killing H_1 persistence sharply!)
    pts_disk = pts + [(0.0, 0.0)]
    dist_disk = [
        [
            math.hypot(pts_disk[i][0] - pts_disk[j][0], pts_disk[i][1] - pts_disk[j][1])
            for j in range(n + 1)
        ]
        for i in range(n + 1)
    ]
    ph_disk = compute_vietoris_rips_persistence(dist_disk)
    assert ph_disk.h1_max_persistence < 0.6

    # Effective rank: uniform spectrum [1,1,1,1] -> 4.0; rank-1 [1,0,0,0] -> 1.0;
    # extreme magnitudes and dynamic range must not overflow or raise math domain errors.
    assert abs(effective_rank_from_singular_values([1.0, 1.0, 1.0, 1.0]) - 4.0) < 1e-9
    assert abs(effective_rank_from_singular_values([5.0, 0.0, 0.0]) - 1.0) < 1e-9
    assert abs(effective_rank_from_singular_values([1e308, 1e308]) - 2.0) < 1e-9
    assert abs(effective_rank_from_singular_values([1e30, 1e-300]) - 1.0) < 1e-9
    assert effective_rank_from_singular_values([0.0, 0.0]) == 0.0
    with _raises(GeometricGrowthError, match="finite and non-negative"):
        effective_rank_from_singular_values([1.0, -0.5])
    with _raises(GeometricGrowthError, match="finite and non-negative"):
        effective_rank_from_singular_values([1.0, float("inf")])

    # Gromov delta-hyperbolicity: exact star tree = 0.0; unit square > 0.0
    star_d = [
        [0, 1, 1, 1, 1],
        [1, 0, 2, 2, 2],
        [1, 2, 0, 2, 2],
        [1, 2, 2, 0, 2],
        [1, 2, 2, 2, 0],
    ]
    assert gromov_delta_hyperbolicity(star_d) == 0.0
    sq_pts = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]
    sq_d = [[math.hypot(a[0] - b[0], a[1] - b[1]) for b in sq_pts] for a in sq_pts]
    assert gromov_delta_hyperbolicity(sq_d) > 0.25
