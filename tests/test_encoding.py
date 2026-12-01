"""Comprehensive test suite for P8 Z3/SMT encodings (AC1-AC7).

Covers:
- Small-scale hand-crafted SAT/UNSAT correctness aligned with pure-Python brute-force oracle (AC1)
- Real RePlanCheck-inspired anchors + 6 single-constraint UNSAT negatives (AC2)
- Mechanical Deletion-based MUS minimality verification (AC3)
- Deterministic reproducibility across repeated runs (AC5)
- Dedicated SMT-BV bit-width derivation & no-wraparound overflow tests (32/64-bit budget, 64-bit perms, wide signed domains) (AC6)
- Three-variant (BV / INT / QUANT) 100% cross-consistency across SSR, PBR-Uniform, PBR-Coupled, WFR-k, Mode A/B, sig/sub
"""

from __future__ import annotations

import csv
import inspect
import json
from dataclasses import replace

import pytest
import z3

from decidability.cli import CSV_FIELDS, main as cli_main
from decidability.encoding import (
    W_EFF,
    SolveResult,
    VariantType,
    _build_encoded_pbr,
    compute_bitwidths,
    solve,
    solve_pbr,
    solve_ssr,
    solve_wfrk,
    verify_mus_minimality,
    verify_mus_minimality_status,
)
from decidability.model import (
    DEFAULT_LABELS,
    DEFAULT_PERMS,
    BudgetSpec,
    EffectType,
    PlanDAG,
    PolicySpec,
    RecoveryInstance,
    SchemaSpec,
    ToolContract,
    bruteforce_solve_pbr,
    bruteforce_solve_ssr,
    bruteforce_solve_wfrk,
    build_real_anchors,
    generate_instance,
)

ALL_VARIANTS: tuple[VariantType, ...] = ("BV", "INT", "QUANT")


def _simple_schema(
    sig: str,
    req: tuple[str, ...] = ("x",),
    extra: tuple[str, ...] = (),
    num_doms: dict[str, tuple[int, int]] | None = None,
) -> SchemaSpec:
    num_doms = num_doms or {}
    all_f = frozenset(req) | frozenset(extra) | frozenset(num_doms.keys())
    ftypes = {f: ("num" if f in num_doms else "str") for f in all_f}
    return SchemaSpec(
        sig=sig,
        fields=all_f,
        required_fields=frozenset(req),
        field_types=ftypes,
        num_domains=dict(num_doms),
    )


# ---------------------------------------------------------------------------
# 1. Real Anchor Tests (AC2)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("anchor_id", sorted(build_real_anchors().keys()))
def test_real_anchors_all_variants(anchor_id: str) -> None:
    """AC2: QuickRide/QuickRideVerified/MetroHail + 6 negative cases match across BF/BV/INT/QUANT."""
    inst, fsteps, expected_status, expected_mus_hint = build_real_anchors()[anchor_id]
    bf = bruteforce_solve_ssr(inst, fsteps[0])
    assert bf.status == expected_status

    for var in ALL_VARIANTS:
        res = solve_ssr(inst, target_step=fsteps[0], variant=var, verify_mus=True)
        assert res.status == expected_status, f"{anchor_id} failed for {var}: got {res.status}"
        if expected_status == "SAT":
            assert res.witness is not None
            assert res.witness_verified is True
        else:
            assert expected_mus_hint in res.mus, (
                f"{anchor_id} ({var}) expected '{expected_mus_hint}' in MUS {res.mus}"
            )
            assert res.mus_minimality_verified is True


# ---------------------------------------------------------------------------
# 2. Hand-Crafted Semantic Tests: Mode A/B, Structural Subtyping, Coupling
# ---------------------------------------------------------------------------


def test_mode_a_vs_mode_b_clearance_lattice() -> None:
    """Mode A rejects higher clearance within interval; Mode B accepts Denning lattice interval."""
    sch = _simple_schema("s1")
    primary = ToolContract(
        name="p_tool",
        in_schema=sch,
        out_schema=sch,
        clearance=frozenset({"PUBLIC"}),
        permissions=frozenset({"NETWORK"}),
        effect=EffectType.READ_ONLY,
        idempotent=True,
        read_only=True,
        cost=(1,),
    )
    cand = ToolContract(
        name="c_internal",
        in_schema=sch,
        out_schema=sch,
        clearance=frozenset({"PUBLIC", "INTERNAL"}),
        permissions=frozenset({"NETWORK"}),
        effect=EffectType.READ_ONLY,
        idempotent=True,
        read_only=True,
        cost=(1,),
    )
    inst = RecoveryInstance(
        plan=PlanDAG(steps=("v0",)),
        primary_map={"v0": primary},
        catalog=(cand,),
        budget=BudgetSpec(step_budget={"v0": 1}, global_budget=(2,)),
        policy=PolicySpec(
            allow_sub={"v0": True},
            clr_max={"v0": frozenset({"PUBLIC", "INTERNAL", "PII"})},
        ),
        field_universe=("x",),
    )

    assert bruteforce_solve_ssr(inst, "v0", mode="A").status == "UNSAT"
    assert bruteforce_solve_ssr(inst, "v0", mode="B").status == "SAT"
    for var in ALL_VARIANTS:
        r_a = solve_ssr(inst, "v0", variant=var, mode="A", verify_mus=True)
        r_b = solve_ssr(inst, "v0", variant=var, mode="B")
        assert r_a.status == "UNSAT"
        assert "step_v0:clr" in r_a.mus
        assert r_a.mus_minimality_verified is True
        assert r_b.status == "SAT"
        assert r_b.witness_verified is True


def test_mode_b_rejects_over_classification_and_lowering() -> None:
    """Mode B rejects both lowering (missing primary label) and over-classification (exceeds clr_max)."""
    sch = _simple_schema("s1")
    primary = ToolContract(
        name="p_tool",
        in_schema=sch,
        out_schema=sch,
        clearance=frozenset({"PUBLIC", "INTERNAL"}),
        permissions=frozenset({"NETWORK"}),
        effect=EffectType.READ_ONLY,
        idempotent=True,
        read_only=True,
        cost=(1,),
    )
    lowered = ToolContract(
        name="c_lower",
        in_schema=sch,
        out_schema=sch,
        clearance=frozenset({"PUBLIC"}),  # violates non-lowering
        permissions=frozenset({"NETWORK"}),
        effect=EffectType.READ_ONLY,
        idempotent=True,
        read_only=True,
        cost=(1,),
    )
    over = ToolContract(
        name="c_secret",
        in_schema=sch,
        out_schema=sch,
        clearance=frozenset({"PUBLIC", "INTERNAL", "SECRET"}),  # exceeds clr_max
        permissions=frozenset({"NETWORK"}),
        effect=EffectType.READ_ONLY,
        idempotent=True,
        read_only=True,
        cost=(1,),
    )
    inst = RecoveryInstance(
        plan=PlanDAG(steps=("v0",)),
        primary_map={"v0": primary},
        catalog=(lowered, over),
        budget=BudgetSpec(step_budget={"v0": 1}, global_budget=(2,)),
        policy=PolicySpec(
            allow_sub={"v0": True},
            clr_max={"v0": frozenset({"PUBLIC", "INTERNAL", "PII"})},
        ),
        field_universe=("x",),
    )

    assert bruteforce_solve_ssr(inst, "v0", mode="B").status == "UNSAT"
    for var in ALL_VARIANTS:
        res = solve_ssr(inst, "v0", variant=var, mode="B", verify_mus=True)
        assert res.status == "UNSAT"
        assert res.mus == ("step_v0:clr",)
        assert res.mus_minimality_verified is True


def test_structural_subtyping_contravariant_in_covariant_out_signed_intervals() -> None:
    """Open-record subtyping with signed negative intervals: contravariant input, covariant output."""
    p_in = _simple_schema("in_v1", req=("uid", "delta"), num_doms={"delta": (-100, 100)})
    p_out = _simple_schema("out_v1", req=("res", "delta"), num_doms={"delta": (-500, 500)})
    primary = ToolContract(
        name="p0",
        in_schema=p_in,
        out_schema=p_out,
        clearance=frozenset({"PUBLIC"}),
        permissions=frozenset({"NETWORK"}),
        effect=EffectType.READ_ONLY,
        idempotent=True,
        read_only=True,
    )
    # Valid subtype: accepts wider input [-200, 200] with fewer required fields; outputs narrower [-50, 50] + extra field
    c_good = ToolContract(
        name="c_good",
        in_schema=_simple_schema("in_v2", req=("uid",), extra=("delta",), num_doms={"delta": (-200, 200)}),
        out_schema=_simple_schema(
            "out_v2", req=("res", "delta"), extra=("meta",), num_doms={"delta": (-50, 50)}
        ),
        clearance=frozenset({"PUBLIC"}),
        permissions=frozenset({"NETWORK"}),
        effect=EffectType.READ_ONLY,
        idempotent=True,
        read_only=True,
    )
    # Invalid: output interval [-600, 50] violates lower bound -500 (signed comparison check!)
    c_bad_neg = ToolContract(
        name="c_bad_neg",
        in_schema=_simple_schema("in_v1", req=("uid", "delta"), num_doms={"delta": (-100, 100)}),
        out_schema=_simple_schema("out_v1", req=("res", "delta"), num_doms={"delta": (-600, 50)}),
        clearance=frozenset({"PUBLIC"}),
        permissions=frozenset({"NETWORK"}),
        effect=EffectType.READ_ONLY,
        idempotent=True,
        read_only=True,
    )
    fields = ("uid", "delta", "res", "meta")

    inst_good = RecoveryInstance(
        plan=PlanDAG(steps=("v0",)),
        primary_map={"v0": primary},
        catalog=(c_good,),
        budget=BudgetSpec(step_budget={"v0": 1}, global_budget=(2,)),
        policy=PolicySpec(allow_sub={"v0": True}, clr_max={"v0": frozenset({"PUBLIC"})}),
        field_universe=fields,
    )
    inst_bad = RecoveryInstance(
        plan=PlanDAG(steps=("v0",)),
        primary_map={"v0": primary},
        catalog=(c_bad_neg,),
        budget=BudgetSpec(step_budget={"v0": 1}, global_budget=(2,)),
        policy=PolicySpec(allow_sub={"v0": True}, clr_max={"v0": frozenset({"PUBLIC"})}),
        field_universe=fields,
    )

    assert bruteforce_solve_ssr(inst_good, "v0", schema_mode="sub").status == "SAT"
    assert bruteforce_solve_ssr(inst_good, "v0", schema_mode="sig").status == "UNSAT"
    assert bruteforce_solve_ssr(inst_bad, "v0", schema_mode="sub").status == "UNSAT"

    for var in ALL_VARIANTS:
        assert solve_ssr(inst_good, "v0", variant=var, schema_mode="sub").status == "SAT"
        assert solve_ssr(inst_good, "v0", variant=var, schema_mode="sig").status == "UNSAT"
        r_bad = solve_ssr(inst_bad, "v0", variant=var, schema_mode="sub", verify_mus=True)
        assert r_bad.status == "UNSAT"
        assert "step_v0:schema_out" in r_bad.mus
        assert r_bad.mus_minimality_verified is True


def test_pbr_coupled_conflict_and_2d_budget_handcrafted() -> None:
    """Hand-crafted PBR-Coupled: cross-step conflict X + 2D budget Partition boundary."""
    sch = _simple_schema("s_common")
    mk = lambda nm, cost: ToolContract(
        name=nm,
        in_schema=sch,
        out_schema=sch,
        clearance=frozenset({"PUBLIC"}),
        permissions=frozenset({"NETWORK"}),
        effect=EffectType.READ_ONLY,
        idempotent=True,
        read_only=True,
        cost=cost,
    )
    plan = PlanDAG(steps=("v0", "v1"), edges=(("v0", "v1"),))
    primaries = {"v0": mk("p0", (1, 1)), "v1": mk("p1", (1, 1))}
    c0, c1 = mk("c0", (2, 8)), mk("c1", (8, 2))

    # Case 1: B=(10, 10) with conflict (c0, c1): must pick (c0, c0) -> (4, 16) > B or (c1, c1) -> (16, 4) > B => UNSAT!
    inst_unsat = RecoveryInstance(
        plan=plan,
        primary_map=primaries,
        catalog=(c0, c1),
        budget=BudgetSpec(step_budget={"v0": 1, "v1": 1}, global_budget=(10, 10)),
        policy=PolicySpec(
            conflicts=frozenset({("c0", "c1"), ("c1", "c0")}),
            uniq_reuse=False,
            allow_sub={"v0": True, "v1": True},
            clr_max={"v0": frozenset({"PUBLIC"}), "v1": frozenset({"PUBLIC"})},
        ),
        field_universe=("x",),
    )
    # Case 2: Remove conflict => (c0, c1) gives (10, 10) <= (10, 10) => SAT!
    inst_sat = RecoveryInstance(
        plan=plan,
        primary_map=primaries,
        catalog=(c0, c1),
        budget=BudgetSpec(step_budget={"v0": 1, "v1": 1}, global_budget=(10, 10)),
        policy=PolicySpec(
            conflicts=frozenset(),
            uniq_reuse=True,
            allow_sub={"v0": True, "v1": True},
            clr_max={"v0": frozenset({"PUBLIC"}), "v1": frozenset({"PUBLIC"})},
        ),
        field_universe=("x",),
    )

    assert bruteforce_solve_pbr(inst_unsat, ("v0", "v1")).status == "UNSAT"
    assert bruteforce_solve_pbr(inst_sat, ("v0", "v1")).status == "SAT"

    for var in ALL_VARIANTS:
        ru = solve_pbr(inst_unsat, ("v0", "v1"), variant=var, verify_mus=True)
        rs = solve_pbr(inst_sat, ("v0", "v1"), variant=var)
        assert ru.status == "UNSAT"
        assert set(ru.mus) == {"global:budget_dim_0", "global:budget_dim_1", "comp:conflict_v0_v1"}
        assert ru.mus_minimality_verified is True
        assert rs.status == "SAT"
        assert rs.witness_verified is True


def test_pbr_uniq_reuse_hall_marriage_violation() -> None:
    """3 fault steps sharing only 2 catalog tools: SAT without uniq_reuse, UNSAT with uniq_reuse."""
    sch = _simple_schema("s")
    mk = lambda nm: ToolContract(
        name=nm,
        in_schema=sch,
        out_schema=sch,
        clearance=frozenset({"PUBLIC"}),
        permissions=frozenset({"NETWORK"}),
        effect=EffectType.READ_ONLY,
        idempotent=True,
        read_only=True,
    )
    plan = PlanDAG(steps=("v0", "v1", "v2"), edges=(("v0", "v1"), ("v1", "v2")))
    primaries = {v: mk(f"p_{v}") for v in plan.steps}
    cat = (mk("c0"), mk("c1"))
    base_kw = dict(
        plan=plan,
        primary_map=primaries,
        catalog=cat,
        budget=BudgetSpec(step_budget={v: 1 for v in plan.steps}, global_budget=(5,)),
        field_universe=("x",),
    )
    inst_reuse = RecoveryInstance(
        **base_kw,
        policy=PolicySpec(uniq_reuse=False, allow_sub={v: True for v in plan.steps}),
    )
    inst_uniq = RecoveryInstance(
        **base_kw,
        policy=PolicySpec(uniq_reuse=True, allow_sub={v: True for v in plan.steps}),
    )
    assert bruteforce_solve_pbr(inst_reuse, plan.steps).status == "SAT"
    assert bruteforce_solve_pbr(inst_uniq, plan.steps).status == "UNSAT"
    for var in ALL_VARIANTS:
        assert solve_pbr(inst_reuse, plan.steps, variant=var).status == "SAT"
        ru = solve_pbr(inst_uniq, plan.steps, variant=var, verify_mus=True)
        assert ru.status == "UNSAT"
        assert ru.mus_minimality_verified is True
        assert all(lb.startswith("comp:uniq_reuse_") for lb in ru.mus)


def test_dag_cycle_and_downstream_provenance_policy() -> None:
    """Cyclic graph fails global:dag_acyclic; downstream allow_sub=False blocks upstream step."""
    sch = _simple_schema("s")
    mk = lambda nm: ToolContract(
        name=nm,
        in_schema=sch,
        out_schema=sch,
        clearance=frozenset({"PUBLIC"}),
        permissions=frozenset({"NETWORK"}),
        effect=EffectType.READ_ONLY,
        idempotent=True,
        read_only=True,
    )
    cyclic = RecoveryInstance(
        plan=PlanDAG(steps=("v0", "v1"), edges=(("v0", "v1"), ("v1", "v0"))),
        primary_map={"v0": mk("p0"), "v1": mk("p1")},
        catalog=(mk("c0"),),
        budget=BudgetSpec(step_budget={"v0": 1, "v1": 1}, global_budget=(5,)),
        policy=PolicySpec(allow_sub={"v0": True, "v1": True}),
        field_universe=("x",),
    )
    # Acyclic chain v0 -> v1 -> v2 where v2 refuses substitute provenance => v0 not in V_sub
    prov_blocked = RecoveryInstance(
        plan=PlanDAG(steps=("v0", "v1", "v2"), edges=(("v0", "v1"), ("v1", "v2"))),
        primary_map={"v0": mk("p0"), "v1": mk("p1"), "v2": mk("p2")},
        catalog=(mk("c0"),),
        budget=BudgetSpec(step_budget={"v0": 1, "v1": 1, "v2": 1}, global_budget=(5,)),
        policy=PolicySpec(allow_sub={"v0": True, "v1": True, "v2": False}),
        field_universe=("x",),
    )
    assert bruteforce_solve_ssr(cyclic, "v0").status == "UNSAT"
    assert bruteforce_solve_ssr(prov_blocked, "v0").status == "UNSAT"
    for var in ALL_VARIANTS:
        rc = solve_ssr(cyclic, "v0", variant=var, verify_mus=True)
        rp = solve_ssr(prov_blocked, "v0", variant=var, verify_mus=True)
        assert rc.status == "UNSAT" and rc.mus == ("global:dag_acyclic",) and rc.mus_minimality_verified
        assert rp.status == "UNSAT" and rp.mus == ("comp:provenance_v0",) and rp.mus_minimality_verified


# ---------------------------------------------------------------------------
# 3. Three-Variant Cross-Consistency & Brute-Force Alignment (AC1, AC3)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("regime", ["SAT-easy", "SAT-tight", "UNSAT-conflict"])
@pytest.mark.parametrize("mode", ["A", "B"])
def test_cross_variant_ssr_consistency(regime: str, mode: str) -> None:
    """All 3 variants agree 100% with BruteForce on SSR across regimes & clearance modes."""
    inst, fsteps = generate_instance(
        n=15, query="SSR", regime=regime, mode=mode, schema_mode="sub", seed=101  # type: ignore[arg-type]
    )
    bf = bruteforce_solve_ssr(inst, fsteps[0])
    for var in ALL_VARIANTS:
        res = solve_ssr(inst, fsteps[0], variant=var, verify_mus=True)
        assert res.status == bf.status
        if res.status == "SAT":
            assert res.witness_verified is True
        else:
            assert res.mus_minimality_verified is True


@pytest.mark.parametrize("pbr_type", ["uniform", "coupled"])
@pytest.mark.parametrize("regime", ["SAT-easy", "SAT-tight", "UNSAT-conflict"])
def test_cross_variant_pbr_consistency(pbr_type: str, regime: str) -> None:
    """All 3 variants agree 100% with BruteForce on PBR-Uniform and PBR-Coupled."""
    inst, fsteps = generate_instance(
        n=12,
        query="PBR",
        regime=regime,  # type: ignore[arg-type]
        mode="B",
        schema_mode="sub",
        pbr_type=pbr_type,  # type: ignore[arg-type]
        seed=202,
    )
    bf = bruteforce_solve_pbr(inst, fsteps)
    assert bf.status in ("SAT", "UNSAT")
    for var in ALL_VARIANTS:
        res = solve_pbr(inst, fsteps, variant=var, timeout_ms=15_000, verify_mus=(bf.status == "UNSAT"))
        assert res.status == bf.status, f"PBR-{pbr_type} {regime} mismatch for {var}: {res.status} vs BF={bf.status}"
        if res.status == "SAT":
            assert res.witness_verified is True
        else:
            assert res.mus_minimality_verified is True


@pytest.mark.parametrize("regime", ["SAT-easy", "SAT-tight", "UNSAT-conflict"])
def test_cross_variant_wfrk_consistency_and_two_level_mus(regime: str) -> None:
    """WFR-k (k=2): BV, INT (bounded), QUANT (native forall-exists), and BruteForce 100% agree."""
    inst, _ = generate_instance(
        n=10, query="WFRk", regime=regime, mode="B", schema_mode="sub", seed=303, k=2  # type: ignore[arg-type]
    )
    bf = bruteforce_solve_wfrk(inst, k=2)
    assert bf.status in ("SAT", "UNSAT")
    for var in ALL_VARIANTS:
        res = solve_wfrk(inst, k=2, variant=var, timeout_ms=15_000, verify_mus=True)
        assert res.status == bf.status, f"WFRk {regime} mismatch for {var}: {res.status} vs BF={bf.status}"
        if res.status == "UNSAT":
            assert res.counterexample_faults is not None
            assert 1 <= len(res.counterexample_faults) <= 2
            # Counterexample fault set must genuinely be UNSAT under BruteForce
            assert bruteforce_solve_pbr(inst, res.counterexample_faults).status == "UNSAT"
            assert res.mus_minimality_verified is True


def test_wfrk_k0_degenerates_to_dag_for_all_variants() -> None:
    """WFR-0 has only the empty fault set, hence it is equivalent to DAG(G)."""
    inst, _ = generate_instance(n=8, query="WFRk", regime="SAT-easy", seed=710, k=1)
    cyclic = replace(
        inst,
        plan=PlanDAG(steps=inst.plan.steps, edges=((inst.plan.steps[0], inst.plan.steps[1]), (inst.plan.steps[1], inst.plan.steps[0]))),
    )
    assert bruteforce_solve_wfrk(inst, k=0).status == "SAT"
    assert bruteforce_solve_wfrk(cyclic, k=0).status == "UNSAT"
    for var in ALL_VARIANTS:
        assert solve_wfrk(inst, k=0, variant=var).status == "SAT"
        assert solve_wfrk(cyclic, k=0, variant=var).status == "UNSAT"


def test_wfrk_k1_equals_all_single_step_pbr_checks() -> None:
    """The k=1 boundary is SAT exactly when every singleton PBR query is SAT."""
    for regime in ("SAT-easy", "SAT-tight", "UNSAT-conflict"):
        inst, _ = generate_instance(n=8, query="WFRk", regime=regime, seed=711, k=1)  # type: ignore[arg-type]
        singleton_statuses = [
            bruteforce_solve_pbr(inst, (step,)).status for step in inst.plan.steps
        ]
        expected = "SAT" if all(status == "SAT" for status in singleton_statuses) else "UNSAT"
        assert bruteforce_solve_wfrk(inst, k=1).status == expected
        for var in ALL_VARIANTS:
            assert solve_wfrk(inst, k=1, variant=var).status == expected


def test_wfrk_bounded_encoding_matches_bruteforce_on_24_small_instances() -> None:
    """Regression matrix: 3 regimes x 4 seeds x 2 fault orders = 24 exact comparisons."""
    checked = 0
    for regime in ("SAT-easy", "SAT-tight", "UNSAT-conflict"):
        for seed in range(4):
            for k in (1, 2):
                inst, _ = generate_instance(n=8, query="WFRk", regime=regime, seed=800 + seed, k=k)  # type: ignore[arg-type]
                oracle = bruteforce_solve_wfrk(inst, k=k, timeout_ms=10_000)
                encoded = solve_wfrk(
                    inst,
                    k=k,
                    variant="INT",
                    timeout_ms=10_000,
                    compute_mus=False,
                    wfrk_strategy="bounded",
                )
                assert oracle.status in ("SAT", "UNSAT")
                assert encoded.status == oracle.status
                checked += 1
    assert checked >= 20


@pytest.mark.parametrize(
    ("regime", "k", "seed"),
    [
        ("SAT-easy", 1, 901),
        ("SAT-tight", 1, 902),
        ("UNSAT-conflict", 1, 903),
        ("SAT-easy", 2, 904),
        ("SAT-tight", 3, 905),
        ("UNSAT-conflict", 4, 906),
    ],
)
def test_wfrk_native_auf_lia_exists_forall_matches_oracle_and_bounded(
    regime: str, k: int, seed: int
) -> None:
    """Six AUFLIA checks validate the exists-F/forall-assignment counterexample encoding."""
    inst, _ = generate_instance(n=8, query="WFRk", regime=regime, seed=seed, k=k)  # type: ignore[arg-type]
    oracle = bruteforce_solve_wfrk(inst, k=k, timeout_ms=10_000)
    native = solve_wfrk(
        inst,
        k=k,
        variant="QUANT",
        timeout_ms=10_000,
        compute_mus=False,
        wfrk_strategy="native",
    )
    bounded = solve_wfrk(
        inst,
        k=k,
        variant="QUANT",
        timeout_ms=10_000,
        compute_mus=False,
        wfrk_strategy="bounded",
    )
    assert oracle.status in ("SAT", "UNSAT")
    assert native.status == bounded.status == oracle.status
    if native.status == "UNSAT":
        assert native.counterexample_faults is not None
        assert bruteforce_solve_pbr(inst, native.counterexample_faults).status == "UNSAT"


def test_wfrk_rejects_negative_k() -> None:
    inst, _ = generate_instance(n=8, query="WFRk", regime="SAT-easy", seed=999, k=1)
    with pytest.raises(ValueError, match="k >= 0"):
        bruteforce_solve_wfrk(inst, k=-1)
    for var in ALL_VARIANTS:
        with pytest.raises(ValueError, match="k >= 0"):
            solve_wfrk(inst, k=-1, variant=var)


# ---------------------------------------------------------------------------
# 4. Bit-Width & No-Wraparound Overflow Dedicated Tests (AC6)
# ---------------------------------------------------------------------------


def test_bv_budget_no_32bit_wraparound() -> None:
    """AC6: 3-step cost sum exceeding 2^32 must NOT wrap around in SMT-BV to falsely pass budget."""
    sch = _simple_schema("s")
    big_cost = (1 << 31) + 100  # 2_147_483_748; 3 * big_cost = 6_442_451_244 > 2^32 (wraps mod 2^32 to 2_147_483_948)
    tight_unsat_budget = (1 << 31) + 500  # 2_147_484_148 > wrapped_sum (2_147_483_948), so naive 32-bit BV would say SAT!
    exact_sat_budget = 3 * big_cost

    mk = lambda nm, c: ToolContract(
        name=nm,
        in_schema=sch,
        out_schema=sch,
        clearance=frozenset({"PUBLIC"}),
        permissions=frozenset({"NETWORK"}),
        effect=EffectType.READ_ONLY,
        idempotent=True,
        read_only=True,
        cost=(c,),
    )
    plan = PlanDAG(steps=("v0", "v1", "v2"))
    primaries = {v: mk(f"p_{v}", 1) for v in plan.steps}
    cat = (mk("c_big", big_cost),)

    inst_unsat = RecoveryInstance(
        plan=plan,
        primary_map=primaries,
        catalog=cat,
        budget=BudgetSpec(step_budget={v: 1 for v in plan.steps}, global_budget=(tight_unsat_budget,)),
        policy=PolicySpec(allow_sub={v: True for v in plan.steps}),
        field_universe=("x",),
    )
    inst_sat = RecoveryInstance(
        plan=plan,
        primary_map=primaries,
        catalog=cat,
        budget=BudgetSpec(step_budget={v: 1 for v in plan.steps}, global_budget=(exact_sat_budget,)),
        policy=PolicySpec(allow_sub={v: True for v in plan.steps}),
        field_universe=("x",),
    )

    bw = compute_bitwidths(inst_unsat)
    assert bw.w_budget >= 33, f"Expected W_B >= 33 to avoid 32-bit wraparound, got {bw.w_budget}"

    assert bruteforce_solve_pbr(inst_unsat, plan.steps).status == "UNSAT"
    assert bruteforce_solve_pbr(inst_sat, plan.steps).status == "SAT"
    for var in ALL_VARIANTS:
        ru = solve_pbr(inst_unsat, plan.steps, variant=var, verify_mus=True)
        rs = solve_pbr(inst_sat, plan.steps, variant=var)
        assert ru.status == "UNSAT", f"Wraparound bug in {var}!"
        assert ru.mus == ("global:budget_dim_0",)
        assert ru.mus_minimality_verified is True
        assert rs.status == "SAT"
        assert rs.witness_verified is True


def test_bv_budget_no_64bit_wraparound() -> None:
    """AC6: 4-step cost sum exceeding 2^64 must NOT wrap around in SMT-BV."""
    sch = _simple_schema("s")
    huge_cost = (1 << 63) + 7
    unsat_budget = (1 << 63) + 1000
    sat_budget = 4 * huge_cost
    mk = lambda nm, c: ToolContract(
        name=nm,
        in_schema=sch,
        out_schema=sch,
        clearance=frozenset({"PUBLIC"}),
        permissions=frozenset({"NETWORK"}),
        effect=EffectType.READ_ONLY,
        idempotent=True,
        read_only=True,
        cost=(c,),
    )
    plan = PlanDAG(steps=("v0", "v1", "v2", "v3"))
    primaries = {v: mk(f"p_{v}", 1) for v in plan.steps}
    cat = (mk("c_huge", huge_cost),)

    inst_unsat = RecoveryInstance(
        plan=plan,
        primary_map=primaries,
        catalog=cat,
        budget=BudgetSpec(step_budget={v: 1 for v in plan.steps}, global_budget=(unsat_budget,)),
        policy=PolicySpec(allow_sub={v: True for v in plan.steps}),
        field_universe=("x",),
    )
    inst_sat = RecoveryInstance(
        plan=plan,
        primary_map=primaries,
        catalog=cat,
        budget=BudgetSpec(step_budget={v: 1 for v in plan.steps}, global_budget=(sat_budget,)),
        policy=PolicySpec(allow_sub={v: True for v in plan.steps}),
        field_universe=("x",),
    )

    bw = compute_bitwidths(inst_unsat)
    assert bw.w_budget >= 66
    for var in ("BV", "INT"):
        assert solve_pbr(inst_unsat, plan.steps, variant=var).status == "UNSAT"
        assert solve_pbr(inst_sat, plan.steps, variant=var).status == "SAT"


def test_bv_wide_64bit_permissions_and_16bit_labels() -> None:
    """AC6: Wide |P|=64 and m_L=16 MSB bits are accurately checked without truncation."""
    perms_64 = tuple(f"P_{i}" for i in range(64))
    labels_16 = tuple(f"L_{i}" for i in range(16))
    sch = _simple_schema("s")

    primary = ToolContract(
        name="p0",
        in_schema=sch,
        out_schema=sch,
        clearance=frozenset({"L_0", "L_14"}),
        permissions=frozenset({"P_0", "P_31", "P_62"}),
        effect=EffectType.READ_ONLY,
        idempotent=True,
        read_only=True,
    )
    # Escalates only bit 63 (MSB of 64-bit permission vector)
    c_bad_msb_perm = ToolContract(
        name="c_msb_perm",
        in_schema=sch,
        out_schema=sch,
        clearance=frozenset({"L_0", "L_14", "L_15"}),
        permissions=frozenset({"P_0", "P_63"}),
        effect=EffectType.READ_ONLY,
        idempotent=True,
        read_only=True,
    )
    # Valid subset perm & valid Denning interval including MSB label L_15
    c_good = ToolContract(
        name="c_good",
        in_schema=sch,
        out_schema=sch,
        clearance=frozenset({"L_0", "L_14", "L_15"}),
        permissions=frozenset({"P_0", "P_62"}),
        effect=EffectType.READ_ONLY,
        idempotent=True,
        read_only=True,
    )

    def mk_inst(cat: tuple[ToolContract, ...]) -> RecoveryInstance:
        return RecoveryInstance(
            plan=PlanDAG(steps=("v0",)),
            primary_map={"v0": primary},
            catalog=cat,
            budget=BudgetSpec(step_budget={"v0": 1}, global_budget=(2,)),
            policy=PolicySpec(
                allow_sub={"v0": True},
                clr_max={"v0": frozenset({"L_0", "L_14", "L_15"})},
            ),
            perm_universe=perms_64,
            label_universe=labels_16,
            field_universe=("x",),
            clearance_mode="B",
        )

    inst_bad = mk_inst((c_bad_msb_perm,))
    inst_good = mk_inst((c_bad_msb_perm, c_good))
    bw = compute_bitwidths(inst_good)
    assert bw.w_perm == 64 and bw.w_label == 16

    for var in ALL_VARIANTS:
        rb = solve_ssr(inst_bad, "v0", variant=var, verify_mus=True)
        rg = solve_ssr(inst_good, "v0", variant=var)
        assert rb.status == "UNSAT" and rb.mus == ("step_v0:perm",) and rb.mus_minimality_verified
        assert rg.status == "SAT" and rg.witness == {"v0": "c_good"} and rg.witness_verified


def test_bv_signed_numeric_interval_beyond_32bit() -> None:
    """AC6: Signed numeric intervals beyond [-2^31, 2^31-1] derive W_dom >= 42 without sign flip."""
    big = 1 << 40
    p_in = _simple_schema("in1", req=("val",), num_doms={"val": (-big, big)})
    p_out = _simple_schema("out1", req=("val",), num_doms={"val": (-big, big)})
    primary = ToolContract(
        name="p0",
        in_schema=p_in,
        out_schema=p_out,
        clearance=frozenset({"PUBLIC"}),
        permissions=frozenset({"NETWORK"}),
        effect=EffectType.READ_ONLY,
        idempotent=True,
        read_only=True,
    )
    c_overflow_out = ToolContract(
        name="c_over",
        in_schema=p_in,
        out_schema=_simple_schema("out2", req=("val",), num_doms={"val": (-big - 1, big)}),
        clearance=frozenset({"PUBLIC"}),
        permissions=frozenset({"NETWORK"}),
        effect=EffectType.READ_ONLY,
        idempotent=True,
        read_only=True,
    )
    inst = RecoveryInstance(
        plan=PlanDAG(steps=("v0",)),
        primary_map={"v0": primary},
        catalog=(c_overflow_out,),
        budget=BudgetSpec(step_budget={"v0": 1}, global_budget=(2,)),
        policy=PolicySpec(allow_sub={"v0": True}, clr_max={"v0": frozenset({"PUBLIC"})}),
        field_universe=("val",),
    )
    bw = compute_bitwidths(inst)
    assert bw.w_dom >= 42
    for var in ALL_VARIANTS:
        res = solve_ssr(inst, "v0", variant=var, verify_mus=True)
        assert res.status == "UNSAT" and res.mus == ("step_v0:schema_out",) and res.mus_minimality_verified


# ---------------------------------------------------------------------------
# 5. Determinism (AC5), JSON Round-Trip, and CLI Integration
# ---------------------------------------------------------------------------


def test_deterministic_reproducibility_ac5() -> None:
    """AC5: Repeated runs with fixed seed return identical verdict, witness, and MUS."""
    inst_sat, f_sat = generate_instance(n=20, query="PBR", regime="SAT-tight", pbr_type="coupled", seed=77)
    inst_unsat, f_unsat = generate_instance(n=20, query="PBR", regime="UNSAT-conflict", pbr_type="coupled", seed=77)

    for var in ALL_VARIANTS:
        r1 = solve_pbr(inst_sat, f_sat, variant=var)
        r2 = solve_pbr(inst_sat, f_sat, variant=var)
        assert r1.status == r2.status == "SAT"
        assert r1.witness == r2.witness

        u1 = solve_pbr(inst_unsat, f_unsat, variant=var)
        u2 = solve_pbr(inst_unsat, f_unsat, variant=var)
        assert u1.status == u2.status == "UNSAT"
        assert u1.mus == u2.mus
        assert verify_mus_minimality(inst_unsat, f_unsat, u1.mus, variant=var)


def test_json_roundtrip_and_cli_solve(capsys: pytest.CaptureFixture[str]) -> None:
    """Verify instance serialization round-trip and `p8 solve --json` CLI execution."""
    inst, fsteps = generate_instance(n=10, query="PBR", regime="SAT-tight", pbr_type="coupled", seed=99)
    restored = RecoveryInstance.from_dict(json.loads(json.dumps(inst.to_dict())))
    assert restored == inst
    assert solve(restored, query="PBR", variant="BV", fault_steps=fsteps).status == "SAT"

    rc = cli_main(["solve", "--query", "SSR", "--variant", "BV", "--n", "10", "--mode", "B", "--json"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["query"] == "SSR"
    assert payload["variant"] == "BV"
    assert payload["status"] == "SAT"
    assert payload["witness_verified"] is True


def test_large_generator_is_seeded_and_preserves_regimes() -> None:
    """The n=1000 generator is deterministic and keeps the requested distribution semantics."""
    expected = {
        "SAT-easy": "SAT",
        "SAT-tight": "SAT",
        "UNSAT-conflict": "UNSAT",
    }
    for regime, status in expected.items():
        first, first_steps = generate_instance(
            n=1000, query="SSR", regime=regime, mode="B", seed=2028  # type: ignore[arg-type]
        )
        second, second_steps = generate_instance(
            n=1000, query="SSR", regime=regime, mode="B", seed=2028  # type: ignore[arg-type]
        )
        assert len(first.catalog) == len(second.catalog) == 1000
        assert first_steps == second_steps
        assert first.to_dict() == second.to_dict()
        assert bruteforce_solve_ssr(first, first_steps[0]).status == status


def test_bench_timeout_rows_modes_and_n1000_pbr_skip(
    tmp_path: pytest.TempPathFactory,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Mocked TIMEOUT results retain perf_small columns and each requested mode."""
    out_path = tmp_path / "perf.csv"
    report_path = tmp_path / "report.md"

    def fake_solve(*args: object, **kwargs: object) -> SolveResult:
        return SolveResult(
            query=kwargs["query"],  # type: ignore[arg-type]
            variant=kwargs["variant"],  # type: ignore[arg-type]
            status="TIMEOUT",
            encode_ms=1.0,
            solve_ms=2.0,
            total_ms=3.0,
            timed_out=True,
        )

    monkeypatch.setattr("decidability.cli.solve", fake_solve)
    rc = cli_main(
        [
            "bench",
            "--n-list", "1000",
            "--queries", "SSR,PBR",
            "--variants", "BV",
            "--regimes", "SAT-easy",
            "--modes", "A,B",
            "--timeout", "1",
            "--out", str(out_path),
            "--report", str(report_path),
        ]
    )
    assert rc == 0
    with out_path.open(newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        rows = list(reader)
        assert tuple(reader.fieldnames or ()) == CSV_FIELDS
    assert len(rows) == 2
    assert {row["mode"] for row in rows} == {"A", "B"}
    assert all(row["status"] == "TIMEOUT" and row["timeout"] == "True" for row in rows)
    report = report_path.read_text(encoding="utf-8")
    assert "超时总数" in report and "`2/2`" in report
    assert "n=1000" in report and "未运行" in report
    assert "Skipping PBR at n=1000" in capsys.readouterr().out


def test_cli_bench_wfrk_accepts_multiple_k_values_and_records_them(tmp_path: pytest.TempPathFactory) -> None:
    """One bench command can build the requested k=1,2,3,4 WFR matrix."""
    out_path = tmp_path / "wfrk.csv"
    report_path = tmp_path / "wfrk.md"
    rc = cli_main(
        [
            "bench",
            "--n-list", "8",
            "--queries", "WFRk",
            "--k", "1,2,3,4",
            "--variants", "INT",
            "--regimes", "SAT-easy",
            "--seeds", "17",
            "--timeout-ms", "10000",
            "--out", str(out_path),
            "--report", str(report_path),
        ]
    )
    assert rc == 0
    with out_path.open(newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 4
    assert {int(row["k"]) for row in rows} == {1, 2, 3, 4}
    assert all(row["query"] == "WFRk" and row["bf_status"] == row["status"] for row in rows)
    report = report_path.read_text(encoding="utf-8")
    assert "与暴力枚举对照一致率" in report
    assert "4/4" in report


# ---------------------------------------------------------------------------
# 6. Draft v1.1 Open-Record Structural Subtyping Tests (F_tau2 <= F_tau1)
# ---------------------------------------------------------------------------


def _mk_single_step_instance(
    primary_in: SchemaSpec,
    primary_out: SchemaSpec,
    cand_in: SchemaSpec,
    cand_out: SchemaSpec,
    fields: tuple[str, ...],
    *,
    mode: str = "B",
    schema_mode: str = "sub",
    primary_clr: frozenset[str] = frozenset({"PUBLIC"}),
    cand_clr: frozenset[str] = frozenset({"PUBLIC"}),
    clr_max: frozenset[str] = frozenset({"PUBLIC", "INTERNAL"}),
) -> RecoveryInstance:
    primary = ToolContract(
        name="primary_v0",
        in_schema=primary_in,
        out_schema=primary_out,
        clearance=primary_clr,
        permissions=frozenset({"NETWORK"}),
        effect=EffectType.READ_ONLY,
        idempotent=True,
        read_only=True,
    )
    cand = ToolContract(
        name="cand_v0",
        in_schema=cand_in,
        out_schema=cand_out,
        clearance=cand_clr,
        permissions=frozenset({"NETWORK"}),
        effect=EffectType.READ_ONLY,
        idempotent=True,
        read_only=True,
    )
    return RecoveryInstance(
        plan=PlanDAG(steps=("v0",)),
        primary_map={"v0": primary},
        catalog=(cand,),
        budget=BudgetSpec(step_budget={"v0": 1}, global_budget=(2,)),
        policy=PolicySpec(allow_sub={"v0": True}, clr_max={"v0": clr_max}),
        field_universe=fields,
        schema_mode=schema_mode,  # type: ignore[arg-type]
        clearance_mode=mode,  # type: ignore[arg-type]
    )


def test_v11_open_record_width_subtyping_accepts_extra_out_and_narrower_in() -> None:
    """v1.1 Def. 1: F_in(c') <= F_in(t) (contravariant) and F_out(t) <= F_out(c') (covariant) => SAT."""
    p_in = _simple_schema("in_p", req=("uid",), extra=("opt_hint",), num_doms={"amount": (10, 100)})
    c_in = _simple_schema("in_c", req=("uid",), num_doms={"amount": (0, 200)})  # drops opt_hint => F_in(c) subset F_in(p)
    p_out = _simple_schema("out_p", req=("id",), extra=("opt_tag",), num_doms={"score": (0, 100)})
    c_out = _simple_schema(
        "out_c", req=("id",), extra=("opt_tag", "extra_meta"), num_doms={"score": (10, 90)}
    )  # covers opt_tag + adds extra_meta => F_out(p) subset F_out(c)
    fields = ("uid", "opt_hint", "amount", "id", "opt_tag", "score", "extra_meta")

    for clr_mode in ("A", "B"):
        inst = _mk_single_step_instance(
            p_in,
            p_out,
            c_in,
            c_out,
            fields,
            mode=clr_mode,
            cand_clr=frozenset({"PUBLIC"}) if clr_mode == "A" else frozenset({"PUBLIC", "INTERNAL"}),
        )
        assert bruteforce_solve_ssr(inst, "v0", mode=clr_mode, schema_mode="sub").status == "SAT"  # type: ignore[arg-type]
        for var in ALL_VARIANTS:
            res = solve_ssr(inst, "v0", variant=var, mode=clr_mode, schema_mode="sub")  # type: ignore[arg-type]
            assert res.status == "SAT"
            assert res.witness == {"v0": "cand_v0"}
            assert res.witness_verified is True


def test_v11_open_record_rejects_missing_declared_optional_output_field() -> None:
    """v1.1 golden update: omitting a declared optional output field violates F_out(t) <= F_out(c')."""
    p_in = _simple_schema("in_v1", req=("uid",))
    # Primary output declares optional numeric field opt_score in [0, 100]
    p_out = _simple_schema("out_v1", req=("id",), num_doms={"opt_score": (0, 100)})
    # Candidate output omits opt_score completely (v1 falsely accepted; v1.1 MUST reject!)
    c_out = _simple_schema("out_v1", req=("id",))
    fields = ("uid", "id", "opt_score")

    assert not c_out.is_subtype_of(p_out)
    inst = _mk_single_step_instance(p_in, p_out, p_in, c_out, fields)
    assert bruteforce_solve_ssr(inst, "v0", schema_mode="sub").status == "UNSAT"
    for var in ALL_VARIANTS:
        res = solve_ssr(inst, "v0", variant=var, schema_mode="sub", verify_mus=True)
        assert res.status == "UNSAT", f"{var} failed to enforce F_out(t) <= F_out(c')"
        assert res.mus == ("step_v0:schema_out",)
        assert res.mus_minimality_verified is True


def test_v11_open_record_rejects_undeclared_optional_input_field() -> None:
    """v1.1 golden update: candidate declaring an extra optional input field violates F_in(c') <= F_in(t)."""
    # Primary input only declares uid
    p_in = _simple_schema("in_v1", req=("uid",))
    # Candidate input adds optional constrained field opt_limit (v1 falsely accepted; v1.1 MUST reject!)
    c_in = _simple_schema("in_v1", req=("uid",), num_doms={"opt_limit": (0, 10)})
    p_out = _simple_schema("out_v1", req=("id",))
    fields = ("uid", "opt_limit", "id")

    assert not p_in.is_subtype_of(c_in)
    inst = _mk_single_step_instance(p_in, p_out, c_in, p_out, fields)
    assert bruteforce_solve_ssr(inst, "v0", schema_mode="sub").status == "UNSAT"
    for var in ALL_VARIANTS:
        res = solve_ssr(inst, "v0", variant=var, schema_mode="sub", verify_mus=True)
        assert res.status == "UNSAT", f"{var} failed to enforce F_in(c') <= F_in(t)"
        assert res.mus == ("step_v0:schema_in",)
        assert res.mus_minimality_verified is True


def test_v11_subtyping_preorder_transitivity_and_antisymmetry() -> None:
    """v1.1 Def. 1 order axioms: reflexivity, transitivity (fixing v1 counterexample), and 4-tuple antisymmetry."""
    # v1 transitivity counterexample: A = {x, y:[0,10]}, B = {x}, C = {x, y:[20,30]}
    sch_a = _simple_schema("sig_a", req=("x",), num_doms={"y": (0, 10)})
    sch_b = _simple_schema("sig_b", req=("x",))
    sch_c = _simple_schema("sig_c", req=("x",), num_doms={"y": (20, 30)})
    assert sch_a.is_subtype_of(sch_a)  # reflexive
    assert sch_a.is_subtype_of(sch_b)  # width subtyping: {x} <= {x, y}
    assert not sch_b.is_subtype_of(sch_c)  # v1.1 blocks B <= C because {x, y} not <= {x}
    assert not sch_a.is_subtype_of(sch_c)  # disjoint numeric intervals

    # Genuine transitive chain: narrow <= mid <= wide
    s_narrow = _simple_schema("s1", req=("x", "y"), extra=("z",), num_doms={"y": (20, 30)})
    s_mid = _simple_schema("s2", req=("x",), num_doms={"y": (10, 40)})
    s_wide = _simple_schema("s3", req=("x",))
    assert s_narrow.is_subtype_of(s_mid)
    assert s_mid.is_subtype_of(s_wide)
    assert s_narrow.is_subtype_of(s_wide)

    # Preorder on 5-tuple (different sig, identical 4-tuple => mutual subtypes)
    s_dup = _simple_schema("s1_renamed", req=("x", "y"), extra=("z",), num_doms={"y": (20, 30)})
    assert s_narrow.is_subtype_of(s_dup) and s_dup.is_subtype_of(s_narrow)

    # Empty schema is top supertype; non-empty is subtype of empty, not vice versa
    s_empty = SchemaSpec(sig="empty")
    assert s_wide.is_subtype_of(s_empty)
    assert not s_empty.is_subtype_of(s_wide)
    inst_top = _mk_single_step_instance(s_wide, s_empty, s_empty, s_wide, ("x",))
    assert bruteforce_solve_ssr(inst_top, "v0", schema_mode="sub").status == "SAT"
    for var in ALL_VARIANTS:
        assert solve_ssr(inst_top, "v0", variant=var, schema_mode="sub").status == "SAT"


def test_v11_numeric_interval_boundaries_in_and_out() -> None:
    """Numeric interval inclusion: exact boundaries, optional numeric fields, and signed violations."""
    p_in = _simple_schema("in_p", req=("uid",), num_doms={"qty": (-50, 50)})
    p_out = _simple_schema("out_p", req=("id",), num_doms={"temp": (-200, 200)})
    fields = ("uid", "qty", "id", "temp")

    # 1. Exact boundary match => SAT
    c_exact_in = _simple_schema("in_c", req=("uid",), num_doms={"qty": (-50, 50)})
    c_exact_out = _simple_schema("out_c", req=("id",), num_doms={"temp": (-200, 200)})
    inst_exact = _mk_single_step_instance(p_in, p_out, c_exact_in, c_exact_out, fields)
    assert bruteforce_solve_ssr(inst_exact, "v0", schema_mode="sub").status == "SAT"
    for var in ALL_VARIANTS:
        assert solve_ssr(inst_exact, "v0", variant=var, schema_mode="sub").status == "SAT"

    # 2. Input contravariance violation: cand lower bound -49 > primary -50 (even on optional qty!) => UNSAT schema_in
    c_narrow_in = _simple_schema("in_c", req=("uid",), num_doms={"qty": (-49, 100)})
    inst_bad_in = _mk_single_step_instance(p_in, p_out, c_narrow_in, c_exact_out, fields)
    assert bruteforce_solve_ssr(inst_bad_in, "v0", schema_mode="sub").status == "UNSAT"
    for var in ALL_VARIANTS:
        res = solve_ssr(inst_bad_in, "v0", variant=var, schema_mode="sub", verify_mus=True)
        assert res.status == "UNSAT"
        assert res.mus == ("step_v0:schema_in",)
        assert res.mus_minimality_verified is True

    # 3. Output covariance violation: cand upper bound 201 > primary 200 (on optional temp!) => UNSAT schema_out
    c_wide_out = _simple_schema("out_c", req=("id",), num_doms={"temp": (-100, 201)})
    inst_bad_out = _mk_single_step_instance(p_in, p_out, c_exact_in, c_wide_out, fields)
    assert bruteforce_solve_ssr(inst_bad_out, "v0", schema_mode="sub").status == "UNSAT"
    for var in ALL_VARIANTS:
        res = solve_ssr(inst_bad_out, "v0", variant=var, schema_mode="sub", verify_mus=True)
        assert res.status == "UNSAT"
        assert res.mus == ("step_v0:schema_out",)
        assert res.mus_minimality_verified is True


def test_v11_depth_field_type_mismatch_rejected() -> None:
    """Depth type equality: matching declared field set with mismatched base type fails schema_in/out."""
    p_in = SchemaSpec(
        sig="in_p",
        fields=frozenset({"uid", "flag"}),
        required_fields=frozenset({"uid"}),
        field_types={"uid": "str", "flag": "bool"},
    )
    c_in_bad_ty = SchemaSpec(
        sig="in_c",
        fields=frozenset({"uid", "flag"}),
        required_fields=frozenset({"uid"}),
        field_types={"uid": "str", "flag": "str"},  # bool != str on optional field
    )
    p_out = SchemaSpec(
        sig="out_p",
        fields=frozenset({"id", "state"}),
        required_fields=frozenset({"id"}),
        field_types={"id": "str", "state": "enum"},
    )
    c_out_bad_ty = SchemaSpec(
        sig="out_c",
        fields=frozenset({"id", "state"}),
        required_fields=frozenset({"id"}),
        field_types={"id": "str", "state": "str"},  # enum != str on optional field
    )
    fields = ("uid", "flag", "id", "state")

    inst_in = _mk_single_step_instance(p_in, p_out, c_in_bad_ty, p_out, fields)
    inst_out = _mk_single_step_instance(p_in, p_out, p_in, c_out_bad_ty, fields)
    assert bruteforce_solve_ssr(inst_in, "v0", schema_mode="sub").status == "UNSAT"
    assert bruteforce_solve_ssr(inst_out, "v0", schema_mode="sub").status == "UNSAT"
    for var in ALL_VARIANTS:
        r_in = solve_ssr(inst_in, "v0", variant=var, schema_mode="sub", verify_mus=True)
        r_out = solve_ssr(inst_out, "v0", variant=var, schema_mode="sub", verify_mus=True)
        assert r_in.status == "UNSAT" and r_in.mus == ("step_v0:schema_in",) and r_in.mus_minimality_verified
        assert r_out.status == "UNSAT" and r_out.mus == ("step_v0:schema_out",) and r_out.mus_minimality_verified


def test_v11_sig_vs_sub_mode_consistency_and_divergence() -> None:
    """Verify exact agreement when identical and clean divergence between sig and sub across BF/BV/INT/QUANT."""
    p_in = _simple_schema("sig_in_1", req=("uid",), extra=("opt_a",), num_doms={"amt": (10, 50)})
    p_out = _simple_schema("sig_out_1", req=("id",), extra=("opt_b",), num_doms={"amt": (10, 50)})
    fields = ("uid", "opt_a", "amt", "id", "opt_b", "extra_c")

    # Case 1: Identical sig & identical structure => SAT in both sig and sub
    inst_same = _mk_single_step_instance(p_in, p_out, p_in, p_out, fields)
    # Case 2: Same sig, but candidate output drops optional opt_b => SAT in sig, UNSAT in sub
    c_out_missing_opt = _simple_schema("sig_out_1", req=("id",), num_doms={"amt": (10, 50)})
    inst_sig_only = _mk_single_step_instance(p_in, p_out, p_in, c_out_missing_opt, fields)
    # Case 3: Different sig, but valid v1.1 structural subtype => UNSAT in sig, SAT in sub
    c_in_sub = _simple_schema("sig_in_2", req=("uid",), num_doms={"amt": (0, 100)})
    c_out_sub = _simple_schema("sig_out_2", req=("id",), extra=("opt_b", "extra_c"), num_doms={"amt": (20, 40)})
    inst_sub_only = _mk_single_step_instance(p_in, p_out, c_in_sub, c_out_sub, fields)

    cases = [
        (inst_same, "SAT", "SAT"),
        (inst_sig_only, "SAT", "UNSAT"),
        (inst_sub_only, "UNSAT", "SAT"),
    ]
    for inst, exp_sig, exp_sub in cases:
        assert bruteforce_solve_ssr(inst, "v0", schema_mode="sig").status == exp_sig
        assert bruteforce_solve_ssr(inst, "v0", schema_mode="sub").status == exp_sub
        for var in ALL_VARIANTS:
            r_sig = solve_ssr(inst, "v0", variant=var, schema_mode="sig", verify_mus=(exp_sig == "UNSAT"))
            r_sub = solve_ssr(inst, "v0", variant=var, schema_mode="sub", verify_mus=(exp_sub == "UNSAT"))
            assert r_sig.status == exp_sig
            assert r_sub.status == exp_sub
            if exp_sig == "UNSAT":
                assert r_sig.mus_minimality_verified is True
            if exp_sub == "UNSAT":
                assert r_sub.mus_minimality_verified is True


def test_v11_all_mode_isolation_gadget_and_auto_field_universe() -> None:
    """Draft v1.1 Lemma 2: disjoint exclusive fields isolate steps across all 4 (sig/sub x A/B) modes,
    even when custom field names are omitted from instance.field_universe."""
    sch0 = SchemaSpec(
        sig="iso_v0",
        fields=frozenset({"f_v0"}),
        required_fields=frozenset({"f_v0"}),
        field_types={"f_v0": "bool"},
    )
    sch1 = SchemaSpec(
        sig="iso_v1",
        fields=frozenset({"f_v1"}),
        required_fields=frozenset({"f_v1"}),
        field_types={"f_v1": "bool"},
    )
    mk = lambda nm, sch: ToolContract(
        name=nm,
        in_schema=sch,
        out_schema=sch,
        clearance=frozenset(),
        permissions=frozenset(),
        effect=EffectType.READ_ONLY,
        idempotent=True,
        read_only=True,
    )
    # Intentionally keep default field_universe (which lacks f_v0, f_v1) to verify auto-extension soundness
    inst_sat = RecoveryInstance(
        plan=PlanDAG(steps=("v0", "v1")),
        primary_map={"v0": mk("p0", sch0), "v1": mk("p1", sch1)},
        catalog=(mk("c0", sch0), mk("c1", sch1)),
        budget=BudgetSpec(step_budget={"v0": 1, "v1": 1}, global_budget=(2,)),
        policy=PolicySpec(
            allow_sub={"v0": True, "v1": True},
            clr_max={"v0": frozenset(), "v1": frozenset()},
        ),
    )
    # With conflict (c0, c1), isolation forces v0->c0 and v1->c1 so PBR MUST be UNSAT in all 4 modes!
    inst_unsat = RecoveryInstance(
        plan=PlanDAG(steps=("v0", "v1")),
        primary_map={"v0": mk("p0", sch0), "v1": mk("p1", sch1)},
        catalog=(mk("c0", sch0), mk("c1", sch1)),
        budget=BudgetSpec(step_budget={"v0": 1, "v1": 1}, global_budget=(2,)),
        policy=PolicySpec(
            conflicts=frozenset({("c0", "c1"), ("c1", "c0")}),
            allow_sub={"v0": True, "v1": True},
            clr_max={"v0": frozenset(), "v1": frozenset()},
        ),
    )

    for sm in ("sig", "sub"):
        for cm in ("A", "B"):
            assert bruteforce_solve_pbr(inst_sat, ("v0", "v1"), mode=cm, schema_mode=sm).status == "SAT"  # type: ignore[arg-type]
            assert bruteforce_solve_pbr(inst_unsat, ("v0", "v1"), mode=cm, schema_mode=sm).status == "UNSAT"  # type: ignore[arg-type]
            for var in ALL_VARIANTS:
                rs = solve_pbr(inst_sat, ("v0", "v1"), variant=var, mode=cm, schema_mode=sm)  # type: ignore[arg-type]
                ru = solve_pbr(inst_unsat, ("v0", "v1"), variant=var, mode=cm, schema_mode=sm, verify_mus=True)  # type: ignore[arg-type]
                assert rs.status == "SAT" and rs.witness == {"v0": "c0", "v1": "c1"} and rs.witness_verified
                assert ru.status == "UNSAT" and "comp:conflict_v0_v1" in ru.mus and ru.mus_minimality_verified


# ---------------------------------------------------------------------------
# 7. Draft v1.2 Alignment Tests (Residuals #4-#7: C-Schema Guard, V3 Guards,
#    Empty Boundaries, C-IdemRO + eff(c) Linkage, AC3 MUS Timeout Classification)
# ---------------------------------------------------------------------------


def test_v12_c_schema_undefined_field_intersection_guard_rejects_and_ignores_undeclared() -> None:
    """v1.2 Residual #4: C-Schema (sub) compares types/domains strictly on F_sub & F_sup
    and never accesses undeclared fields or stale metadata outside fields."""
    # Case 1: Candidate input declares an undeclared field 'ghost_num' absent from primary input
    p_in = SchemaSpec(
        sig="in_p",
        fields=frozenset({"uid"}),
        required_fields=frozenset({"uid"}),
        # Stale metadata outside declared `fields` must be strictly ignored
        field_types={"uid": "str", "ghost_num": "str"},
        num_domains={"ghost_num": (999, 999)},
    )
    c_in_extra = SchemaSpec(
        sig="in_c",
        fields=frozenset({"uid", "ghost_num"}),
        required_fields=frozenset({"uid"}),
        field_types={"uid": "str", "ghost_num": "num"},
        num_domains={"ghost_num": (0, 100)},
    )
    p_out = _simple_schema("out_p", req=("id",), num_doms={"score": (0, 100)})
    # Case 2: Candidate output adds extra declared numeric field 'bonus' NOT in primary output (valid open-record!)
    c_out_extra_valid = _simple_schema(
        "out_c", req=("id",), num_doms={"score": (10, 90), "bonus": (-50, 50)}
    )
    # Case 3: Candidate output omits declared primary numeric field 'score' (must be rejected!)
    c_out_missing = _simple_schema("out_c_miss", req=("id",))
    fields = ("uid", "ghost_num", "id", "score", "bonus")

    assert not p_in.is_subtype_of(c_in_extra)
    assert c_out_extra_valid.is_subtype_of(p_out)
    assert not c_out_missing.is_subtype_of(p_out)

    inst_bad_in = _mk_single_step_instance(p_in, p_out, c_in_extra, c_out_extra_valid, fields)
    inst_bad_out = _mk_single_step_instance(p_in, p_out, p_in, c_out_missing, fields)
    inst_valid = _mk_single_step_instance(p_in, p_out, p_in, c_out_extra_valid, fields)

    assert bruteforce_solve_ssr(inst_bad_in, "v0", schema_mode="sub").status == "UNSAT"
    assert bruteforce_solve_ssr(inst_bad_out, "v0", schema_mode="sub").status == "UNSAT"
    assert bruteforce_solve_ssr(inst_valid, "v0", schema_mode="sub").status == "SAT"

    for var in ALL_VARIANTS:
        r_in = solve_ssr(inst_bad_in, "v0", variant=var, schema_mode="sub", verify_mus=True)
        r_out = solve_ssr(inst_bad_out, "v0", variant=var, schema_mode="sub", verify_mus=True)
        r_ok = solve_ssr(inst_valid, "v0", variant=var, schema_mode="sub")
        assert r_in.status == "UNSAT" and r_in.mus == ("step_v0:schema_in",)
        assert r_in.mus_status == "MUS-verified" and r_in.mus_minimality_verified is True
        assert r_out.status == "UNSAT" and r_out.mus == ("step_v0:schema_out",)
        assert r_out.mus_status == "MUS-verified" and r_out.mus_minimality_verified is True
        assert r_ok.status == "SAT" and r_ok.witness_verified is True


def test_v12_c_schema_dual_num_guard_mixed_num_and_non_num_common_field() -> None:
    """v1.2 Residual #4/#5: Dual-NUM guard prevents accessing num_domains when only one side
    declares a shared field as 'num' while the other declares it as 'str'."""
    p_in = SchemaSpec(
        sig="in_p",
        fields=frozenset({"uid", "metric"}),
        required_fields=frozenset({"uid"}),
        field_types={"uid": "str", "metric": "num"},
        num_domains={"metric": (0, 100)},
    )
    c_in_str = SchemaSpec(
        sig="in_c",
        fields=frozenset({"uid", "metric"}),
        required_fields=frozenset({"uid"}),
        field_types={"uid": "str", "metric": "str"},
    )
    p_out = SchemaSpec(
        sig="out_p",
        fields=frozenset({"id", "code"}),
        required_fields=frozenset({"id"}),
        field_types={"id": "str", "code": "str"},
    )
    c_out_num = SchemaSpec(
        sig="out_c",
        fields=frozenset({"id", "code"}),
        required_fields=frozenset({"id"}),
        field_types={"id": "str", "code": "num"},
        num_domains={"code": (1, 10)},
    )
    fields = ("uid", "metric", "id", "code")

    inst_in = _mk_single_step_instance(p_in, p_out, c_in_str, p_out, fields)
    inst_out = _mk_single_step_instance(p_in, p_out, p_in, c_out_num, fields)

    assert bruteforce_solve_ssr(inst_in, "v0", schema_mode="sub").status == "UNSAT"
    assert bruteforce_solve_ssr(inst_out, "v0", schema_mode="sub").status == "UNSAT"
    for var in ALL_VARIANTS:
        r_in = solve_ssr(inst_in, "v0", variant=var, schema_mode="sub", verify_mus=True)
        r_out = solve_ssr(inst_out, "v0", variant=var, schema_mode="sub", verify_mus=True)
        assert r_in.status == "UNSAT" and r_in.mus == ("step_v0:schema_in",) and r_in.mus_minimality_verified
        assert r_out.status == "UNSAT" and r_out.mus == ("step_v0:schema_out",) and r_out.mus_minimality_verified


def test_v12_v3_auflia_finite_range_guards_and_empty_universes() -> None:
    """v1.2 Residual #5: V3 (AUFLIA) encodes finite integer guards on forall p/l/f, HasIn/HasOut,
    InCat, Eff, and handles degenerate empty universes |P|=m_L=|F|=0 cleanly across all 3 variants."""
    sch_empty = SchemaSpec(sig="empty_sig")
    primary = ToolContract(
        name="p0",
        in_schema=sch_empty,
        out_schema=sch_empty,
        clearance=frozenset(),
        permissions=frozenset(),
        effect=EffectType.READ_ONLY,
        idempotent=True,
        read_only=True,
    )
    cand = ToolContract(
        name="c0",
        in_schema=sch_empty,
        out_schema=sch_empty,
        clearance=frozenset(),
        permissions=frozenset(),
        effect=EffectType.READ_ONLY,
        idempotent=True,
        read_only=True,
    )
    inst_empty_univ = RecoveryInstance(
        plan=PlanDAG(steps=("v0",)),
        primary_map={"v0": primary},
        catalog=(cand,),
        budget=BudgetSpec(step_budget={"v0": 1}, global_budget=(1,)),
        policy=PolicySpec(allow_sub={"v0": True}, clr_max={"v0": frozenset()}),
        perm_universe=(),
        label_universe=(),
        field_universe=(),
    )
    bw = compute_bitwidths(inst_empty_univ)
    assert bw.w_perm == 1 and bw.w_label == 1 and bw.w_field == 1 and bw.w_eff == W_EFF == 3

    for cm in ("A", "B"):
        assert bruteforce_solve_ssr(inst_empty_univ, "v0", mode=cm, schema_mode="sub").status == "SAT"  # type: ignore[arg-type]
        for var in ALL_VARIANTS:
            res = solve_ssr(inst_empty_univ, "v0", variant=var, mode=cm, schema_mode="sub")  # type: ignore[arg-type]
            assert res.status == "SAT" and res.witness == {"v0": "c0"} and res.witness_verified

    # Verify V3 SMT2 contains explicit InCat, Eff, HasInField, HasOutField, and finite range guards
    enc_q = _build_encoded_pbr(inst_empty_univ, ("v0",), variant="QUANT", mode="B", schema_mode="sub")
    smt_text = enc_q.solver.sexpr()
    for sym in ("InCat", "Eff", "HasInField", "HasOutField", "HasPerm", "HasClr", "HasClrMax"):
        assert sym in smt_text, f"Expected symbol '{sym}' in V3 AUFLIA encoding"


def test_v12_v3_auflia_out_of_range_predicates_cannot_falsify_sat() -> None:
    """v1.2 Residual #5 / Prop. 1: Adversarial out-of-range interpretations (p<0, p>=|P|, l<0, f>=|F|)
    cannot falsify a SAT V3 (AUFLIA) instance because all quantifiers carry finite range guards."""
    sch = _simple_schema("s1", req=("uid",), num_doms={"amount": (10, 50)})
    inst = _mk_single_step_instance(sch, sch, sch, sch, ("uid", "amount"))
    enc = _build_encoded_pbr(inst, ("v0",), variant="QUANT", mode="B", schema_mode="sub")

    I = z3.IntSort(ctx=enc.ctx)
    B = z3.BoolSort(ctx=enc.ctx)
    has_perm = z3.Function("HasPerm", I, I, B)
    has_clr = z3.Function("HasClr", I, I, B)
    has_clrmax = z3.Function("HasClrMax", I, I, B)
    has_in = z3.Function("HasInField", I, I, B)
    has_out = z3.Function("HasOutField", I, I, B)
    ty_in = z3.Function("InFieldType", I, I, I)

    # Inject adversarial out-of-range predicate values on cand=0 and primary=1
    n_p = len(inst.perm_universe)
    n_l = len(inst.label_universe)
    n_f = 2
    enc.solver.add(has_perm(z3.IntVal(0, ctx=enc.ctx), z3.IntVal(-1, ctx=enc.ctx)) == z3.BoolVal(True, ctx=enc.ctx))
    enc.solver.add(has_perm(z3.IntVal(1, ctx=enc.ctx), z3.IntVal(-1, ctx=enc.ctx)) == z3.BoolVal(False, ctx=enc.ctx))
    enc.solver.add(has_perm(z3.IntVal(0, ctx=enc.ctx), z3.IntVal(n_p, ctx=enc.ctx)) == z3.BoolVal(True, ctx=enc.ctx))
    enc.solver.add(has_perm(z3.IntVal(1, ctx=enc.ctx), z3.IntVal(n_p, ctx=enc.ctx)) == z3.BoolVal(False, ctx=enc.ctx))
    enc.solver.add(has_clr(z3.IntVal(0, ctx=enc.ctx), z3.IntVal(n_l + 5, ctx=enc.ctx)) == z3.BoolVal(True, ctx=enc.ctx))
    enc.solver.add(has_clrmax(z3.IntVal(0, ctx=enc.ctx), z3.IntVal(n_l + 5, ctx=enc.ctx)) == z3.BoolVal(False, ctx=enc.ctx))
    enc.solver.add(has_in(z3.IntVal(0, ctx=enc.ctx), z3.IntVal(n_f + 3, ctx=enc.ctx)) == z3.BoolVal(True, ctx=enc.ctx))
    enc.solver.add(has_in(z3.IntVal(1, ctx=enc.ctx), z3.IntVal(n_f + 3, ctx=enc.ctx)) == z3.BoolVal(False, ctx=enc.ctx))
    enc.solver.add(has_out(z3.IntVal(1, ctx=enc.ctx), z3.IntVal(-2, ctx=enc.ctx)) == z3.BoolVal(True, ctx=enc.ctx))
    enc.solver.add(has_out(z3.IntVal(0, ctx=enc.ctx), z3.IntVal(-2, ctx=enc.ctx)) == z3.BoolVal(False, ctx=enc.ctx))
    enc.solver.add(ty_in(z3.IntVal(0, ctx=enc.ctx), z3.IntVal(99, ctx=enc.ctx)) == z3.IntVal(999, ctx=enc.ctx))

    all_lits = [enc.track_lits[k] for k in sorted(enc.track_lits.keys())]
    assert enc.solver.check(*all_lits) == z3.sat


def test_v12_empty_fault_set_and_empty_catalog_boundary() -> None:
    """v1.2 Residual #5 / §3.1 & §4.3: global:empty_catalog is asserted ONLY when F != empty and R == empty.
    When F == empty and R == empty, PBR is SAT iff DAG(G) holds."""
    sch = _simple_schema("s")
    primary = ToolContract(
        name="p0",
        in_schema=sch,
        out_schema=sch,
        clearance=frozenset({"PUBLIC"}),
        permissions=frozenset({"NETWORK"}),
        effect=EffectType.READ_ONLY,
        idempotent=True,
        read_only=True,
    )
    inst_dag_empty_cat = RecoveryInstance(
        plan=PlanDAG(steps=("v0",)),
        primary_map={"v0": primary},
        catalog=(),
        budget=BudgetSpec(step_budget={"v0": 1}, global_budget=(0,)),
        policy=PolicySpec(allow_sub={"v0": True}),
        field_universe=("x",),
    )
    inst_cyclic_empty_cat = RecoveryInstance(
        plan=PlanDAG(steps=("v0", "v1"), edges=(("v0", "v1"), ("v1", "v0"))),
        primary_map={"v0": primary, "v1": primary},
        catalog=(),
        budget=BudgetSpec(step_budget={"v0": 1, "v1": 1}, global_budget=(0,)),
        policy=PolicySpec(allow_sub={"v0": True, "v1": True}),
        field_universe=("x",),
    )

    assert bruteforce_solve_pbr(inst_dag_empty_cat, ()).status == "SAT"
    assert bruteforce_solve_pbr(inst_cyclic_empty_cat, ()).status == "UNSAT"
    assert bruteforce_solve_pbr(inst_dag_empty_cat, ("v0",)).status == "UNSAT"

    for var in ALL_VARIANTS:
        # F == empty, R == empty, DAG == True => SAT, no global:empty_catalog lit
        enc_empty_f = _build_encoded_pbr(inst_dag_empty_cat, (), variant=var)
        assert "global:empty_catalog" not in enc_empty_f.track_lits
        r_sat = solve_pbr(inst_dag_empty_cat, (), variant=var)
        assert r_sat.status == "SAT" and r_sat.witness == {} and r_sat.witness_verified is True

        # F == empty, R == empty, DAG == False => UNSAT on dag_acyclic only
        r_cyc = solve_pbr(inst_cyclic_empty_cat, (), variant=var, verify_mus=True)
        assert r_cyc.status == "UNSAT" and r_cyc.mus == ("global:dag_acyclic",)
        assert r_cyc.mus_status == "MUS-verified" and r_cyc.mus_minimality_verified is True

        # F != empty, R == empty, DAG == True => UNSAT on global:empty_catalog
        r_cat = solve_pbr(inst_dag_empty_cat, ("v0",), variant=var, verify_mus=True)
        assert r_cat.status == "UNSAT" and r_cat.mus == ("global:empty_catalog",)
        assert r_cat.mus_status == "MUS-verified" and r_cat.mus_minimality_verified is True


@pytest.mark.parametrize(
    "drifted_effect,drifted_ro,drifted_idem",
    [
        (EffectType.FINANCIAL, False, True),
        (EffectType.NON_IDEMPOTENT_WRITE, False, True),
        (EffectType.EXTERNAL_NOTIFY, False, True),
        (EffectType.IDEMPOTENT_WRITE, True, False),
        (EffectType.FINANCIAL, True, False),
    ],
)
def test_v12_eff_drift_detected_by_all_solvers(
    drifted_effect: EffectType, drifted_ro: bool, drifted_idem: bool
) -> None:
    """v1.2 Residual #6: C-IdemRO linked with eff(c) (W_eff=3) detects eff/ro/idem config drift."""
    sch = _simple_schema("s")
    primary = ToolContract(
        name="p0",
        in_schema=sch,
        out_schema=sch,
        clearance=frozenset({"PUBLIC"}),
        permissions=frozenset({"NETWORK"}),
        effect=EffectType.READ_ONLY,
        idempotent=True,
        read_only=True,
    )
    drifted = ToolContract(
        name="c_drifted",
        in_schema=sch,
        out_schema=sch,
        clearance=frozenset({"PUBLIC"}),
        permissions=frozenset({"NETWORK"}),
        effect=drifted_effect,
        idempotent=drifted_idem,
        read_only=drifted_ro,
    )
    assert not drifted.is_effect_consistent()
    assert not drifted.satisfies_idem_ro()

    inst = RecoveryInstance(
        plan=PlanDAG(steps=("v0",)),
        primary_map={"v0": primary},
        catalog=(drifted,),
        budget=BudgetSpec(step_budget={"v0": 1}, global_budget=(2,)),
        policy=PolicySpec(allow_sub={"v0": True}, clr_max={"v0": frozenset({"PUBLIC"})}),
        field_universe=("x",),
    )
    assert compute_bitwidths(inst).w_eff == 3
    assert bruteforce_solve_ssr(inst, "v0").status == "UNSAT"
    for var in ALL_VARIANTS:
        res = solve_ssr(inst, "v0", variant=var, verify_mus=True)
        assert res.status == "UNSAT", f"{var} failed to reject drifted ({drifted_effect}, ro={drifted_ro}, idem={drifted_idem})"
        assert res.mus == ("step_v0:idem_ro",)
        assert res.mus_status == "MUS-verified"
        assert res.mus_minimality_verified is True


def test_v12_eff_linkage_accepts_valid_and_filters_drifted_in_mixed_catalog() -> None:
    """v1.2 Residual #6: Mixed catalog rejects drifted FINANCIAL tool and selects valid IDEMPOTENT_WRITE."""
    sch = _simple_schema("s")
    primary = ToolContract(
        name="p0",
        in_schema=sch,
        out_schema=sch,
        clearance=frozenset({"PUBLIC"}),
        permissions=frozenset({"NETWORK"}),
        effect=EffectType.READ_ONLY,
        idempotent=True,
        read_only=True,
    )
    c_drifted_cheap = ToolContract(
        name="c_fin_drifted",
        in_schema=sch,
        out_schema=sch,
        clearance=frozenset({"PUBLIC"}),
        permissions=frozenset({"NETWORK"}),
        effect=EffectType.FINANCIAL,
        idempotent=True,  # drifted!
        read_only=False,
        cost=(1,),
    )
    c_valid_iw = ToolContract(
        name="c_valid_iw",
        in_schema=sch,
        out_schema=sch,
        clearance=frozenset({"PUBLIC"}),
        permissions=frozenset({"NETWORK"}),
        effect=EffectType.IDEMPOTENT_WRITE,
        idempotent=True,
        read_only=False,
        cost=(2,),
    )
    inst = RecoveryInstance(
        plan=PlanDAG(steps=("v0",)),
        primary_map={"v0": primary},
        catalog=(c_drifted_cheap, c_valid_iw),
        budget=BudgetSpec(step_budget={"v0": 1}, global_budget=(2,)),
        policy=PolicySpec(allow_sub={"v0": True}, clr_max={"v0": frozenset({"PUBLIC"})}),
        field_universe=("x",),
    )
    assert bruteforce_solve_ssr(inst, "v0").witness == {"v0": "c_valid_iw"}
    for var in ALL_VARIANTS:
        res = solve_ssr(inst, "v0", variant=var)
        assert res.status == "SAT"
        assert res.witness == {"v0": "c_valid_iw"}
        assert res.witness_verified is True
        assert res.bitwidths is not None and res.bitwidths.w_eff == 3


def test_v12_mus_verifier_default_timeout_30000ms_and_nonminimal_failed_status() -> None:
    """v1.2 Residual #7: verify_mus_minimality(_status) defaults to 30,000 ms and separates
    MUS-verified from MUS-failed on non-minimal supersets."""
    assert inspect.signature(verify_mus_minimality).parameters["timeout_ms"].default == 30_000
    assert inspect.signature(verify_mus_minimality_status).parameters["timeout_ms"].default == 30_000

    inst, fsteps, _, _ = build_real_anchors()["neg_perm"]
    for var in ALL_VARIANTS:
        res = solve_ssr(inst, fsteps[0], variant=var, verify_mus=True)
        assert res.status == "UNSAT"
        assert res.mus == ("step_s_quote:perm",)
        assert res.mus_status == "MUS-verified"
        assert res.mus_minimality_verified is True
        assert verify_mus_minimality_status(inst, fsteps, res.mus, variant=var) == "MUS-verified"

        # Adding a redundant constraint yields a non-minimal superset => MUS-failed
        non_minimal = ("step_s_quote:perm", "step_s_quote:clr")
        assert verify_mus_minimality_status(inst, fsteps, non_minimal, variant=var) == "MUS-failed"
        assert verify_mus_minimality(inst, fsteps, non_minimal, variant=var) is False


def test_v12_mus_timeout_classification_distinguishes_timeout_approx(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """v1.2 Residual #7: Timeout (z3.unknown) during AC3 verification or Deletion MUS extraction
    classifies output as MUS-timeout-approx rather than mislabeling as MUS-failed/False."""
    inst, fsteps, _, _ = build_real_anchors()["neg_perm"]

    # 1. Verifier hits z3.unknown => verify_mus_minimality_status returns MUS-timeout-approx
    orig_check = z3.Solver.check

    def unknown_on_subset(self: z3.Solver, *assumptions: object) -> z3.CheckSatResult:
        if len(assumptions) == 0:
            return z3.unknown
        return orig_check(self, *assumptions)

    monkeypatch.setattr(z3.Solver, "check", unknown_on_subset)
    assert verify_mus_minimality_status(inst, fsteps, ("step_s_quote:perm",), variant="BV") == "MUS-timeout-approx"
    monkeypatch.undo()

    # 2. solve_pbr(..., verify_mus=True) propagates MUS-timeout-approx with mus_minimality_verified=None
    monkeypatch.setattr(
        "decidability.encoding.verify_mus_minimality_status",
        lambda *a, **kw: "MUS-timeout-approx",
    )
    res_v_to = solve_ssr(inst, fsteps[0], variant="BV", verify_mus=True)
    assert res_v_to.status == "UNSAT"
    assert res_v_to.mus_status == "MUS-timeout-approx"
    assert res_v_to.mus_minimality_verified is None
    monkeypatch.undo()

    # 3. Deletion extraction hits z3.unknown => conservatively retains labels & marks MUS-timeout-approx
    call_count = {"n": 0}

    def unknown_during_deletion(self: z3.Solver, *assumptions: object) -> z3.CheckSatResult:
        call_count["n"] += 1
        if call_count["n"] == 1:
            return orig_check(self, *assumptions)
        return z3.unknown

    monkeypatch.setattr(z3.Solver, "check", unknown_during_deletion)
    res_del_to = solve_ssr(inst, fsteps[0], variant="BV", compute_mus=True, verify_mus=False)
    assert res_del_to.status == "UNSAT"
    assert res_del_to.mus_status == "MUS-timeout-approx"
    assert "step_s_quote:perm" in res_del_to.mus


def test_v12_wfrk_eff_drift_rejected_across_all_variants() -> None:
    """v1.2 Residual #6: WFR-k (bounded BV/INT and native QUANT) rejects eff/idem drift in catalog."""
    sch = _simple_schema("s")
    mk_p = lambda nm: ToolContract(
        name=nm,
        in_schema=sch,
        out_schema=sch,
        clearance=frozenset({"PUBLIC"}),
        permissions=frozenset({"NETWORK"}),
        effect=EffectType.READ_ONLY,
        idempotent=True,
        read_only=True,
    )
    c_drifted = ToolContract(
        name="c_fin_bad",
        in_schema=sch,
        out_schema=sch,
        clearance=frozenset({"PUBLIC"}),
        permissions=frozenset({"NETWORK"}),
        effect=EffectType.FINANCIAL,
        idempotent=True,  # drifted!
        read_only=False,
    )
    inst = RecoveryInstance(
        plan=PlanDAG(steps=("v0", "v1"), edges=(("v0", "v1"),)),
        primary_map={"v0": mk_p("p0"), "v1": mk_p("p1")},
        catalog=(c_drifted,),
        budget=BudgetSpec(step_budget={"v0": 1, "v1": 1}, global_budget=(5,)),
        policy=PolicySpec(allow_sub={"v0": True, "v1": True}, clr_max={"v0": frozenset({"PUBLIC"}), "v1": frozenset({"PUBLIC"})}),
        field_universe=("x",),
    )
    assert bruteforce_solve_wfrk(inst, k=2).status == "UNSAT"
    for var in ALL_VARIANTS:
        res = solve_wfrk(inst, k=2, variant=var, verify_mus=True)
        assert res.status == "UNSAT"
        assert res.counterexample_faults is not None and len(res.counterexample_faults) == 1
        assert res.mus_status == "MUS-verified" and res.mus_minimality_verified is True
        assert any(lb.endswith(":idem_ro") for lb in res.mus)
