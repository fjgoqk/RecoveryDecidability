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
import json

import pytest

from decidability.cli import CSV_FIELDS, main as cli_main
from decidability.encoding import (
    SolveResult,
    VariantType,
    compute_bitwidths,
    solve,
    solve_pbr,
    solve_ssr,
    solve_wfrk,
    verify_mus_minimality,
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
