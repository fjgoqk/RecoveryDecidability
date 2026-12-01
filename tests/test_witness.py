"""Dedicated test suite for P8 WFR-k witness verification (`src/decidability/witness.py`).

Covers:
- Hand-crafted small WFR-k examples (k=1 recoverable & unrecoverable, k=2 coupled)
- Consistency with pure-Python brute-force oracle across >= 20 instances and all 3 variants (BV/INT/QUANT)
- Rejection of malformed, incomplete, oversized (|F| > k), over-budget, primary-reusing,
  contract-violating, conflict-violating, and cyclic-DAG witnesses (>= 5 distinct negative tests)
- CLI `p8 bench` WFRk integration asserting `witness_ok` column and 100% SAT witness pass rate
"""

from __future__ import annotations

import csv
from dataclasses import replace

import pytest

from decidability.cli import CSV_FIELDS, main as cli_main
from decidability.encoding import VariantType, solve_wfrk
from decidability.model import (
    BudgetSpec,
    EffectType,
    PlanDAG,
    PolicySpec,
    RecoveryInstance,
    SchemaSpec,
    ToolContract,
    bruteforce_solve_wfrk,
    generate_instance,
)
from decidability.witness import (
    verify_wfrk,
    verify_wfrk_counterexample,
    verify_wfrk_counterexample_detailed,
    verify_wfrk_detailed,
)

ALL_VARIANTS: tuple[VariantType, ...] = ("BV", "INT", "QUANT")


def _schema(sig: str = "s1") -> SchemaSpec:
    return SchemaSpec(
        sig=sig,
        fields=frozenset({"x"}),
        required_fields=frozenset({"x"}),
        field_types={"x": "str"},
    )


def _tool(
    name: str,
    *,
    cost: tuple[int, ...] = (1,),
    perms: frozenset[str] = frozenset({"NETWORK"}),
    clr: frozenset[str] = frozenset({"PUBLIC"}),
    effect: EffectType = EffectType.READ_ONLY,
    idempotent: bool = True,
    read_only: bool = True,
    sig: str = "s1",
) -> ToolContract:
    sch = _schema(sig)
    return ToolContract(
        name=name,
        in_schema=sch,
        out_schema=sch,
        clearance=clr,
        permissions=perms,
        effect=effect,
        idempotent=idempotent,
        read_only=read_only,
        cost=cost,
    )


def _make_two_step_instance(
    *,
    catalog: tuple[ToolContract, ...],
    global_budget: tuple[int, ...] = (5,),
    conflicts: frozenset[tuple[str, str]] = frozenset(),
    uniq_reuse: bool = False,
) -> RecoveryInstance:
    plan = PlanDAG(steps=("v0", "v1"), edges=(("v0", "v1"),))
    return RecoveryInstance(
        name="handcrafted_2step",
        plan=plan,
        primary_map={"v0": _tool("p0"), "v1": _tool("p1")},
        catalog=catalog,
        budget=BudgetSpec(step_budget={"v0": 1, "v1": 1}, global_budget=global_budget),
        policy=PolicySpec(
            conflicts=conflicts,
            uniq_reuse=uniq_reuse,
            allow_sub={"v0": True, "v1": True},
            clr_max={"v0": frozenset({"PUBLIC"}), "v1": frozenset({"PUBLIC"})},
        ),
        field_universe=("x",),
    )


# ---------------------------------------------------------------------------
# 1. Hand-Crafted Small Examples (k=1 Recoverable & Unrecoverable)
# ---------------------------------------------------------------------------


def test_wfrk_handcrafted_k1_recoverable() -> None:
    """Hand-crafted 2-step DAG with k=1: both singleton faults are recoverable within budget."""
    inst = _make_two_step_instance(
        catalog=(_tool("c0", cost=(2,)), _tool("c1", cost=(3,))),
        global_budget=(3,),
    )
    oracle = bruteforce_solve_wfrk(inst, k=1)
    assert oracle.status == "SAT"
    assert oracle.wfrk_witness is not None
    assert verify_wfrk(inst, tuple(oracle.wfrk_witness.keys()), oracle.wfrk_witness, k=1) is True

    # Explicit hand-built Skolem plan also passes verify_wfrk
    manual_plan = {("v0",): {"v0": "c0"}, ("v1",): {"v1": "c1"}}
    ok, errs = verify_wfrk_detailed(inst, (("v0",), ("v1",)), manual_plan, k=1)
    assert ok is True and errs == []

    # All 3 SMT variants (BV, INT, QUANT) return SAT with verified WFR-k witnesses
    for var in ALL_VARIANTS:
        res = solve_wfrk(inst, k=1, variant=var)
        assert res.status == "SAT"
        assert res.wfrk_witness is not None
        assert res.witness_verified is True
        assert verify_wfrk(inst, tuple(res.wfrk_witness.keys()), res.wfrk_witness, k=1) is True


def test_wfrk_handcrafted_k1_unrecoverable() -> None:
    """Hand-crafted 2-step DAG with k=1: v0 is recoverable, but v1 exceeds budget -> UNSAT."""
    inst = RecoveryInstance(
        name="handcrafted_k1_unsat",
        plan=PlanDAG(steps=("v0", "v1"), edges=(("v0", "v1"),)),
        primary_map={"v0": _tool("p0", sig="s0"), "v1": _tool("p1", sig="s1")},
        catalog=(
            _tool("c0_ok", cost=(2,), sig="s0"),
            _tool("c1_too_expensive", cost=(10,), sig="s1"),
        ),
        budget=BudgetSpec(step_budget={"v0": 1, "v1": 1}, global_budget=(5,)),
        policy=PolicySpec(
            allow_sub={"v0": True, "v1": True},
            clr_max={"v0": frozenset({"PUBLIC"}), "v1": frozenset({"PUBLIC"})},
        ),
        field_universe=("x",),
        schema_mode="sig",
    )
    oracle = bruteforce_solve_wfrk(inst, k=1)
    assert oracle.status == "UNSAT"
    assert oracle.counterexample_faults == ("v1",)
    assert verify_wfrk_counterexample(inst, oracle.counterexample_faults, k=1) is True

    for var in ALL_VARIANTS:
        res = solve_wfrk(inst, k=1, variant=var, verify_mus=True)
        assert res.status == "UNSAT"
        assert res.wfrk_witness is None
        assert res.witness_verified is None
        assert res.counterexample_faults == ("v1",)
        assert verify_wfrk_counterexample(inst, res.counterexample_faults, k=1) is True
        assert res.mus_minimality_verified is True

    # Attempting to pass a bogus plan for this UNSAT instance must be rejected
    bogus_plan = {("v0",): {"v0": "c0_ok"}, ("v1",): {"v1": "c1_too_expensive"}}
    ok, errs = verify_wfrk_detailed(inst, (("v0",), ("v1",)), bogus_plan, k=1)
    assert ok is False
    assert any("global:budget_dim_0" in e for e in errs)


# ---------------------------------------------------------------------------
# 2. Oracle Alignment Across >= 20 Instances and All 3 Variants
# ---------------------------------------------------------------------------


def test_wfrk_witness_consistent_with_bruteforce_over_24_instances() -> None:
    """Verify >= 20 WFR-k instances (24 cases x 3 variants = 72 solves) against brute-force oracle."""
    checked = 0
    for regime in ("SAT-easy", "SAT-tight", "UNSAT-conflict"):
        for seed in (101, 102, 103, 104):
            for k in (1, 2):
                inst, _ = generate_instance(
                    n=8,
                    query="WFRk",
                    regime=regime,  # type: ignore[arg-type]
                    mode="B",
                    schema_mode="sub",
                    seed=seed,
                    k=k,
                )
                oracle = bruteforce_solve_wfrk(inst, k=k, timeout_ms=10_000)
                assert oracle.status in ("SAT", "UNSAT")
                if oracle.status == "SAT":
                    assert oracle.wfrk_witness is not None
                    assert (
                        verify_wfrk(
                            inst,
                            tuple(oracle.wfrk_witness.keys()),
                            oracle.wfrk_witness,
                            k=k,
                        )
                        is True
                    )
                else:
                    assert oracle.counterexample_faults is not None
                    assert (
                        verify_wfrk_counterexample(inst, oracle.counterexample_faults, k=k)
                        is True
                    )

                for var in ALL_VARIANTS:
                    res = solve_wfrk(
                        inst,
                        k=k,
                        variant=var,
                        timeout_ms=10_000,
                        compute_mus=False,
                    )
                    assert res.status == oracle.status
                    if res.status == "SAT":
                        assert res.wfrk_witness is not None
                        assert res.witness_verified is True
                        assert (
                            verify_wfrk(
                                inst,
                                tuple(res.wfrk_witness.keys()),
                                res.wfrk_witness,
                                k=k,
                            )
                            is True
                        )
                    else:
                        assert res.counterexample_faults is not None
                        assert (
                            verify_wfrk_counterexample(
                                inst, res.counterexample_faults, k=k
                            )
                            is True
                        )
                checked += 1
    assert checked == 24


# ---------------------------------------------------------------------------
# 3. Wrong / Tampered Witnesses Must Be Rejected (>= 5 Dedicated Tests)
# ---------------------------------------------------------------------------


def test_verify_wfrk_rejects_fault_set_exceeding_k() -> None:
    """Negative test 1: Fault set with |F| > k is strictly rejected."""
    inst = _make_two_step_instance(catalog=(_tool("c0"), _tool("c1")), global_budget=(5,))
    # Single fault set ("v0", "v1") has size 2 > k=1
    ok_single, errs_single = verify_wfrk_detailed(
        inst, ("v0", "v1"), {"v0": "c0", "v1": "c1"}, k=1
    )
    assert ok_single is False
    assert any("size_exceeds_k" in e for e in errs_single)

    # Family containing a size-2 fault set when k=1
    plan_oversized = {
        ("v0",): {"v0": "c0"},
        ("v1",): {"v1": "c1"},
        ("v0", "v1"): {"v0": "c0", "v1": "c1"},
    }
    ok_fam, errs_fam = verify_wfrk_detailed(
        inst, tuple(plan_oversized.keys()), plan_oversized, k=1
    )
    assert ok_fam is False
    assert any("size_exceeds_k" in e for e in errs_fam)


def test_verify_wfrk_rejects_incomplete_fault_coverage() -> None:
    """Negative test 2: Omitting any required maximal fault set fails completeness."""
    inst = _make_two_step_instance(catalog=(_tool("c0"), _tool("c1")), global_budget=(5,))
    # Missing ("v1",) for k=1
    incomplete = {("v0",): {"v0": "c0"}}
    ok, errs = verify_wfrk_detailed(inst, (("v0",),), incomplete, k=1)
    assert ok is False
    assert any("missing_required_fault_sets" in e for e in errs)

    # Also rejected when passing a single flat assignment for only ("v0",)
    ok_flat, errs_flat = verify_wfrk_detailed(inst, ("v0",), {"v0": "c0"}, k=1)
    assert ok_flat is False
    assert any("missing_required_fault_sets" in e for e in errs_flat)


def test_verify_wfrk_rejects_over_budget_plan() -> None:
    """Negative test 3: Recovery plan exceeding global budget B is rejected."""
    inst = _make_two_step_instance(
        catalog=(_tool("c0", cost=(3,)), _tool("c1", cost=(4,))),
        global_budget=(5,),
    )
    # For k=2, ("v0", "v1") costs 3 + 4 = 7 > 5
    over_budget_plan = {("v0", "v1"): {"v0": "c0", "v1": "c1"}}
    ok, errs = verify_wfrk_detailed(inst, (("v0", "v1"),), over_budget_plan, k=2)
    assert ok is False
    assert any("global:budget_dim_0" in e for e in errs)


def test_verify_wfrk_rejects_primary_reuse_and_missing_catalog_tool() -> None:
    """Negative test 4: Reusing a faulted primary tool (C-Iso) or unknown tool is rejected."""
    # Catalog contains a tool with the same name as primary p0
    inst = _make_two_step_instance(
        catalog=(_tool("p0"), _tool("c1")),
        global_budget=(5,),
    )
    reuse_primary_plan = {("v0",): {"v0": "p0"}, ("v1",): {"v1": "c1"}}
    ok_iso, errs_iso = verify_wfrk_detailed(
        inst, (("v0",), ("v1",)), reuse_primary_plan, k=1
    )
    assert ok_iso is False
    assert any("isolation" in e for e in errs_iso)

    ghost_tool_plan = {("v0",): {"v0": "nonexistent_tool"}, ("v1",): {"v1": "c1"}}
    ok_ghost, errs_ghost = verify_wfrk_detailed(
        inst, (("v0",), ("v1",)), ghost_tool_plan, k=1
    )
    assert ok_ghost is False
    assert any("not_in_catalog" in e for e in errs_ghost)


def test_verify_wfrk_rejects_contract_conflict_and_uniq_reuse_violations() -> None:
    """Negative test 5: Permission escalation, non-idempotent effect, conflict, and uniq_reuse violations."""
    bad_perm = _tool("c_exec", perms=frozenset({"NETWORK", "EXECUTION"}))
    bad_eff = _tool(
        "c_fin", effect=EffectType.FINANCIAL, idempotent=True, read_only=False
    )
    good0 = _tool("c0")
    good1 = _tool("c1")

    inst_contract = _make_two_step_instance(catalog=(bad_perm, bad_eff, good0, good1))
    ok_perm, errs_perm = verify_wfrk_detailed(
        inst_contract, (("v0",), ("v1",)), {("v0",): {"v0": "c_exec"}, ("v1",): {"v1": "c1"}}, k=1
    )
    assert ok_perm is False and any("step_v0:perm" in e for e in errs_perm)

    ok_eff, errs_eff = verify_wfrk_detailed(
        inst_contract, (("v0",), ("v1",)), {("v0",): {"v0": "c0"}, ("v1",): {"v1": "c_fin"}}, k=1
    )
    assert ok_eff is False and any("step_v1:idem_ro" in e for e in errs_eff)

    # Conflict violation under k=2
    inst_conflict = _make_two_step_instance(
        catalog=(good0, good1),
        conflicts=frozenset({("c0", "c1"), ("c1", "c0")}),
    )
    ok_conf, errs_conf = verify_wfrk_detailed(
        inst_conflict, (("v0", "v1"),), {("v0", "v1"): {"v0": "c0", "v1": "c1"}}, k=2
    )
    assert ok_conf is False and any("comp:conflict" in e for e in errs_conf)

    # uniq_reuse violation under k=2
    inst_uniq = _make_two_step_instance(catalog=(good0, good1), uniq_reuse=True)
    ok_uniq, errs_uniq = verify_wfrk_detailed(
        inst_uniq, (("v0", "v1"),), {("v0", "v1"): {"v0": "c0", "v1": "c0"}}, k=2
    )
    assert ok_uniq is False and any("comp:uniq_reuse" in e for e in errs_uniq)


def test_verify_wfrk_rejects_cyclic_dag_and_malformed_inputs() -> None:
    """Negative test 6: Cyclic DAG (even for k=0), unknown steps, None plan, and F/plan mismatch."""
    inst = _make_two_step_instance(catalog=(_tool("c0"), _tool("c1")))
    cyclic = replace(
        inst,
        plan=PlanDAG(steps=("v0", "v1"), edges=(("v0", "v1"), ("v1", "v0"))),
    )
    ok_cyc, errs_cyc = verify_wfrk_detailed(cyclic, ((),), {(): {}}, k=0)
    assert ok_cyc is False and "global:dag_acyclic" in errs_cyc

    # None plan
    assert verify_wfrk(inst, (("v0",), ("v1",)), None, k=1) is False

    # Unknown step in fault set
    ok_unk, errs_unk = verify_wfrk_detailed(
        inst,
        (("v0",), ("v_unknown",)),
        {("v0",): {"v0": "c0"}, ("v_unknown",): {"v_unknown": "c1"}},
        k=1,
    )
    assert ok_unk is False and any("unknown_steps" in e for e in errs_unk)

    # Declared F disagrees with plan keys
    ok_mis, errs_mis = verify_wfrk_detailed(
        inst,
        (("v0",),),
        {("v0",): {"v0": "c0"}, ("v1",): {"v1": "c1"}},
        k=1,
    )
    assert ok_mis is False and any("extra_undeclared_subsets" in e for e in errs_mis)


def test_verify_wfrk_counterexample_rejects_recoverable_and_oversized() -> None:
    """Negative test 7: Counterexample verifier rejects recoverable subsets and |F| > k."""
    inst = _make_two_step_instance(catalog=(_tool("c0"), _tool("c1")), global_budget=(5,))
    ok_rec, errs_rec = verify_wfrk_counterexample_detailed(inst, ("v0",), k=1)
    assert ok_rec is False and any("recoverable_by" in e for e in errs_rec)

    ok_big, errs_big = verify_wfrk_counterexample_detailed(inst, ("v0", "v1"), k=1)
    assert ok_big is False and any("size_exceeds_k" in e for e in errs_big)


# ---------------------------------------------------------------------------
# 4. CLI Bench Integration Test (`witness_ok` Column + Report Pass Rate)
# ---------------------------------------------------------------------------


def test_cli_bench_wfrk_outputs_witness_ok_column_and_100pct_pass_rate(
    tmp_path: pytest.TempPathFactory,
) -> None:
    """p8 bench on WFRk invokes verify_wfrk for SAT rows, writes witness_ok, and reports 100% pass rate."""
    out_csv = tmp_path / "perf_wfrk_test.csv"
    out_md = tmp_path / "report_wfrk_test.md"
    rc = cli_main(
        [
            "bench",
            "--n-list", "8",
            "--queries", "WFRk",
            "--k", "1,2",
            "--variants", "BV,INT,QUANT",
            "--regimes", "SAT-easy,SAT-tight,UNSAT-conflict",
            "--modes", "B",
            "--schema-mode", "sub",
            "--seeds", "42",
            "--timeout-ms", "10000",
            "--out", str(out_csv),
            "--report", str(out_md),
        ]
    )
    assert rc == 0
    with out_csv.open(newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        assert tuple(reader.fieldnames or ()) == CSV_FIELDS
        assert "witness_ok" in (reader.fieldnames or ())
        rows = list(reader)

    assert len(rows) == 18  # 1 n * 2 k * 3 regimes * 1 seed * 3 variants
    sat_rows = [r for r in rows if r["status"] == "SAT"]
    unsat_rows = [r for r in rows if r["status"] == "UNSAT"]
    assert len(sat_rows) == 12
    assert len(unsat_rows) == 6
    assert all(r["witness_ok"] == "True" and r["witness_verified"] == "True" for r in sat_rows)
    assert all(r["witness_ok"] == "" and r["witness_verified"] == "" for r in unsat_rows)

    report = out_md.read_text(encoding="utf-8")
    assert "SAT 独立见证校验通过率**：**12/12** (100.0%)" in report
