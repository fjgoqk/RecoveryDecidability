"""Z3/SMT encodings (SMT-BV QF_BV, SMT-INT QF_LIA, SMT-QUANT AUFLIA) and Deletion-based MUS.

Implements Draft v1.2 §1.2, §1.3 & §3 (three semantically equivalent variants, bit-width
derivation W_B / W_eff=3 / W_id, Mode A exact clearance & Mode B Denning lattice interval,
open-record structural subtyping with declared-field coverage F_sup <= F_sub and undefined-field
intersection guards, V3 AUFLIA finite-range guards, eff(c)-linked C-IdemRO, empty-catalog guard
only when F != empty and R == empty) and Draft v1.2 §4.3 (two-level WFR-k counterexample &
Deletion-based MUS distinguishing MUS-verified vs MUS-timeout-approx).
Each solve runs in a fresh isolated z3.Context() for deterministic AC5 reproducibility
and leak-free memory usage during large benchmark sweeps.
"""

from __future__ import annotations

import itertools
import time
from dataclasses import dataclass, field
from typing import Any, Literal, Sequence

import z3

from decidability.model import EFFECT_TO_INT, RecoveryInstance, SchemaSpec, ToolContract
from decidability.witness import verify_wfrk

VariantType = Literal["BV", "INT", "QUANT"]
QueryType = Literal["SSR", "PBR", "WFRk"]
MusStatusType = Literal[
    "MUS-verified",
    "MUS-timeout-approx",
    "MUS-failed",
    "MUS-unverified",
    "N/A",
]

_TYPE_TO_INT: dict[str, int] = {"num": 1, "str": 2, "bool": 3, "enum": 4}
_NUM_TYPE_ID = 1
W_EFF = 3


@dataclass(frozen=True)
class BitWidthSpec:
    """Derived overflow-free bit-widths for SMT-BV (Draft v1.2 §3.3)."""

    w_perm: int
    w_label: int
    w_field: int
    w_id: int
    w_dom: int
    w_budget: int
    w_cost_raw: int
    w_eff: int = W_EFF


@dataclass(frozen=True)
class SolveResult:
    """Unified solver result across BV, INT, and QUANT variants."""

    query: QueryType
    variant: VariantType
    status: Literal["SAT", "UNSAT", "TIMEOUT", "UNKNOWN"]
    witness: dict[str, str] | None = None
    wfrk_witness: dict[tuple[str, ...], dict[str, str]] | None = None
    counterexample_faults: tuple[str, ...] | None = None
    raw_core: tuple[str, ...] = ()
    mus: tuple[str, ...] = ()
    encode_ms: float = 0.0
    solve_ms: float = 0.0
    mus_ms: float = 0.0
    total_ms: float = 0.0
    timed_out: bool = False
    witness_verified: bool | None = None
    mus_minimality_verified: bool | None = None
    mus_status: MusStatusType = "N/A"
    bitwidths: BitWidthSpec | None = None
    stats: dict[str, int] = field(default_factory=dict)
    z3_version: str = field(default_factory=z3.get_version_string)

    def to_dict(self) -> dict[str, Any]:
        return {
            "query": self.query,
            "variant": self.variant,
            "status": self.status,
            "witness": self.witness,
            "wfrk_witness": {",".join(k): dict(v) for k, v in self.wfrk_witness.items()}
            if self.wfrk_witness is not None
            else None,
            "counterexample_faults": list(self.counterexample_faults)
            if self.counterexample_faults is not None
            else None,
            "raw_core": list(self.raw_core),
            "mus": list(self.mus),
            "raw_core_size": len(self.raw_core),
            "mus_size": len(self.mus),
            "encode_ms": round(self.encode_ms, 3),
            "solve_ms": round(self.solve_ms, 3),
            "mus_ms": round(self.mus_ms, 3),
            "total_ms": round(self.total_ms, 3),
            "timed_out": self.timed_out,
            "witness_verified": self.witness_verified,
            "mus_minimality_verified": self.mus_minimality_verified,
            "mus_status": self.mus_status,
            "bitwidths": {
                "w_perm": self.bitwidths.w_perm,
                "w_label": self.bitwidths.w_label,
                "w_field": self.bitwidths.w_field,
                "w_id": self.bitwidths.w_id,
                "w_eff": self.bitwidths.w_eff,
                "w_dom": self.bitwidths.w_dom,
                "w_budget": self.bitwidths.w_budget,
                "w_cost_raw": self.bitwidths.w_cost_raw,
            }
            if self.bitwidths is not None
            else None,
            "stats": dict(self.stats),
            "z3_version": self.z3_version,
        }


def _effective_field_universe(instance: RecoveryInstance) -> tuple[str, ...]:
    """Return instance.field_universe extended deterministically with any schema-declared fields."""
    base = list(instance.field_universe)
    seen = set(base)
    extras: set[str] = set()
    for t in itertools.chain(instance.primary_map.values(), instance.catalog):
        for fn in t.in_schema.fields:
            if fn not in seen:
                extras.add(fn)
        for fn in t.out_schema.fields:
            if fn not in seen:
                extras.add(fn)
    if not extras:
        return instance.field_universe
    return tuple(base) + tuple(sorted(extras))


def compute_bitwidths(instance: RecoveryInstance) -> BitWidthSpec:
    """Derive exact overflow-free bit-widths strictly following Draft v1.2 §3.3.

    Uses integer bit_length() instead of floating-point log2 to avoid precision loss
    on large 64-bit+ costs or numeric interval endpoints.
    """
    w_perm = max(1, len(instance.perm_universe))
    w_label = max(1, len(instance.label_universe))
    w_field = max(1, len(_effective_field_universe(instance)))

    all_tools: list[ToolContract] = list(instance.primary_map.values()) + list(instance.catalog)
    sigs = {t.in_schema.sig for t in all_tools} | {t.out_schema.sig for t in all_tools}
    types = set(_TYPE_TO_INT.keys())
    for t in all_tools:
        for fn in t.in_schema.fields:
            types.add(t.in_schema.field_types[fn])
        for fn in t.out_schema.fields:
            types.add(t.out_schema.field_types[fn])
    # Draft v1.2 §3.3: W_id = max(32, ceil(log2(|Sigma_sig| + |C| + |T| + 1)))
    w_id = max(32, (len(sigs) + len(all_tools) + len(types) + 1).bit_length())

    m_dom = 0
    for t in all_tools:
        for schema in (t.in_schema, t.out_schema):
            for fn in schema.fields:
                if schema.field_types[fn] == "num":
                    lo, hi = schema.num_domains[fn]
                    m_dom = max(m_dom, abs(lo), abs(hi))
    # Signed two's complement range [-2^(W-1), 2^(W-1)-1] holds [-m_dom, m_dom] iff W >= m_dom.bit_length() + 1
    w_dom = max(32, m_dom.bit_length() + 1)

    num_steps = max(1, len(instance.plan.steps))
    d = instance.cost_dim
    max_raw_cost = 1
    max_budget_val = max(instance.budget.step_budget.values(), default=1)
    for r in range(d):
        c_max_r = max((c.cost[r] for c in instance.catalog), default=0)
        b_r = instance.budget.global_budget[r]
        max_raw_cost = max(max_raw_cost, c_max_r)
        m_r = max(b_r, num_steps * c_max_r)
        max_budget_val = max(max_budget_val, m_r)

    # Unsigned range [0, 2^W - 1] holds [0, M] iff W >= ceil(log2(M + 1)) == M.bit_length()
    w_cost_raw = max(1, max_raw_cost.bit_length())
    w_budget = max(32, max_budget_val.bit_length(), w_cost_raw)

    return BitWidthSpec(
        w_perm=w_perm,
        w_label=w_label,
        w_field=w_field,
        w_id=w_id,
        w_dom=w_dom,
        w_budget=w_budget,
        w_cost_raw=w_cost_raw,
        w_eff=W_EFF,
    )


def _bitmask(items: frozenset[str], index_map: dict[str, int]) -> int:
    mask = 0
    for item in items:
        idx = index_map.get(item)
        if idx is not None:
            mask |= 1 << idx
    return mask


def _extract_z3_stats(solver: z3.Solver) -> dict[str, int]:
    """Extract conflicts, decisions, and propagations across QF_BV / QF_LIA / AUFLIA."""
    st = solver.statistics()
    keys = set(st.keys())

    def get_int(name: str) -> int:
        if name not in keys:
            return 0
        val = st.get_key_value(name)
        return int(val) if isinstance(val, (int, float)) else 0

    conflicts = get_int("conflicts") + get_int("sat conflicts")
    decisions = get_int("decisions") + get_int("sat decisions")
    propagations = (
        get_int("propagations")
        + get_int("sat propagations 2ary")
        + get_int("sat propagations 3ary")
        + get_int("sat propagations nary")
    )
    return {
        "conflicts": conflicts,
        "decisions": decisions,
        "propagations": propagations,
    }


def _balanced_bvor(terms: list[z3.BitVecRef], width: int, ctx: z3.Context) -> z3.BitVecRef:
    """Balanced binary tree bitwise-OR reduction (depth O(log n), zero carry chain)."""
    if not terms:
        return z3.BitVecVal(0, width, ctx=ctx)
    cur = list(terms)
    while len(cur) > 1:
        nxt: list[z3.BitVecRef] = []
        for i in range(0, len(cur), 2):
            if i + 1 < len(cur):
                nxt.append(cur[i] | cur[i + 1])
            else:
                nxt.append(cur[i])
        cur = nxt
    return cur[0]


def _balanced_bvadd(terms: list[z3.BitVecRef], width: int, ctx: z3.Context) -> z3.BitVecRef:
    """Balanced binary tree unsigned BitVec addition."""
    if not terms:
        return z3.BitVecVal(0, width, ctx=ctx)
    cur = list(terms)
    while len(cur) > 1:
        nxt: list[z3.BitVecRef] = []
        for i in range(0, len(cur), 2):
            if i + 1 < len(cur):
                nxt.append(cur[i] + cur[i + 1])
            else:
                nxt.append(cur[i])
        cur = nxt
    return cur[0]


def _sinz_at_most_one(
    vars_list: list[z3.BoolRef], prefix: str, solver: z3.Solver, ctx: z3.Context
) -> None:
    """Sinz (2005) sequential counter encoding for AtMostOne in O(n) pure Bool clauses."""
    n = len(vars_list)
    if n <= 1:
        return
    if n == 2:
        solver.add(z3.Or(z3.Not(vars_list[0]), z3.Not(vars_list[1])))
        return
    s = [z3.Bool(f"{prefix}_s_{j}", ctx=ctx) for j in range(n - 1)]
    solver.add(z3.Or(z3.Not(vars_list[0]), s[0]))
    for j in range(1, n - 1):
        solver.add(z3.Or(z3.Not(vars_list[j]), s[j]))
        solver.add(z3.Or(z3.Not(s[j - 1]), s[j]))
        solver.add(z3.Or(z3.Not(vars_list[j]), z3.Not(s[j - 1])))
    solver.add(z3.Or(z3.Not(vars_list[n - 1]), z3.Not(s[n - 2])))


@dataclass
class _EncodedProblem:
    ctx: z3.Context
    solver: z3.Solver
    track_lits: dict[str, z3.BoolRef]
    lit_to_label: dict[str, str]
    bitwidths: BitWidthSpec
    variant: VariantType
    fault_steps: tuple[str, ...]
    catalog_names: tuple[str, ...]
    bv_x: dict[tuple[str, int], z3.BoolRef] | None = None
    int_x: dict[tuple[str, int], z3.ArithRef] | None = None
    quant_assign: z3.FuncDeclRef | None = None


def _build_encoded_pbr(
    instance: RecoveryInstance,
    fault_steps: Sequence[str],
    variant: VariantType,
    mode: Literal["A", "B"] | None = None,
    schema_mode: Literal["sig", "sub"] | None = None,
    timeout_ms: int = 30_000,
) -> _EncodedProblem:
    """Build isolated Z3 Context + solver + tracked constraint groups for PBR/SSR."""
    ctx = z3.Context()
    cm: Literal["A", "B"] = mode or instance.clearance_mode
    sm: Literal["sig", "sub"] = schema_mode or instance.schema_mode
    bw = compute_bitwidths(instance)
    f_steps = tuple(fault_steps)
    catalog = instance.catalog
    n = len(catalog)
    cat_names = tuple(c.name for c in catalog)
    name_to_cat_idx = {c.name: j for j, c in enumerate(catalog)}

    perm_idx = {p: i for i, p in enumerate(instance.perm_universe)}
    lbl_idx = {lb: i for i, lb in enumerate(instance.label_universe)}
    effective_fields = _effective_field_universe(instance)
    fld_idx = {f: i for i, f in enumerate(effective_fields)}

    all_tools = list(instance.primary_map.values()) + list(catalog)
    all_names = sorted({t.name for t in all_tools})
    all_sigs = sorted({t.in_schema.sig for t in all_tools} | {t.out_schema.sig for t in all_tools})
    name_id = {nm: i + 1 for i, nm in enumerate(all_names)}
    sig_id = {sg: i + 1 for i, sg in enumerate(all_sigs)}
    type_id = dict(_TYPE_TO_INT)
    for t in all_tools:
        for sch in (t.in_schema, t.out_schema):
            for fn in sorted(sch.fields):
                ty_name = sch.field_types[fn]
                if ty_name not in type_id:
                    type_id[ty_name] = len(type_id) + 1

    conflict_pairs: list[tuple[int, int]] = []
    for a, b in sorted(instance.policy.normalized_conflict_pairs()):
        if a in name_to_cat_idx and b in name_to_cat_idx:
            ja, jb = name_to_cat_idx[a], name_to_cat_idx[b]
            conflict_pairs.append((ja, jb))
            conflict_pairs.append((jb, ja))

    v_sub = instance.plan.allowed_sub_steps(instance.policy.allow_sub)
    dag_ok = instance.plan.is_dag()

    logic = {"BV": "QF_BV", "INT": "QF_LIA", "QUANT": "AUFLIA"}[variant]
    solver = z3.SolverFor(logic, ctx=ctx)
    solver.set("unsat_core", True)
    solver.set("random_seed", 0)
    solver.set("timeout", max(1, int(timeout_ms)))

    track_lits: dict[str, z3.BoolRef] = {}
    lit_to_label: dict[str, str] = {}

    def add_tracked(label: str, expr: z3.BoolRef) -> None:
        t_lit = z3.Bool(f"__trk__{label}", ctx=ctx)
        track_lits[label] = t_lit
        lit_to_label[str(t_lit)] = label
        solver.add(z3.Implies(t_lit, expr))

    add_tracked("global:dag_acyclic", z3.BoolVal(dag_ok, ctx=ctx))

    if not f_steps:
        return _EncodedProblem(
            ctx=ctx,
            solver=solver,
            track_lits=track_lits,
            lit_to_label=lit_to_label,
            bitwidths=bw,
            variant=variant,
            fault_steps=f_steps,
            catalog_names=cat_names,
        )

    if n == 0:
        add_tracked("global:empty_catalog", z3.BoolVal(False, ctx=ctx))
        return _EncodedProblem(
            ctx=ctx,
            solver=solver,
            track_lits=track_lits,
            lit_to_label=lit_to_label,
            bitwidths=bw,
            variant=variant,
            fault_steps=f_steps,
            catalog_names=cat_names,
        )

    # ------------------------------------------------------------------
    # Variant 1: SMT-BV (QF_BV)
    # ------------------------------------------------------------------
    if variant == "BV":
        x: dict[tuple[str, int], z3.BoolRef] = {}
        for vi, v in enumerate(f_steps):
            row = [z3.Bool(f"x_{vi}_{j}", ctx=ctx) for j in range(n)]
            for j in range(n):
                x[(v, j)] = row[j]
            solver.add(z3.Or(row))
            _sinz_at_most_one(row, f"amo_{vi}", solver, ctx)

        cat_name_bv = [z3.BitVecVal(name_id[c.name], bw.w_id, ctx=ctx) for c in catalog]
        cat_insig_bv = [z3.BitVecVal(sig_id[c.in_schema.sig], bw.w_id, ctx=ctx) for c in catalog]
        cat_outsig_bv = [z3.BitVecVal(sig_id[c.out_schema.sig], bw.w_id, ctx=ctx) for c in catalog]
        cat_infld_bv = [
            z3.BitVecVal(_bitmask(c.in_schema.fields, fld_idx), bw.w_field, ctx=ctx)
            for c in catalog
        ]
        cat_outfld_bv = [
            z3.BitVecVal(_bitmask(c.out_schema.fields, fld_idx), bw.w_field, ctx=ctx)
            for c in catalog
        ]
        cat_inreq_bv = [
            z3.BitVecVal(_bitmask(c.in_schema.required_fields, fld_idx), bw.w_field, ctx=ctx)
            for c in catalog
        ]
        cat_outreq_bv = [
            z3.BitVecVal(_bitmask(c.out_schema.required_fields, fld_idx), bw.w_field, ctx=ctx)
            for c in catalog
        ]
        cat_perm_bv = [
            z3.BitVecVal(_bitmask(c.permissions, perm_idx), bw.w_perm, ctx=ctx) for c in catalog
        ]
        cat_clr_bv = [
            z3.BitVecVal(_bitmask(c.clearance, lbl_idx), bw.w_label, ctx=ctx) for c in catalog
        ]
        cat_ro_bv = [z3.BitVecVal(1 if c.read_only else 0, 1, ctx=ctx) for c in catalog]
        cat_idem_bv = [z3.BitVecVal(1 if c.idempotent else 0, 1, ctx=ctx) for c in catalog]
        cat_eff_bv = [z3.BitVecVal(EFFECT_TO_INT[c.effect], bw.w_eff, ctx=ctx) for c in catalog]

        zero_perm = z3.BitVecVal(0, bw.w_perm, ctx=ctx)
        zero_lbl = z3.BitVecVal(0, bw.w_label, ctx=ctx)
        zero_fld = z3.BitVecVal(0, bw.w_field, ctx=ctx)
        one_bv1 = z3.BitVecVal(1, 1, ctx=ctx)
        zero_eff = z3.BitVecVal(0, bw.w_eff, ctx=ctx)
        one_eff = z3.BitVecVal(1, bw.w_eff, ctx=ctx)

        def bv_schema_sub_cond(
            sub_s: SchemaSpec,
            sub_fld_bv: z3.BitVecRef,
            sub_req_bv: z3.BitVecRef,
            sup_s: SchemaSpec,
            sup_fld_bv: z3.BitVecRef,
            sup_req_bv: z3.BitVecRef,
        ) -> z3.BoolRef:
            # Draft v1.2 Def. 1 & §3.2 Table 2: sub <=_sub sup
            # 1. Declared field coverage (width subtyping): F_sup <= F_sub
            # 2. Required field coverage: F_sup^req <= F_sub^req
            clauses: list[z3.BoolRef] = [
                (sup_fld_bv & ~sub_fld_bv) == zero_fld,
                (sup_req_bv & ~sub_req_bv) == zero_fld,
            ]
            # 3 & 4. Depth base-type equality & signed interval inclusion strictly on F_sub & F_sup
            for fn in sorted(sub_s.fields & sup_s.fields):
                ty_sub_name = sub_s.field_types[fn]
                ty_sup_name = sup_s.field_types[fn]
                ty1 = type_id[ty_sub_name]
                ty2 = type_id[ty_sup_name]
                clauses.append(
                    z3.BitVecVal(ty1, bw.w_id, ctx=ctx) == z3.BitVecVal(ty2, bw.w_id, ctx=ctx)
                )
                if ty_sub_name == "num" and ty_sup_name == "num":
                    l1, u1 = sub_s.num_domains[fn]
                    l2, u2 = sup_s.num_domains[fn]
                    # Signed BitVec comparison (bvsle) at width w_dom
                    clauses.append(z3.BitVecVal(l2, bw.w_dom, ctx=ctx) <= z3.BitVecVal(l1, bw.w_dom, ctx=ctx))
                    clauses.append(z3.BitVecVal(u1, bw.w_dom, ctx=ctx) <= z3.BitVecVal(u2, bw.w_dom, ctx=ctx))
            return z3.And(clauses)

        for v in f_steps:
            t_v = instance.primary_map[v]
            t_name_bv = z3.BitVecVal(name_id[t_v.name], bw.w_id, ctx=ctx)
            t_insig_bv = z3.BitVecVal(sig_id[t_v.in_schema.sig], bw.w_id, ctx=ctx)
            t_outsig_bv = z3.BitVecVal(sig_id[t_v.out_schema.sig], bw.w_id, ctx=ctx)
            t_infld_bv = z3.BitVecVal(_bitmask(t_v.in_schema.fields, fld_idx), bw.w_field, ctx=ctx)
            t_outfld_bv = z3.BitVecVal(_bitmask(t_v.out_schema.fields, fld_idx), bw.w_field, ctx=ctx)
            t_inreq_bv = z3.BitVecVal(_bitmask(t_v.in_schema.required_fields, fld_idx), bw.w_field, ctx=ctx)
            t_outreq_bv = z3.BitVecVal(_bitmask(t_v.out_schema.required_fields, fld_idx), bw.w_field, ctx=ctx)
            t_perm_bv = z3.BitVecVal(_bitmask(t_v.permissions, perm_idx), bw.w_perm, ctx=ctx)
            t_clr_bv = z3.BitVecVal(_bitmask(t_v.clearance, lbl_idx), bw.w_label, ctx=ctx)
            t_clrmax_bv = z3.BitVecVal(_bitmask(instance.get_clr_max(v), lbl_idx), bw.w_label, ctx=ctx)

            add_tracked(f"comp:provenance_{v}", z3.BoolVal(v in v_sub, ctx=ctx))
            bv_step_b = z3.BitVecVal(instance.budget.step_budget.get(v, 1), bw.w_budget, ctx=ctx)
            add_tracked(f"step_{v}:step_budget", z3.UGE(bv_step_b, z3.BitVecVal(1, bw.w_budget, ctx=ctx)))

            iso_list: list[z3.BoolRef] = []
            sin_list: list[z3.BoolRef] = []
            sout_list: list[z3.BoolRef] = []
            perm_list: list[z3.BoolRef] = []
            clr_list: list[z3.BoolRef] = []
            idem_list: list[z3.BoolRef] = []

            for j, c in enumerate(catalog):
                xvj = x[(v, j)]
                iso_list.append(z3.Implies(xvj, cat_name_bv[j] != t_name_bv))
                if sm == "sig":
                    sin_list.append(z3.Implies(xvj, cat_insig_bv[j] == t_insig_bv))
                    sout_list.append(z3.Implies(xvj, cat_outsig_bv[j] == t_outsig_bv))
                else:
                    sin_list.append(
                        z3.Implies(
                            xvj,
                            bv_schema_sub_cond(
                                t_v.in_schema,
                                t_infld_bv,
                                t_inreq_bv,
                                c.in_schema,
                                cat_infld_bv[j],
                                cat_inreq_bv[j],
                            ),
                        )
                    )
                    sout_list.append(
                        z3.Implies(
                            xvj,
                            bv_schema_sub_cond(
                                c.out_schema,
                                cat_outfld_bv[j],
                                cat_outreq_bv[j],
                                t_v.out_schema,
                                t_outfld_bv,
                                t_outreq_bv,
                            ),
                        )
                    )
                perm_list.append(z3.Implies(xvj, (cat_perm_bv[j] & ~t_perm_bv) == zero_perm))
                if cm == "A":
                    clr_list.append(z3.Implies(xvj, cat_clr_bv[j] == t_clr_bv))
                else:
                    clr_list.append(
                        z3.Implies(
                            xvj,
                            z3.And(
                                (t_clr_bv & ~cat_clr_bv[j]) == zero_lbl,
                                (cat_clr_bv[j] & ~t_clrmax_bv) == zero_lbl,
                            ),
                        )
                    )
                idem_list.append(
                    z3.Implies(
                        xvj,
                        z3.Or(
                            z3.And(cat_ro_bv[j] == one_bv1, cat_eff_bv[j] == zero_eff),
                            z3.And(cat_idem_bv[j] == one_bv1, z3.ULE(cat_eff_bv[j], one_eff)),
                        ),
                    )
                )

            add_tracked(f"step_{v}:isolation", z3.And(iso_list))
            add_tracked(f"step_{v}:schema_in", z3.And(sin_list))
            add_tracked(f"step_{v}:schema_out", z3.And(sout_list))
            add_tracked(f"step_{v}:perm", z3.And(perm_list))
            add_tracked(f"step_{v}:clr", z3.And(clr_list))
            add_tracked(f"step_{v}:idem_ro", z3.And(idem_list))

        ext_bits = bw.w_budget - bw.w_cost_raw
        zero_b = z3.BitVecVal(0, bw.w_budget, ctx=ctx)
        for r in range(instance.cost_dim):
            cost_bvs = [
                z3.ZeroExt(ext_bits, z3.BitVecVal(c.cost[r], bw.w_cost_raw, ctx=ctx))
                if ext_bits > 0
                else z3.BitVecVal(c.cost[r], bw.w_budget, ctx=ctx)
                for c in catalog
            ]
            step_terms: list[z3.BitVecRef] = []
            for v in f_steps:
                per_cat = [z3.If(x[(v, j)], cost_bvs[j], zero_b) for j in range(n)]
                step_terms.append(_balanced_bvor(per_cat, bw.w_budget, ctx))
            total_bv = _balanced_bvadd(step_terms, bw.w_budget, ctx)
            budget_bv = z3.BitVecVal(instance.budget.global_budget[r], bw.w_budget, ctx=ctx)
            add_tracked(f"global:budget_dim_{r}", z3.ULE(total_bv, budget_bv))

        for i in range(len(f_steps)):
            for k_idx in range(i + 1, len(f_steps)):
                u, v = f_steps[i], f_steps[k_idx]
                if conflict_pairs:
                    add_tracked(
                        f"comp:conflict_{u}_{v}",
                        z3.And([z3.Or(z3.Not(x[(u, j1)]), z3.Not(x[(v, j2)])) for j1, j2 in conflict_pairs]),
                    )
                if instance.policy.uniq_reuse:
                    add_tracked(
                        f"comp:uniq_reuse_{u}_{v}",
                        z3.And([z3.Or(z3.Not(x[(u, j)]), z3.Not(x[(v, j)])) for j in range(n)]),
                    )

        return _EncodedProblem(
            ctx=ctx,
            solver=solver,
            track_lits=track_lits,
            lit_to_label=lit_to_label,
            bitwidths=bw,
            variant=variant,
            fault_steps=f_steps,
            catalog_names=cat_names,
            bv_x=x,
        )

    # ------------------------------------------------------------------
    # Variant 2: SMT-INT (QF_LIA)
    # ------------------------------------------------------------------
    if variant == "INT":
        ix: dict[tuple[str, int], z3.ArithRef] = {}
        for vi, v in enumerate(f_steps):
            row = [z3.Int(f"x_{vi}_{j}", ctx=ctx) for j in range(n)]
            for j in range(n):
                ix[(v, j)] = row[j]
                solver.add(row[j] >= 0, row[j] <= 1)
            solver.add(z3.Sum(row) == 1)

        def int_schema_sub_cond(sub_s: SchemaSpec, sup_s: SchemaSpec) -> z3.BoolRef:
            # Draft v1.2 Def. 1 & §3.2 Table 2: sub <=_sub sup
            clauses: list[z3.BoolRef] = []
            for fn in effective_fields:
                # 1. Declared field coverage: F_sup <= F_sub
                has_sub = 1 if fn in sub_s.fields else 0
                has_sup = 1 if fn in sup_s.fields else 0
                clauses.append(z3.IntVal(has_sup, ctx=ctx) <= z3.IntVal(has_sub, ctx=ctx))
                # 2. Required field coverage: F_sup^req <= F_sub^req
                req_sub = 1 if fn in sub_s.required_fields else 0
                req_sup = 1 if fn in sup_s.required_fields else 0
                clauses.append(z3.IntVal(req_sup, ctx=ctx) <= z3.IntVal(req_sub, ctx=ctx))
            # 3 & 4. Depth base-type equality & linear interval inclusion strictly on F_sub & F_sup
            for fn in sorted(sub_s.fields & sup_s.fields):
                ty_sub_name = sub_s.field_types[fn]
                ty_sup_name = sup_s.field_types[fn]
                ty1 = type_id[ty_sub_name]
                ty2 = type_id[ty_sup_name]
                clauses.append(z3.IntVal(ty1, ctx=ctx) == z3.IntVal(ty2, ctx=ctx))
                if ty_sub_name == "num" and ty_sup_name == "num":
                    l1, u1 = sub_s.num_domains[fn]
                    l2, u2 = sup_s.num_domains[fn]
                    clauses.append(z3.IntVal(l2, ctx=ctx) <= z3.IntVal(l1, ctx=ctx))
                    clauses.append(z3.IntVal(u1, ctx=ctx) <= z3.IntVal(u2, ctx=ctx))
            return z3.And(clauses) if clauses else z3.BoolVal(True, ctx=ctx)

        for v in f_steps:
            t_v = instance.primary_map[v]
            t_clrmax = instance.get_clr_max(v)
            add_tracked(f"comp:provenance_{v}", z3.BoolVal(v in v_sub, ctx=ctx))
            add_tracked(f"step_{v}:step_budget", z3.IntVal(instance.budget.step_budget.get(v, 1), ctx=ctx) >= 1)

            iso_list = []
            sin_list = []
            sout_list = []
            perm_list = []
            clr_list = []
            idem_list = []

            for j, c in enumerate(catalog):
                xvj = ix[(v, j)] == 1
                iso_list.append(
                    z3.Implies(xvj, z3.IntVal(name_id[c.name], ctx=ctx) != z3.IntVal(name_id[t_v.name], ctx=ctx))
                )
                if sm == "sig":
                    sin_list.append(
                        z3.Implies(
                            xvj,
                            z3.IntVal(sig_id[c.in_schema.sig], ctx=ctx)
                            == z3.IntVal(sig_id[t_v.in_schema.sig], ctx=ctx),
                        )
                    )
                    sout_list.append(
                        z3.Implies(
                            xvj,
                            z3.IntVal(sig_id[c.out_schema.sig], ctx=ctx)
                            == z3.IntVal(sig_id[t_v.out_schema.sig], ctx=ctx),
                        )
                    )
                else:
                    sin_list.append(z3.Implies(xvj, int_schema_sub_cond(t_v.in_schema, c.in_schema)))
                    sout_list.append(z3.Implies(xvj, int_schema_sub_cond(c.out_schema, t_v.out_schema)))

                perm_clauses = [
                    z3.IntVal(1 if p in c.permissions else 0, ctx=ctx)
                    <= z3.IntVal(1 if p in t_v.permissions else 0, ctx=ctx)
                    for p in instance.perm_universe
                ]
                perm_list.append(
                    z3.Implies(xvj, z3.And(perm_clauses) if perm_clauses else z3.BoolVal(True, ctx=ctx))
                )

                if cm == "A":
                    clr_clauses = [
                        z3.IntVal(1 if lb in c.clearance else 0, ctx=ctx)
                        == z3.IntVal(1 if lb in t_v.clearance else 0, ctx=ctx)
                        for lb in instance.label_universe
                    ]
                else:
                    clr_clauses = [
                        z3.And(
                            z3.IntVal(1 if lb in t_v.clearance else 0, ctx=ctx)
                            <= z3.IntVal(1 if lb in c.clearance else 0, ctx=ctx),
                            z3.IntVal(1 if lb in c.clearance else 0, ctx=ctx)
                            <= z3.IntVal(1 if lb in t_clrmax else 0, ctx=ctx),
                        )
                        for lb in instance.label_universe
                    ]
                clr_list.append(
                    z3.Implies(xvj, z3.And(clr_clauses) if clr_clauses else z3.BoolVal(True, ctx=ctx))
                )
                eff_val = z3.IntVal(EFFECT_TO_INT[c.effect], ctx=ctx)
                idem_list.append(
                    z3.Implies(
                        xvj,
                        z3.Or(
                            z3.And(z3.IntVal(1 if c.read_only else 0, ctx=ctx) == 1, eff_val == 0),
                            z3.And(
                                z3.IntVal(1 if c.idempotent else 0, ctx=ctx) == 1,
                                eff_val >= 0,
                                eff_val <= 1,
                            ),
                        ),
                    )
                )

            add_tracked(f"step_{v}:isolation", z3.And(iso_list))
            add_tracked(f"step_{v}:schema_in", z3.And(sin_list))
            add_tracked(f"step_{v}:schema_out", z3.And(sout_list))
            add_tracked(f"step_{v}:perm", z3.And(perm_list))
            add_tracked(f"step_{v}:clr", z3.And(clr_list))
            add_tracked(f"step_{v}:idem_ro", z3.And(idem_list))

        for r in range(instance.cost_dim):
            terms = [z3.IntVal(catalog[j].cost[r], ctx=ctx) * ix[(v, j)] for v in f_steps for j in range(n)]
            add_tracked(f"global:budget_dim_{r}", z3.Sum(terms) <= z3.IntVal(instance.budget.global_budget[r], ctx=ctx))

        for i in range(len(f_steps)):
            for k_idx in range(i + 1, len(f_steps)):
                u, v = f_steps[i], f_steps[k_idx]
                if conflict_pairs:
                    add_tracked(
                        f"comp:conflict_{u}_{v}",
                        z3.And([ix[(u, j1)] + ix[(v, j2)] <= 1 for j1, j2 in conflict_pairs]),
                    )
                if instance.policy.uniq_reuse:
                    add_tracked(
                        f"comp:uniq_reuse_{u}_{v}",
                        z3.And([ix[(u, j)] + ix[(v, j)] <= 1 for j in range(n)]),
                    )

        return _EncodedProblem(
            ctx=ctx,
            solver=solver,
            track_lits=track_lits,
            lit_to_label=lit_to_label,
            bitwidths=bw,
            variant=variant,
            fault_steps=f_steps,
            catalog_names=cat_names,
            int_x=ix,
        )

    # ------------------------------------------------------------------
    # Variant 3: SMT-QUANT (AUFLIA)
    # ------------------------------------------------------------------
    assert variant == "QUANT"
    I = z3.IntSort(ctx=ctx)
    B = z3.BoolSort(ctx=ctx)

    assign_fn = z3.Function("Assign", I, I)
    in_cat = z3.Function("InCat", I, B)
    name_fn = z3.Function("NameId", I, I)
    insig_fn = z3.Function("InSig", I, I)
    outsig_fn = z3.Function("OutSig", I, I)
    has_perm = z3.Function("HasPerm", I, I, B)
    has_clr = z3.Function("HasClr", I, I, B)
    has_clrmax = z3.Function("HasClrMax", I, I, B)
    is_ro = z3.Function("IsRO", I, B)
    is_idem = z3.Function("IsIdem", I, B)
    eff_fn = z3.Function("Eff", I, I)
    cost_fns = [z3.Function(f"Cost_{r}", I, I) for r in range(instance.cost_dim)]
    conflict_fn = z3.Function("Conflict", I, I, B)

    has_in_f = z3.Function("HasInField", I, I, B)
    req_in_f = z3.Function("ReqInField", I, I, B)
    ty_in_f = z3.Function("InFieldType", I, I, I)
    lo_in_f = z3.Function("InLow", I, I, I)
    hi_in_f = z3.Function("InHigh", I, I, I)

    has_out_f = z3.Function("HasOutField", I, I, B)
    req_out_f = z3.Function("ReqOutField", I, I, B)
    ty_out_f = z3.Function("OutFieldType", I, I, I)
    lo_out_f = z3.Function("OutLow", I, I, I)
    hi_out_f = z3.Function("OutHigh", I, I, I)

    indexed_tools: list[ToolContract] = list(catalog) + [instance.primary_map[v] for v in f_steps]
    primary_idx_map = {v: n + vi for vi, v in enumerate(f_steps)}

    n_perms = len(instance.perm_universe)
    n_labels = len(instance.label_universe)
    n_fields = len(effective_fields)

    for c_idx, tool in enumerate(indexed_tools):
        ci = z3.IntVal(c_idx, ctx=ctx)
        solver.add(in_cat(ci) == z3.BoolVal(c_idx < n, ctx=ctx))
        solver.add(name_fn(ci) == z3.IntVal(name_id[tool.name], ctx=ctx))
        solver.add(insig_fn(ci) == z3.IntVal(sig_id[tool.in_schema.sig], ctx=ctx))
        solver.add(outsig_fn(ci) == z3.IntVal(sig_id[tool.out_schema.sig], ctx=ctx))
        solver.add(is_ro(ci) == z3.BoolVal(tool.read_only, ctx=ctx))
        solver.add(is_idem(ci) == z3.BoolVal(tool.idempotent, ctx=ctx))
        solver.add(eff_fn(ci) == z3.IntVal(EFFECT_TO_INT[tool.effect], ctx=ctx))
        for r in range(instance.cost_dim):
            solver.add(cost_fns[r](ci) == z3.IntVal(tool.cost[r], ctx=ctx))
        for p_i, p_name in enumerate(instance.perm_universe):
            solver.add(has_perm(ci, z3.IntVal(p_i, ctx=ctx)) == z3.BoolVal(p_name in tool.permissions, ctx=ctx))
        for l_i, l_name in enumerate(instance.label_universe):
            solver.add(has_clr(ci, z3.IntVal(l_i, ctx=ctx)) == z3.BoolVal(l_name in tool.clearance, ctx=ctx))
        if sm == "sub":
            for f_i, f_name in enumerate(effective_fields):
                fi = z3.IntVal(f_i, ctx=ctx)
                in_has = f_name in tool.in_schema.fields
                solver.add(has_in_f(ci, fi) == z3.BoolVal(in_has, ctx=ctx))
                solver.add(req_in_f(ci, fi) == z3.BoolVal(f_name in tool.in_schema.required_fields, ctx=ctx))
                if in_has:
                    ty = type_id[tool.in_schema.field_types[f_name]]
                    solver.add(ty_in_f(ci, fi) == z3.IntVal(ty, ctx=ctx))
                    if tool.in_schema.field_types[f_name] == "num":
                        lo, hi = tool.in_schema.num_domains[f_name]
                        solver.add(lo_in_f(ci, fi) == z3.IntVal(lo, ctx=ctx))
                        solver.add(hi_in_f(ci, fi) == z3.IntVal(hi, ctx=ctx))

                out_has = f_name in tool.out_schema.fields
                solver.add(has_out_f(ci, fi) == z3.BoolVal(out_has, ctx=ctx))
                solver.add(req_out_f(ci, fi) == z3.BoolVal(f_name in tool.out_schema.required_fields, ctx=ctx))
                if out_has:
                    ty = type_id[tool.out_schema.field_types[f_name]]
                    solver.add(ty_out_f(ci, fi) == z3.IntVal(ty, ctx=ctx))
                    if tool.out_schema.field_types[f_name] == "num":
                        lo, hi = tool.out_schema.num_domains[f_name]
                        solver.add(lo_out_f(ci, fi) == z3.IntVal(lo, ctx=ctx))
                        solver.add(hi_out_f(ci, fi) == z3.IntVal(hi, ctx=ctx))

    for vi, v in enumerate(f_steps):
        cmax = instance.get_clr_max(v)
        for l_i, l_name in enumerate(instance.label_universe):
            solver.add(has_clrmax(z3.IntVal(vi, ctx=ctx), z3.IntVal(l_i, ctx=ctx)) == z3.BoolVal(l_name in cmax, ctx=ctx))

    for j1, j2 in conflict_pairs:
        solver.add(conflict_fn(z3.IntVal(j1, ctx=ctx), z3.IntVal(j2, ctx=ctx)) == z3.BoolVal(True, ctx=ctx))

    p_var = z3.Int("q_p", ctx=ctx)
    l_var = z3.Int("q_l", ctx=ctx)
    f_var = z3.Int("q_f", ctx=ctx)

    for vi, v in enumerate(f_steps):
        sv = z3.IntVal(vi, ctx=ctx)
        av = assign_fn(sv)
        pv = z3.IntVal(primary_idx_map[v], ctx=ctx)

        solver.add(av >= 0, av < n)
        solver.add(z3.Or([av == z3.IntVal(j, ctx=ctx) for j in range(n)]))

        add_tracked(f"comp:provenance_{v}", z3.BoolVal(v in v_sub, ctx=ctx))
        add_tracked(f"step_{v}:step_budget", z3.IntVal(instance.budget.step_budget.get(v, 1), ctx=ctx) >= 1)
        add_tracked(f"step_{v}:isolation", z3.And(in_cat(av), name_fn(av) != name_fn(pv)))

        if sm == "sig":
            add_tracked(f"step_{v}:schema_in", insig_fn(av) == insig_fn(pv))
            add_tracked(f"step_{v}:schema_out", outsig_fn(av) == outsig_fn(pv))
        else:
            # Draft v1.1 Def. 1 & §3.2:
            # Input contravariant: primary.in <=_sub cand.in  (F_in(c') <= F_in(t_v))
            add_tracked(
                f"step_{v}:schema_in",
                z3.ForAll(
                    [f_var],
                    z3.Implies(
                        z3.And(f_var >= 0, f_var < n_fields),
                        z3.And(
                            z3.Implies(has_in_f(av, f_var), has_in_f(pv, f_var)),
                            z3.Implies(req_in_f(av, f_var), req_in_f(pv, f_var)),
                            z3.Implies(
                                z3.And(has_in_f(pv, f_var), has_in_f(av, f_var)),
                                z3.And(
                                    ty_in_f(av, f_var) == ty_in_f(pv, f_var),
                                    z3.Implies(
                                        z3.And(
                                            ty_in_f(pv, f_var) == z3.IntVal(_NUM_TYPE_ID, ctx=ctx),
                                            ty_in_f(av, f_var) == z3.IntVal(_NUM_TYPE_ID, ctx=ctx),
                                        ),
                                        z3.And(
                                            lo_in_f(av, f_var) <= lo_in_f(pv, f_var),
                                            hi_in_f(av, f_var) >= hi_in_f(pv, f_var),
                                        ),
                                    ),
                                ),
                            ),
                        ),
                    ),
                ),
            )
            # Output covariant: cand.out <=_sub primary.out  (F_out(t_v) <= F_out(c'))
            add_tracked(
                f"step_{v}:schema_out",
                z3.ForAll(
                    [f_var],
                    z3.Implies(
                        z3.And(f_var >= 0, f_var < n_fields),
                        z3.And(
                            z3.Implies(has_out_f(pv, f_var), has_out_f(av, f_var)),
                            z3.Implies(req_out_f(pv, f_var), req_out_f(av, f_var)),
                            z3.Implies(
                                z3.And(has_out_f(pv, f_var), has_out_f(av, f_var)),
                                z3.And(
                                    ty_out_f(av, f_var) == ty_out_f(pv, f_var),
                                    z3.Implies(
                                        z3.And(
                                            ty_out_f(pv, f_var) == z3.IntVal(_NUM_TYPE_ID, ctx=ctx),
                                            ty_out_f(av, f_var) == z3.IntVal(_NUM_TYPE_ID, ctx=ctx),
                                        ),
                                        z3.And(
                                            lo_out_f(pv, f_var) <= lo_out_f(av, f_var),
                                            hi_out_f(av, f_var) <= hi_out_f(pv, f_var),
                                        ),
                                    ),
                                ),
                            ),
                        ),
                    ),
                ),
            )

        add_tracked(
            f"step_{v}:perm",
            z3.ForAll(
                [p_var],
                z3.Implies(z3.And(p_var >= 0, p_var < n_perms, has_perm(av, p_var)), has_perm(pv, p_var)),
            ),
        )
        if cm == "A":
            add_tracked(
                f"step_{v}:clr",
                z3.ForAll(
                    [l_var],
                    z3.Implies(z3.And(l_var >= 0, l_var < n_labels), has_clr(av, l_var) == has_clr(pv, l_var)),
                ),
            )
        else:
            add_tracked(
                f"step_{v}:clr",
                z3.ForAll(
                    [l_var],
                    z3.Implies(
                        z3.And(l_var >= 0, l_var < n_labels),
                        z3.And(
                            z3.Implies(has_clr(pv, l_var), has_clr(av, l_var)),
                            z3.Implies(has_clr(av, l_var), has_clrmax(sv, l_var)),
                        ),
                    ),
                ),
            )
        add_tracked(
            f"step_{v}:idem_ro",
            z3.Or(
                z3.And(is_ro(av), eff_fn(av) == 0),
                z3.And(is_idem(av), eff_fn(av) >= 0, eff_fn(av) <= 1),
            ),
        )

    for r in range(instance.cost_dim):
        terms = [cost_fns[r](assign_fn(z3.IntVal(vi, ctx=ctx))) for vi in range(len(f_steps))]
        add_tracked(f"global:budget_dim_{r}", z3.Sum(terms) <= z3.IntVal(instance.budget.global_budget[r], ctx=ctx))

    for i in range(len(f_steps)):
        for k_idx in range(i + 1, len(f_steps)):
            u, v = f_steps[i], f_steps[k_idx]
            au = assign_fn(z3.IntVal(i, ctx=ctx))
            av = assign_fn(z3.IntVal(k_idx, ctx=ctx))
            if conflict_pairs:
                add_tracked(f"comp:conflict_{u}_{v}", z3.Not(conflict_fn(au, av)))
            if instance.policy.uniq_reuse:
                add_tracked(f"comp:uniq_reuse_{u}_{v}", au != av)

    return _EncodedProblem(
        ctx=ctx,
        solver=solver,
        track_lits=track_lits,
        lit_to_label=lit_to_label,
        bitwidths=bw,
        variant=variant,
        fault_steps=f_steps,
        catalog_names=cat_names,
        quant_assign=assign_fn,
    )


def _decode_witness(enc: _EncodedProblem, model: z3.ModelRef) -> dict[str, str]:
    witness: dict[str, str] = {}
    if not enc.fault_steps:
        return witness
    n = len(enc.catalog_names)
    if enc.variant == "BV":
        assert enc.bv_x is not None
        for v in enc.fault_steps:
            for j in range(n):
                if z3.is_true(model.evaluate(enc.bv_x[(v, j)], model_completion=True)):
                    witness[v] = enc.catalog_names[j]
                    break
    elif enc.variant == "INT":
        assert enc.int_x is not None
        for v in enc.fault_steps:
            for j in range(n):
                val = model.evaluate(enc.int_x[(v, j)], model_completion=True)
                if val.as_long() == 1:
                    witness[v] = enc.catalog_names[j]
                    break
    else:
        assert enc.quant_assign is not None
        for vi, v in enumerate(enc.fault_steps):
            val = model.evaluate(enc.quant_assign(z3.IntVal(vi, ctx=enc.ctx)), model_completion=True)
            witness[v] = enc.catalog_names[val.as_long()]
    return witness


def _extract_mus_deletion(
    enc: _EncodedProblem,
    raw_core_labels: list[str],
    deadline: float,
) -> tuple[tuple[str, ...], float, bool]:
    """Deterministic Deletion-based MUS extraction (Draft v1.2 §4.3).

    Returns (mus_labels, mus_ms, extraction_timed_out). When a deletion probe hits
    the deadline or Z3 returns unknown, the label is conservatively retained and
    extraction_timed_out is marked True so callers classify the output as
    MUS-timeout-approx rather than strictly minimal MUS-verified.
    """
    t0 = time.perf_counter()
    work = sorted(set(raw_core_labels))
    extraction_timed_out = False
    for label in list(work):
        if label not in work:
            continue
        rem_ms = int((deadline - time.perf_counter()) * 1000.0)
        if rem_ms <= 5:
            extraction_timed_out = True
            break
        enc.solver.set("timeout", rem_ms)
        trial = [lb for lb in work if lb != label]
        trial_lits = [enc.track_lits[lb] for lb in trial]
        res = enc.solver.check(*trial_lits)
        if res == z3.unsat:
            sub_core = {enc.lit_to_label[str(c)] for c in enc.solver.unsat_core() if str(c) in enc.lit_to_label}
            work = sorted(lb for lb in trial if lb in sub_core) if sub_core else trial
        elif res != z3.sat:
            # Conservative retention on solver timeout/unknown (Draft v1.2 §4.3)
            extraction_timed_out = True
    mus_ms = (time.perf_counter() - t0) * 1000.0
    return tuple(work), mus_ms, extraction_timed_out


def verify_mus_minimality_status(
    instance: RecoveryInstance,
    fault_steps: Sequence[str],
    mus: Sequence[str],
    variant: VariantType = "BV",
    mode: Literal["A", "B"] | None = None,
    schema_mode: Literal["sig", "sub"] | None = None,
    timeout_ms: int = 30_000,
) -> Literal["MUS-verified", "MUS-timeout-approx", "MUS-failed"]:
    """Mechanically verify AC3 and classify result (Draft v1.2 §4.2–4.3).

    Default per-check timeout is aligned to 30,000 ms (matching primary solver timeout).
    Returns:
      - "MUS-verified": (1) H u MUS is UNSAT and (2) removing any single element is SAT.
      - "MUS-timeout-approx": at least one verification check returned unknown (timeout).
      - "MUS-failed": MUS is missing labels, SAT itself, or contains a provably redundant element.
    """
    per_check_ms = max(1, int(timeout_ms))
    enc = _build_encoded_pbr(
        instance, fault_steps, variant, mode=mode, schema_mode=schema_mode, timeout_ms=per_check_ms
    )
    enc.solver.set("timeout", per_check_ms)
    if not mus:
        r0 = enc.solver.check()
        if r0 == z3.unsat:
            return "MUS-verified"
        if r0 == z3.unknown:
            return "MUS-timeout-approx"
        return "MUS-failed"
    mus_lits = [enc.track_lits[lb] for lb in mus if lb in enc.track_lits]
    if len(mus_lits) != len(mus):
        return "MUS-failed"
    r_full = enc.solver.check(*mus_lits)
    if r_full == z3.unknown:
        return "MUS-timeout-approx"
    if r_full != z3.unsat:
        return "MUS-failed"
    for idx in range(len(mus_lits)):
        enc.solver.set("timeout", per_check_ms)
        subset = mus_lits[:idx] + mus_lits[idx + 1 :]
        r_sub = enc.solver.check(*subset)
        if r_sub == z3.unknown:
            return "MUS-timeout-approx"
        if r_sub != z3.sat:
            return "MUS-failed"
    return "MUS-verified"


def verify_mus_minimality(
    instance: RecoveryInstance,
    fault_steps: Sequence[str],
    mus: Sequence[str],
    variant: VariantType = "BV",
    mode: Literal["A", "B"] | None = None,
    schema_mode: Literal["sig", "sub"] | None = None,
    timeout_ms: int = 30_000,
) -> bool:
    """Boolean wrapper around verify_mus_minimality_status (aligned 30,000 ms timeout)."""
    return (
        verify_mus_minimality_status(
            instance,
            fault_steps,
            mus,
            variant=variant,
            mode=mode,
            schema_mode=schema_mode,
            timeout_ms=timeout_ms,
        )
        == "MUS-verified"
    )


def solve_pbr(
    instance: RecoveryInstance,
    fault_steps: Sequence[str],
    variant: VariantType = "BV",
    mode: Literal["A", "B"] | None = None,
    schema_mode: Literal["sig", "sub"] | None = None,
    timeout_ms: int = 30_000,
    compute_mus: bool = True,
    verify_mus: bool = False,
    query_label: QueryType = "PBR",
) -> SolveResult:
    """Solve PBR (or SSR when len(fault_steps) == 1) with BV, INT, or QUANT."""
    t_total0 = time.perf_counter()
    deadline = t_total0 + timeout_ms / 1000.0

    t_enc0 = time.perf_counter()
    enc = _build_encoded_pbr(
        instance,
        fault_steps,
        variant=variant,
        mode=mode,
        schema_mode=schema_mode,
        timeout_ms=timeout_ms,
    )
    encode_ms = (time.perf_counter() - t_enc0) * 1000.0

    rem_ms = max(1, int((deadline - time.perf_counter()) * 1000.0))
    enc.solver.set("timeout", rem_ms)
    all_lits = [enc.track_lits[k] for k in sorted(enc.track_lits.keys())]

    t_sol0 = time.perf_counter()
    res = enc.solver.check(*all_lits)
    solve_ms = (time.perf_counter() - t_sol0) * 1000.0
    stats = _extract_z3_stats(enc.solver)

    if res == z3.sat:
        witness = _decode_witness(enc, enc.solver.model())
        ok, _ = instance.verify_assignment(fault_steps, witness, mode=mode, schema_mode=schema_mode)
        total_ms = (time.perf_counter() - t_total0) * 1000.0
        return SolveResult(
            query=query_label,
            variant=variant,
            status="SAT",
            witness=witness,
            encode_ms=encode_ms,
            solve_ms=solve_ms,
            total_ms=total_ms,
            witness_verified=ok,
            mus_status="N/A",
            bitwidths=enc.bitwidths,
            stats=stats,
        )

    if res == z3.unsat:
        raw_core_labels = sorted(
            enc.lit_to_label[str(c)] for c in enc.solver.unsat_core() if str(c) in enc.lit_to_label
        )
        mus: tuple[str, ...] = tuple(raw_core_labels)
        mus_ms = 0.0
        extraction_timed_out = False
        if compute_mus and raw_core_labels:
            mus, mus_ms, extraction_timed_out = _extract_mus_deletion(enc, raw_core_labels, deadline)
        total_ms = (time.perf_counter() - t_total0) * 1000.0

        mus_ok: bool | None = None
        mus_status: MusStatusType
        if verify_mus:
            v_status = verify_mus_minimality_status(
                instance,
                fault_steps,
                mus,
                variant=variant,
                mode=mode,
                schema_mode=schema_mode,
                timeout_ms=timeout_ms,
            )
            if v_status == "MUS-verified":
                mus_status = "MUS-verified"
                mus_ok = True
            elif v_status == "MUS-timeout-approx":
                mus_status = "MUS-timeout-approx"
                mus_ok = None
            elif extraction_timed_out:
                # Deletion timed out and conservatively retained redundant label(s)
                mus_status = "MUS-timeout-approx"
                mus_ok = False
            else:
                mus_status = "MUS-failed"
                mus_ok = False
        elif compute_mus:
            mus_status = "MUS-timeout-approx" if extraction_timed_out else "MUS-verified"
        else:
            mus_status = "MUS-unverified"

        return SolveResult(
            query=query_label,
            variant=variant,
            status="UNSAT",
            raw_core=tuple(raw_core_labels),
            mus=mus,
            encode_ms=encode_ms,
            solve_ms=solve_ms,
            mus_ms=mus_ms,
            total_ms=total_ms,
            mus_minimality_verified=mus_ok,
            mus_status=mus_status,
            bitwidths=enc.bitwidths,
            stats=stats,
        )

    reason = enc.solver.reason_unknown()
    timed_out = ("timeout" in reason.lower()) or ("canceled" in reason.lower()) or (time.perf_counter() >= deadline)
    total_ms = (time.perf_counter() - t_total0) * 1000.0
    return SolveResult(
        query=query_label,
        variant=variant,
        status="TIMEOUT" if timed_out else "UNKNOWN",
        encode_ms=encode_ms,
        solve_ms=solve_ms,
        total_ms=total_ms,
        timed_out=timed_out,
        mus_status="N/A",
        bitwidths=enc.bitwidths,
        stats=stats,
    )


def solve_ssr(
    instance: RecoveryInstance,
    target_step: str | None = None,
    variant: VariantType = "BV",
    mode: Literal["A", "B"] | None = None,
    schema_mode: Literal["sig", "sub"] | None = None,
    timeout_ms: int = 30_000,
    compute_mus: bool = True,
    verify_mus: bool = False,
) -> SolveResult:
    """Solve Single-Step Recoverability (SSR, Q1)."""
    step = target_step or (instance.default_fault_steps[0] if instance.default_fault_steps else instance.plan.steps[0])
    return solve_pbr(
        instance,
        [step],
        variant=variant,
        mode=mode,
        schema_mode=schema_mode,
        timeout_ms=timeout_ms,
        compute_mus=compute_mus,
        verify_mus=verify_mus,
        query_label="SSR",
    )


def _solve_wfrk_quant_native(
    instance: RecoveryInstance,
    k: int,
    mode: Literal["A", "B"] | None,
    schema_mode: Literal["sig", "sub"] | None,
    timeout_ms: int,
    compute_mus: bool,
    verify_mus: bool,
) -> SolveResult:
    """Native AUFLIA existential-universal encoding for WFR-k (Draft §3.1)."""
    t0 = time.perf_counter()
    deadline = t0 + timeout_ms / 1000.0
    bw = compute_bitwidths(instance)
    steps = instance.plan.steps
    num_v = len(steps)
    eff_k = max(1, min(k, num_v))
    catalog = instance.catalog
    n = len(catalog)

    if not instance.plan.is_dag():
        return solve_pbr(
            instance,
            [steps[0]] if steps else [],
            variant="QUANT",
            mode=mode,
            schema_mode=schema_mode,
            timeout_ms=timeout_ms,
            compute_mus=compute_mus,
            verify_mus=verify_mus,
            query_label="WFRk",
        )
    if n == 0:
        f_min = (steps[0],) if steps else ()
        res = solve_pbr(
            instance,
            f_min,
            variant="QUANT",
            mode=mode,
            schema_mode=schema_mode,
            timeout_ms=timeout_ms,
            compute_mus=compute_mus,
            verify_mus=verify_mus,
            query_label="WFRk",
        )
        return SolveResult(**{**res.__dict__, "counterexample_faults": f_min})

    t_enc0 = time.perf_counter()
    ctx = z3.Context()
    solver = z3.SolverFor("AUFLIA", ctx=ctx)
    solver.set("random_seed", 0)
    solver.set("timeout", max(1, int(timeout_ms)))

    I = z3.IntSort(ctx=ctx)
    B = z3.BoolSort(ctx=ctx)
    step_ok_fn = z3.Function("StepOk", I, I, B)
    cost_fns = [z3.Function(f"WCost_{r}", I, I) for r in range(instance.cost_dim)]
    v_sub = instance.plan.allowed_sub_steps(instance.policy.allow_sub)

    for vi, v in enumerate(steps):
        v_allowed = (v in v_sub) and (instance.budget.step_budget.get(v, 1) >= 1)
        for j, c in enumerate(catalog):
            ok = v_allowed and instance.step_feasible(v, c, mode=mode, schema_mode=schema_mode)
            solver.add(step_ok_fn(z3.IntVal(vi, ctx=ctx), z3.IntVal(j, ctx=ctx)) == z3.BoolVal(ok, ctx=ctx))
    for j, c in enumerate(catalog):
        for r in range(instance.cost_dim):
            solver.add(cost_fns[r](z3.IntVal(j, ctx=ctx)) == z3.IntVal(c.cost[r], ctx=ctx))

    f_vars = [z3.Int(f"f_{i}", ctx=ctx) for i in range(eff_k)]
    for i in range(eff_k):
        solver.add(f_vars[i] >= 0, f_vars[i] < num_v)
        if i > 0:
            solver.add(f_vars[i - 1] < f_vars[i])

    c_vars = [z3.Int(f"c_{i}", ctx=ctx) for i in range(eff_k)]
    domain_guard = z3.And([z3.And(c_vars[i] >= 0, c_vars[i] < n) for i in range(eff_k)])

    name_to_idx = {c.name: j for j, c in enumerate(catalog)}
    conflict_pairs: list[tuple[int, int]] = []
    for a, b in sorted(instance.policy.normalized_conflict_pairs()):
        if a in name_to_idx and b in name_to_idx:
            ja, jb = name_to_idx[a], name_to_idx[b]
            conflict_pairs.append((ja, jb))
            conflict_pairs.append((jb, ja))

    psi_clauses: list[z3.BoolRef] = [step_ok_fn(f_vars[i], c_vars[i]) for i in range(eff_k)]
    for r in range(instance.cost_dim):
        psi_clauses.append(
            z3.Sum([cost_fns[r](c_vars[i]) for i in range(eff_k)])
            <= z3.IntVal(instance.budget.global_budget[r], ctx=ctx)
        )
    for i in range(eff_k):
        for j_i in range(i + 1, eff_k):
            if conflict_pairs:
                psi_clauses.append(
                    z3.Not(z3.Or([z3.And(c_vars[i] == j1, c_vars[j_i] == j2) for j1, j2 in conflict_pairs]))
                )
            if instance.policy.uniq_reuse:
                psi_clauses.append(c_vars[i] != c_vars[j_i])

    solver.add(z3.ForAll(c_vars, z3.Implies(domain_guard, z3.Not(z3.And(psi_clauses)))))
    encode_ms = (time.perf_counter() - t_enc0) * 1000.0

    rem_ms = max(1, int((deadline - time.perf_counter()) * 1000.0))
    solver.set("timeout", rem_ms)
    t_sol0 = time.perf_counter()
    res = solver.check()
    solve_ms = (time.perf_counter() - t_sol0) * 1000.0
    stats = _extract_z3_stats(solver)

    if res == z3.unsat:
        # Native AUFLIA proved no counterexample F exists; synthesize concrete Skolem
        # recovery assignments per maximal fault subset so the SAT witness is independently
        # checkable by pure-Python verify_wfrk (Theorem 4 / Lemma 1).
        wfrk_witness: dict[tuple[str, ...], dict[str, str]] = {}
        witness_complete = True
        for subset in itertools.combinations(steps, eff_k):
            rem_ms = max(1, int((deadline - time.perf_counter()) * 1000.0))
            sub_res = solve_pbr(
                instance,
                subset,
                variant="QUANT",
                mode=mode,
                schema_mode=schema_mode,
                timeout_ms=rem_ms,
                compute_mus=False,
                query_label="WFRk",
            )
            if sub_res.status != "SAT" or sub_res.witness is None:
                witness_complete = False
                break
            wfrk_witness[tuple(subset)] = dict(sub_res.witness)

        final_witness = wfrk_witness if witness_complete else None
        verified = verify_wfrk(
            instance,
            tuple(final_witness.keys()) if final_witness is not None else None,
            final_witness,
            k=k,
            mode=mode,
            schema_mode=schema_mode,
        )
        return SolveResult(
            query="WFRk",
            variant="QUANT",
            status="SAT",
            wfrk_witness=final_witness,
            encode_ms=encode_ms,
            solve_ms=solve_ms,
            total_ms=(time.perf_counter() - t0) * 1000.0,
            witness_verified=verified,
            bitwidths=bw,
            stats=stats,
        )

    if res == z3.sat:
        model = solver.model()
        f_star = [steps[model.evaluate(fv, model_completion=True).as_long()] for fv in f_vars]
        t_mus0 = time.perf_counter()
        f_min = list(f_star)
        if len(f_min) > 1:
            for s_name in list(f_min):
                if len(f_min) <= 1:
                    break
                rem_ms = int((deadline - time.perf_counter()) * 1000.0)
                if rem_ms <= 5:
                    break
                trial = [x for x in f_min if x != s_name]
                sub_res = solve_pbr(
                    instance,
                    trial,
                    variant="QUANT",
                    mode=mode,
                    schema_mode=schema_mode,
                    timeout_ms=rem_ms,
                    compute_mus=False,
                )
                if sub_res.status == "UNSAT":
                    f_min = trial
        rem_ms = max(1, int((deadline - time.perf_counter()) * 1000.0))
        mus_res = solve_pbr(
            instance,
            f_min,
            variant="QUANT",
            mode=mode,
            schema_mode=schema_mode,
            timeout_ms=rem_ms,
            compute_mus=compute_mus,
            verify_mus=verify_mus,
            query_label="WFRk",
        )
        mus_ms = (time.perf_counter() - t_mus0) * 1000.0
        return SolveResult(
            query="WFRk",
            variant="QUANT",
            status="UNSAT",
            counterexample_faults=tuple(f_min),
            raw_core=mus_res.raw_core,
            mus=mus_res.mus,
            encode_ms=encode_ms,
            solve_ms=solve_ms,
            mus_ms=mus_ms,
            total_ms=(time.perf_counter() - t0) * 1000.0,
            mus_minimality_verified=mus_res.mus_minimality_verified,
            mus_status=mus_res.mus_status,
            bitwidths=bw,
            stats=stats,
        )

    reason = solver.reason_unknown()
    timed_out = ("timeout" in reason.lower()) or ("canceled" in reason.lower()) or (time.perf_counter() >= deadline)
    return SolveResult(
        query="WFRk",
        variant="QUANT",
        status="TIMEOUT" if timed_out else "UNKNOWN",
        encode_ms=encode_ms,
        solve_ms=solve_ms,
        total_ms=(time.perf_counter() - t0) * 1000.0,
        timed_out=timed_out,
        bitwidths=bw,
        stats=stats,
    )


def solve_wfrk(
    instance: RecoveryInstance,
    k: int = 2,
    variant: VariantType = "BV",
    mode: Literal["A", "B"] | None = None,
    schema_mode: Literal["sig", "sub"] | None = None,
    timeout_ms: int = 30_000,
    compute_mus: bool = True,
    verify_mus: bool = False,
    wfrk_strategy: Literal["auto", "bounded", "native"] = "auto",
) -> SolveResult:
    """Solve Worst-Case k-Fault Recoverability (WFR-k, Q3).

    ``k == 0`` is the useful boundary extension of Draft v1.2 Q3: the only
    fault set is empty, so recoverability is exactly plan acyclicity.  For
    ``k > |V|`` the effective order is ``|V|``.  Negative orders are invalid.

    The native AUFLIA path searches for the negation of WFR-k,
    ``exists F, |F| = k: forall theta: not Psi(F, theta)``, and therefore
    reverses the SAT/UNSAT result returned by Z3.
    """
    if k < 0:
        raise ValueError(f"WFR-k requires k >= 0, got {k}")

    # Handle the empty-fault boundary before dispatch.  Previously the native
    # QUANT path silently promoted k=0 to k=1, disagreeing with BV/INT and the
    # brute-force oracle.
    if k == 0 or not instance.plan.steps:
        t0 = time.perf_counter()
        ok = instance.plan.is_dag()
        wfrk_witness: dict[tuple[str, ...], dict[str, str]] | None = {(): {}} if ok else None
        verified = (
            verify_wfrk(
                instance,
                ((),),
                wfrk_witness,
                k=k,
                mode=mode,
                schema_mode=schema_mode,
            )
            if ok
            else None
        )
        return SolveResult(
            query="WFRk",
            variant=variant,
            status="SAT" if ok else "UNSAT",
            wfrk_witness=wfrk_witness,
            mus=() if ok else ("global:dag_acyclic",),
            mus_status="N/A" if ok else "MUS-verified",
            witness_verified=verified,
            total_ms=(time.perf_counter() - t0) * 1000.0,
            bitwidths=compute_bitwidths(instance),
        )

    use_native = variant == "QUANT" and wfrk_strategy in ("auto", "native")
    if use_native:
        return _solve_wfrk_quant_native(
            instance,
            k=k,
            mode=mode,
            schema_mode=schema_mode,
            timeout_ms=timeout_ms,
            compute_mus=compute_mus,
            verify_mus=verify_mus,
        )

    t0 = time.perf_counter()
    deadline = t0 + timeout_ms / 1000.0
    bw = compute_bitwidths(instance)
    steps = instance.plan.steps
    eff_k = min(k, len(steps))
    total_encode = 0.0
    total_solve = 0.0
    agg_stats = {"conflicts": 0, "decisions": 0, "propagations": 0}
    wfrk_witness: dict[tuple[str, ...], dict[str, str]] = {}

    for subset in itertools.combinations(steps, eff_k):
        rem_ms = int((deadline - time.perf_counter()) * 1000.0)
        if rem_ms <= 5:
            return SolveResult(
                query="WFRk",
                variant=variant,
                status="TIMEOUT",
                encode_ms=total_encode,
                solve_ms=total_solve,
                total_ms=(time.perf_counter() - t0) * 1000.0,
                timed_out=True,
                bitwidths=bw,
                stats=agg_stats,
            )
        sub_res = solve_pbr(
            instance,
            subset,
            variant=variant,
            mode=mode,
            schema_mode=schema_mode,
            timeout_ms=rem_ms,
            compute_mus=False,
            query_label="WFRk",
        )
        total_encode += sub_res.encode_ms
        total_solve += sub_res.solve_ms
        for key in agg_stats:
            agg_stats[key] += sub_res.stats.get(key, 0)

        if sub_res.status in ("TIMEOUT", "UNKNOWN"):
            return SolveResult(
                query="WFRk",
                variant=variant,
                status=sub_res.status,
                encode_ms=total_encode,
                solve_ms=total_solve,
                total_ms=(time.perf_counter() - t0) * 1000.0,
                timed_out=sub_res.timed_out,
                bitwidths=bw,
                stats=agg_stats,
            )

        if sub_res.status == "UNSAT":
            t_mus0 = time.perf_counter()
            f_min = list(subset)
            if len(f_min) > 1:
                for s_name in list(f_min):
                    if len(f_min) <= 1:
                        break
                    rem_ms = int((deadline - time.perf_counter()) * 1000.0)
                    if rem_ms <= 5:
                        break
                    trial = [x for x in f_min if x != s_name]
                    check_r = solve_pbr(
                        instance,
                        trial,
                        variant=variant,
                        mode=mode,
                        schema_mode=schema_mode,
                        timeout_ms=rem_ms,
                        compute_mus=False,
                    )
                    if check_r.status == "UNSAT":
                        f_min = trial
            rem_ms = max(1, int((deadline - time.perf_counter()) * 1000.0))
            mus_res = solve_pbr(
                instance,
                f_min,
                variant=variant,
                mode=mode,
                schema_mode=schema_mode,
                timeout_ms=rem_ms,
                compute_mus=compute_mus,
                verify_mus=verify_mus,
                query_label="WFRk",
            )
            mus_ms = (time.perf_counter() - t_mus0) * 1000.0
            return SolveResult(
                query="WFRk",
                variant=variant,
                status="UNSAT",
                counterexample_faults=tuple(f_min),
                raw_core=mus_res.raw_core,
                mus=mus_res.mus,
                encode_ms=total_encode,
                solve_ms=total_solve,
                mus_ms=mus_ms,
                total_ms=(time.perf_counter() - t0) * 1000.0,
                mus_minimality_verified=mus_res.mus_minimality_verified,
                mus_status=mus_res.mus_status,
                bitwidths=bw,
                stats=agg_stats,
            )
        if sub_res.witness is not None:
            wfrk_witness[tuple(subset)] = dict(sub_res.witness)

    verified = verify_wfrk(
        instance,
        tuple(wfrk_witness.keys()),
        wfrk_witness,
        k=k,
        mode=mode,
        schema_mode=schema_mode,
    )
    return SolveResult(
        query="WFRk",
        variant=variant,
        status="SAT",
        wfrk_witness=wfrk_witness,
        encode_ms=total_encode,
        solve_ms=total_solve,
        total_ms=(time.perf_counter() - t0) * 1000.0,
        witness_verified=verified,
        bitwidths=bw,
        stats=agg_stats,
    )


def solve(
    instance: RecoveryInstance,
    query: QueryType = "PBR",
    variant: VariantType = "BV",
    fault_steps: Sequence[str] | None = None,
    k: int = 2,
    mode: Literal["A", "B"] | None = None,
    schema_mode: Literal["sig", "sub"] | None = None,
    timeout_ms: int = 30_000,
    compute_mus: bool = True,
    verify_mus: bool = False,
) -> SolveResult:
    """Unified entry point dispatching SSR, PBR, or WFRk."""
    if query == "SSR":
        step = fault_steps[0] if fault_steps else None
        return solve_ssr(
            instance,
            target_step=step,
            variant=variant,
            mode=mode,
            schema_mode=schema_mode,
            timeout_ms=timeout_ms,
            compute_mus=compute_mus,
            verify_mus=verify_mus,
        )
    if query == "PBR":
        f_steps = tuple(fault_steps) if fault_steps is not None else (
            instance.default_fault_steps or instance.plan.steps
        )
        return solve_pbr(
            instance,
            f_steps,
            variant=variant,
            mode=mode,
            schema_mode=schema_mode,
            timeout_ms=timeout_ms,
            compute_mus=compute_mus,
            verify_mus=verify_mus,
            query_label="PBR",
        )
    if query == "WFRk":
        return solve_wfrk(
            instance,
            k=k,
            variant=variant,
            mode=mode,
            schema_mode=schema_mode,
            timeout_ms=timeout_ms,
            compute_mus=compute_mus,
            verify_mus=verify_mus,
        )
    raise ValueError(f"Unsupported query: {query}")
