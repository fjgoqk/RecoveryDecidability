"""Data model, pure-Python oracle/verifier, real anchors, and instance generator for P8."""

from __future__ import annotations

import itertools
import random
import time
from collections import deque
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Literal, Mapping, Sequence

DEFAULT_PERMS: tuple[str, ...] = ("FILESYSTEM", "NETWORK", "DATABASE", "EXECUTION")
DEFAULT_LABELS: tuple[str, ...] = ("PUBLIC", "INTERNAL", "PII", "SECRET")
DEFAULT_FIELDS: tuple[str, ...] = (
    "user_id",
    "query",
    "amount",
    "latency_ms",
    "score",
    "status",
    "region",
    "timestamp",
)
FIELD_TYPES_DOMAIN: tuple[str, ...] = ("num", "str", "bool", "enum")


class EffectType(str, Enum):
    """Side-effect classification for tool contracts (Draft v1.2 Def. 2)."""

    READ_ONLY = "READ_ONLY"
    IDEMPOTENT_WRITE = "IDEMPOTENT_WRITE"
    NON_IDEMPOTENT_WRITE = "NON_IDEMPOTENT_WRITE"
    EXTERNAL_NOTIFY = "EXTERNAL_NOTIFY"
    FINANCIAL = "FINANCIAL"


# Canonical 5-value enum codes for SMT encoding (Draft v1.2 §3.1 & §3.3, W_eff = 3).
EFFECT_TO_INT: dict[EffectType, int] = {
    EffectType.READ_ONLY: 0,
    EffectType.IDEMPOTENT_WRITE: 1,
    EffectType.NON_IDEMPOTENT_WRITE: 2,
    EffectType.EXTERNAL_NOTIFY: 3,
    EffectType.FINANCIAL: 4,
}


@dataclass(frozen=True)
class SchemaSpec:
    """Normalized tool input/output schema (Draft v1.2 Def. 1).

    Models tau = (sig, F_tau, F_tau^req, ty_tau, dom_tau) under open-record
    structural subtyping (width + depth, Pierce 2002) with scaled signed
    integer intervals for numeric fields.
    """

    sig: str
    fields: frozenset[str] = field(default_factory=frozenset)
    required_fields: frozenset[str] = field(default_factory=frozenset)
    field_types: dict[str, str] = field(default_factory=dict)
    num_domains: dict[str, tuple[int, int]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.required_fields.issubset(self.fields):
            raise ValueError(
                f"required_fields {self.required_fields} must be a subset of fields {self.fields}"
            )
        for f_name in self.fields:
            if f_name not in self.field_types:
                raise ValueError(f"Missing field_type for field '{f_name}'")
            if self.field_types[f_name] == "num":
                if f_name not in self.num_domains:
                    raise ValueError(f"Missing numeric domain for num field '{f_name}'")
                lo, hi = self.num_domains[f_name]
                if lo > hi:
                    raise ValueError(f"Invalid numeric domain [{lo}, {hi}] for field '{f_name}'")

    def is_subtype_of(self, other: SchemaSpec) -> bool:
        """Open-record structural subtyping: self <=_sub other (Draft v1.2 Def. 1).

        Holds iff:
        1. Declared field coverage (width subtyping): F_other <= F_self
        2. Required field coverage: F_other^req <= F_self^req
        3. Depth base-type equality on common declared fields F_self & F_other:
           forall f in F_self & F_other, ty_self(f) == ty_other(f)
        4. Depth numeric interval inclusion on common declared num fields:
           forall f in F_self & F_other with ty_self(f) == ty_other(f) == num,
           [l_self(f), u_self(f)] <= [l_other(f), u_other(f)]
        Never accesses field_types or num_domains on undeclared fields.
        """
        # 1. Declared field coverage (width subtyping): F_other <= F_self
        if not other.fields.issubset(self.fields):
            return False
        # 2. Required field coverage: F_other^req <= F_self^req
        if not other.required_fields.issubset(self.required_fields):
            return False
        # 3 & 4. Depth base-type equality & numeric interval inclusion over F_self & F_other
        for f_name in self.fields & other.fields:
            ty_self = self.field_types[f_name]
            ty_other = other.field_types[f_name]
            if ty_self != ty_other:
                return False
            if ty_self == "num" and ty_other == "num":
                l1, u1 = self.num_domains[f_name]
                l2, u2 = other.num_domains[f_name]
                if not (l2 <= l1 and u1 <= u2):
                    return False
        return True

    def to_dict(self) -> dict[str, Any]:
        return {
            "sig": self.sig,
            "fields": sorted(self.fields),
            "required_fields": sorted(self.required_fields),
            "field_types": dict(sorted(self.field_types.items())),
            "num_domains": {k: [v[0], v[1]] for k, v in sorted(self.num_domains.items())},
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> SchemaSpec:
        return cls(
            sig=str(data["sig"]),
            fields=frozenset(data.get("fields", ())),
            required_fields=frozenset(data.get("required_fields", ())),
            field_types={str(k): str(v) for k, v in data.get("field_types", {}).items()},
            num_domains={
                str(k): (int(v[0]), int(v[1])) for k, v in data.get("num_domains", {}).items()
            },
        )


@dataclass(frozen=True)
class ToolContract:
    """Structured tool contract K(c) (Draft v1.2 Def. 2).

    Note: Consistent with C-Iso defensive checking (Draft v1.2 Def. 4),
    construction permits drifted (eff, ro, idem) declarations so that
    static verification and SMT solvers can directly detect and reject
    configuration drift via Phi_idem_ro(c').
    """

    name: str
    in_schema: SchemaSpec
    out_schema: SchemaSpec
    clearance: frozenset[str]
    permissions: frozenset[str]
    effect: EffectType
    idempotent: bool
    read_only: bool
    cost: tuple[int, ...] = (1,)

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("Tool name must be non-empty")
        if not self.cost or any(c < 1 for c in self.cost):
            raise ValueError(f"Tool {self.name} cost must be non-empty positive integers: {self.cost}")

    def is_effect_consistent(self) -> bool:
        """Check Draft v1.2 Def. 2 well-formedness axiom for (ro, idem, eff)."""
        if self.read_only and self.effect != EffectType.READ_ONLY:
            return False
        if self.idempotent and self.effect not in (
            EffectType.READ_ONLY,
            EffectType.IDEMPOTENT_WRITE,
        ):
            return False
        return True

    def satisfies_idem_ro(self) -> bool:
        """Evaluate Phi_idem_ro(c) with explicit eff(c) linkage (Draft v1.2 Def. 4)."""
        return (self.read_only and self.effect == EffectType.READ_ONLY) or (
            self.idempotent and self.effect in (EffectType.READ_ONLY, EffectType.IDEMPOTENT_WRITE)
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "in_schema": self.in_schema.to_dict(),
            "out_schema": self.out_schema.to_dict(),
            "clearance": sorted(self.clearance),
            "permissions": sorted(self.permissions),
            "effect": self.effect.value,
            "idempotent": self.idempotent,
            "read_only": self.read_only,
            "cost": list(self.cost),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ToolContract:
        return cls(
            name=str(data["name"]),
            in_schema=SchemaSpec.from_dict(data["in_schema"]),
            out_schema=SchemaSpec.from_dict(data["out_schema"]),
            clearance=frozenset(data["clearance"]),
            permissions=frozenset(data["permissions"]),
            effect=EffectType(data["effect"]),
            idempotent=bool(data["idempotent"]),
            read_only=bool(data["read_only"]),
            cost=tuple(int(x) for x in data["cost"]),
        )


@dataclass(frozen=True)
class PlanDAG:
    """Frozen plan directed graph G = (V, E) (Draft Def. 2)."""

    steps: tuple[str, ...]
    edges: tuple[tuple[str, str], ...] = ()

    def __post_init__(self) -> None:
        step_set = set(self.steps)
        if len(step_set) != len(self.steps):
            raise ValueError("Duplicate step names in PlanDAG")
        for u, v in self.edges:
            if u not in step_set or v not in step_set:
                raise ValueError(f"Edge ({u}, {v}) references unknown step")

    def is_dag(self) -> bool:
        """Check acyclicity via Kahn's topological sort in O(|V| + |E|)."""
        indeg: dict[str, int] = {v: 0 for v in self.steps}
        adj: dict[str, list[str]] = {v: [] for v in self.steps}
        for u, v in self.edges:
            adj[u].append(v)
            indeg[v] += 1
        q = deque(v for v, d in indeg.items() if d == 0)
        visited = 0
        while q:
            u = q.popleft()
            visited += 1
            for w in adj[u]:
                indeg[w] -= 1
                if indeg[w] == 0:
                    q.append(w)
        return visited == len(self.steps)

    def allowed_sub_steps(self, allow_sub: Mapping[str, bool]) -> frozenset[str]:
        """Compute V_sub = {v in V | forall w, v ->* w => allow_sub(w) == True}."""
        rev_adj: dict[str, list[str]] = {v: [] for v in self.steps}
        for u, v in self.edges:
            rev_adj[v].append(u)
        forbidden: set[str] = {v for v in self.steps if not allow_sub.get(v, True)}
        q = deque(forbidden)
        while q:
            w = q.popleft()
            for u in rev_adj[w]:
                if u not in forbidden:
                    forbidden.add(u)
                    q.append(u)
        return frozenset(v for v in self.steps if v not in forbidden)

    def to_dict(self) -> dict[str, Any]:
        return {"steps": list(self.steps), "edges": [[u, v] for u, v in self.edges]}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> PlanDAG:
        return cls(
            steps=tuple(str(s) for s in data["steps"]),
            edges=tuple((str(u), str(v)) for u, v in data.get("edges", ())),
        )


@dataclass(frozen=True)
class BudgetSpec:
    """Step-level and d-dimensional global recovery budgets B = (b, B)."""

    step_budget: dict[str, int]
    global_budget: tuple[int, ...]

    def __post_init__(self) -> None:
        for v, bv in self.step_budget.items():
            if bv < 0:
                raise ValueError(f"Negative step budget for {v}: {bv}")
        if not self.global_budget or any(b < 0 for b in self.global_budget):
            raise ValueError(f"Global budget must be non-empty non-negative: {self.global_budget}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "step_budget": dict(sorted(self.step_budget.items())),
            "global_budget": list(self.global_budget),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> BudgetSpec:
        return cls(
            step_budget={str(k): int(v) for k, v in data["step_budget"].items()},
            global_budget=tuple(int(x) for x in data["global_budget"]),
        )


@dataclass(frozen=True)
class PolicySpec:
    """Compositional policy and Mode B clearance upper bounds Pi."""

    conflicts: frozenset[tuple[str, str]] = field(default_factory=frozenset)
    uniq_reuse: bool = False
    allow_sub: dict[str, bool] = field(default_factory=dict)
    clr_max: dict[str, frozenset[str]] = field(default_factory=dict)

    def normalized_conflict_pairs(self) -> set[tuple[str, str]]:
        """Return canonical unordered pairs (a, b) with a < b (irreflexive, symmetric)."""
        pairs: set[tuple[str, str]] = set()
        for a, b in self.conflicts:
            if a == b:
                continue
            pairs.add((a, b) if a < b else (b, a))
        return pairs

    def has_conflict(self, name_a: str, name_b: str) -> bool:
        if name_a == name_b:
            return False
        return (name_a, name_b) in self.conflicts or (name_b, name_a) in self.conflicts

    def to_dict(self) -> dict[str, Any]:
        return {
            "conflicts": [list(p) for p in sorted(self.normalized_conflict_pairs())],
            "uniq_reuse": self.uniq_reuse,
            "allow_sub": dict(sorted(self.allow_sub.items())),
            "clr_max": {k: sorted(v) for k, v in sorted(self.clr_max.items())},
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> PolicySpec:
        raw_conflicts: set[tuple[str, str]] = set()
        for pair in data.get("conflicts", ()):
            a, b = str(pair[0]), str(pair[1])
            if a != b:
                raw_conflicts.add((a, b))
                raw_conflicts.add((b, a))
        return cls(
            conflicts=frozenset(raw_conflicts),
            uniq_reuse=bool(data.get("uniq_reuse", False)),
            allow_sub={str(k): bool(v) for k, v in data.get("allow_sub", {}).items()},
            clr_max={str(k): frozenset(v) for k, v in data.get("clr_max", {}).items()},
        )


@dataclass(frozen=True)
class RecoveryInstance:
    """Constrained recovery system instance I = (G, mu, R, K, B, Pi) (Draft Def. 2)."""

    plan: PlanDAG
    primary_map: dict[str, ToolContract]
    catalog: tuple[ToolContract, ...]
    budget: BudgetSpec
    policy: PolicySpec
    perm_universe: tuple[str, ...] = DEFAULT_PERMS
    label_universe: tuple[str, ...] = DEFAULT_LABELS
    field_universe: tuple[str, ...] = DEFAULT_FIELDS
    schema_mode: Literal["sig", "sub"] = "sub"
    clearance_mode: Literal["A", "B"] = "B"
    name: str = ""
    default_fault_steps: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        for v in self.plan.steps:
            if v not in self.primary_map:
                raise ValueError(f"Step '{v}' missing from primary_map")
        d = len(self.budget.global_budget)
        for v, tool in self.primary_map.items():
            if len(tool.cost) != d:
                raise ValueError(
                    f"Primary tool '{tool.name}' cost dim {len(tool.cost)} != global budget dim {d}"
                )
        seen_cat: set[str] = set()
        for tool in self.catalog:
            if tool.name in seen_cat:
                raise ValueError(f"Duplicate catalog tool name: '{tool.name}'")
            seen_cat.add(tool.name)
            if len(tool.cost) != d:
                raise ValueError(
                    f"Catalog tool '{tool.name}' cost dim {len(tool.cost)} != global budget dim {d}"
                )

    @property
    def cost_dim(self) -> int:
        return len(self.budget.global_budget)

    def catalog_by_name(self) -> dict[str, ToolContract]:
        return {c.name: c for c in self.catalog}

    def get_clr_max(self, step: str) -> frozenset[str]:
        if step in self.policy.clr_max:
            return self.policy.clr_max[step]
        return self.primary_map[step].clearance

    def check_schema_compat(
        self,
        primary: ToolContract,
        cand: ToolContract,
        schema_mode: Literal["sig", "sub"] | None = None,
    ) -> tuple[bool, bool]:
        """Check input and output schema compatibility (Draft Def. 1)."""
        sm = schema_mode or self.schema_mode
        if sm == "sig":
            return (
                cand.in_schema.sig == primary.in_schema.sig,
                cand.out_schema.sig == primary.out_schema.sig,
            )
        if sm == "sub":
            # Input contravariant: primary.in <=_sub cand.in
            # Output covariant: cand.out <=_sub primary.out
            return (
                primary.in_schema.is_subtype_of(cand.in_schema),
                cand.out_schema.is_subtype_of(primary.out_schema),
            )
        raise ValueError(f"Unsupported schema_mode: {sm}")

    def check_clearance(
        self,
        step: str,
        cand: ToolContract,
        mode: Literal["A", "B"] | None = None,
    ) -> bool:
        """Check clearance predicate under Mode A (exact) or Mode B (Denning interval)."""
        cm = mode or self.clearance_mode
        t_v = self.primary_map[step]
        if cm == "A":
            return cand.clearance == t_v.clearance
        if cm == "B":
            c_max = self.get_clr_max(step)
            return t_v.clearance.issubset(cand.clearance) and cand.clearance.issubset(c_max)
        raise ValueError(f"Unsupported clearance mode: {cm}")

    def check_step_details(
        self,
        step: str,
        cand: ToolContract,
        mode: Literal["A", "B"] | None = None,
        schema_mode: Literal["sig", "sub"] | None = None,
    ) -> dict[str, bool]:
        """Evaluate every single-step contract clause Phi_step(v, c') (Draft v1.2 Def. 4)."""
        t_v = self.primary_map[step]
        in_ok, out_ok = self.check_schema_compat(t_v, cand, schema_mode=schema_mode)
        return {
            "isolation": cand.name != t_v.name,
            "schema_in": in_ok,
            "schema_out": out_ok,
            "perm": cand.permissions.issubset(t_v.permissions),
            "clr": self.check_clearance(step, cand, mode=mode),
            "idem_ro": cand.satisfies_idem_ro(),
        }

    def step_feasible(
        self,
        step: str,
        cand: ToolContract,
        mode: Literal["A", "B"] | None = None,
        schema_mode: Literal["sig", "sub"] | None = None,
    ) -> bool:
        return all(self.check_step_details(step, cand, mode=mode, schema_mode=schema_mode).values())

    def verify_assignment(
        self,
        fault_steps: Sequence[str],
        assignment: Mapping[str, str],
        mode: Literal["A", "B"] | None = None,
        schema_mode: Literal["sig", "sub"] | None = None,
    ) -> tuple[bool, list[str]]:
        """Independent pure-Python verifier for Psi(I, F, theta) (Draft Def. 5)."""
        errors: list[str] = []
        if not self.plan.is_dag():
            errors.append("global:dag_acyclic")
        v_sub = self.plan.allowed_sub_steps(self.policy.allow_sub)
        cat_map = self.catalog_by_name()

        if set(assignment.keys()) != set(fault_steps):
            errors.append(
                f"assignment domain mismatch: expected {sorted(fault_steps)}, got {sorted(assignment.keys())}"
            )
            return False, errors

        totals = [0] * self.cost_dim
        for v in fault_steps:
            if v not in v_sub:
                errors.append(f"comp:provenance_{v}")
            if self.budget.step_budget.get(v, 1) < 1:
                errors.append(f"step_{v}:step_budget")
            cname = assignment[v]
            if cname not in cat_map:
                errors.append(f"step_{v}:not_in_catalog({cname})")
                continue
            cand = cat_map[cname]
            details = self.check_step_details(v, cand, mode=mode, schema_mode=schema_mode)
            for k, ok in details.items():
                if not ok:
                    errors.append(f"step_{v}:{k}")
            for r in range(self.cost_dim):
                totals[r] += cand.cost[r]

        for r in range(self.cost_dim):
            if totals[r] > self.budget.global_budget[r]:
                errors.append(
                    f"global:budget_dim_{r}({totals[r]}>{self.budget.global_budget[r]})"
                )

        fault_list = list(fault_steps)
        for i in range(len(fault_list)):
            for j in range(i + 1, len(fault_list)):
                u, v = fault_list[i], fault_list[j]
                cu, cv = assignment[u], assignment[v]
                if self.policy.has_conflict(cu, cv):
                    errors.append(f"comp:conflict_{u}_{v}({cu},{cv})")
                if self.policy.uniq_reuse and cu == cv:
                    errors.append(f"comp:uniq_reuse({u},{v},{cu})")

        return len(errors) == 0, errors

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "plan": self.plan.to_dict(),
            "primary_map": {k: v.to_dict() for k, v in sorted(self.primary_map.items())},
            "catalog": [c.to_dict() for c in self.catalog],
            "budget": self.budget.to_dict(),
            "policy": self.policy.to_dict(),
            "perm_universe": list(self.perm_universe),
            "label_universe": list(self.label_universe),
            "field_universe": list(self.field_universe),
            "schema_mode": self.schema_mode,
            "clearance_mode": self.clearance_mode,
            "default_fault_steps": list(self.default_fault_steps),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> RecoveryInstance:
        return cls(
            name=str(data.get("name", "")),
            plan=PlanDAG.from_dict(data["plan"]),
            primary_map={
                str(k): ToolContract.from_dict(v) for k, v in data["primary_map"].items()
            },
            catalog=tuple(ToolContract.from_dict(c) for c in data["catalog"]),
            budget=BudgetSpec.from_dict(data["budget"]),
            policy=PolicySpec.from_dict(data["policy"]),
            perm_universe=tuple(data.get("perm_universe", DEFAULT_PERMS)),
            label_universe=tuple(data.get("label_universe", DEFAULT_LABELS)),
            field_universe=tuple(data.get("field_universe", DEFAULT_FIELDS)),
            schema_mode=data.get("schema_mode", "sub"),
            clearance_mode=data.get("clearance_mode", "B"),
            default_fault_steps=tuple(data.get("default_fault_steps", ())),
        )


# ---------------------------------------------------------------------------
# Independent Pure-Python Brute-Force Oracle (AC1 golden reference)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class OracleResult:
    """Result from the independent pure-Python brute-force oracle."""

    status: Literal["SAT", "UNSAT", "TIMEOUT"]
    witness: dict[str, str] | None = None
    wfrk_witness: dict[tuple[str, ...], dict[str, str]] | None = None
    counterexample_faults: tuple[str, ...] | None = None
    feasible_count: int = 0
    elapsed_ms: float = 0.0


def bruteforce_solve_ssr(
    instance: RecoveryInstance,
    target_step: str,
    mode: Literal["A", "B"] | None = None,
    schema_mode: Literal["sig", "sub"] | None = None,
) -> OracleResult:
    """Exact exhaustive solver for SSR (Q1)."""
    t0 = time.perf_counter()
    first_witness: dict[str, str] | None = None
    count = 0
    for cand in instance.catalog:
        ok, _ = instance.verify_assignment(
            [target_step], {target_step: cand.name}, mode=mode, schema_mode=schema_mode
        )
        if ok:
            count += 1
            if first_witness is None:
                first_witness = {target_step: cand.name}
    elapsed = (time.perf_counter() - t0) * 1000.0
    if first_witness is not None:
        return OracleResult("SAT", witness=first_witness, feasible_count=count, elapsed_ms=elapsed)
    return OracleResult("UNSAT", elapsed_ms=elapsed)


def bruteforce_solve_pbr(
    instance: RecoveryInstance,
    fault_steps: Sequence[str],
    mode: Literal["A", "B"] | None = None,
    schema_mode: Literal["sig", "sub"] | None = None,
    timeout_ms: int = 30_000,
) -> OracleResult:
    """Exact backtracking oracle for PBR (Q2), zero Z3 dependency."""
    t0 = time.perf_counter()
    deadline = t0 + timeout_ms / 1000.0

    if not instance.plan.is_dag():
        return OracleResult("UNSAT", elapsed_ms=(time.perf_counter() - t0) * 1000.0)
    v_sub = instance.plan.allowed_sub_steps(instance.policy.allow_sub)
    for v in fault_steps:
        if v not in v_sub or instance.budget.step_budget.get(v, 1) < 1:
            return OracleResult("UNSAT", elapsed_ms=(time.perf_counter() - t0) * 1000.0)

    fault_list = list(fault_steps)
    if not fault_list:
        return OracleResult("SAT", witness={}, elapsed_ms=(time.perf_counter() - t0) * 1000.0)

    # Pre-filter single-step feasible candidates (purely sound pruning)
    cands_per_step: list[list[ToolContract]] = []
    for v in fault_list:
        feas = [
            c
            for c in instance.catalog
            if instance.step_feasible(v, c, mode=mode, schema_mode=schema_mode)
            and all(c.cost[r] <= instance.budget.global_budget[r] for r in range(instance.cost_dim))
        ]
        if not feas:
            return OracleResult("UNSAT", elapsed_ms=(time.perf_counter() - t0) * 1000.0)
        cands_per_step.append(feas)

    chosen: list[ToolContract | None] = [None] * len(fault_list)
    used_names: set[str] = set()
    running_cost = [0] * instance.cost_dim
    d = instance.cost_dim
    budget = instance.budget.global_budget
    timed_out = False

    def dfs(idx: int) -> bool:
        nonlocal timed_out
        if time.perf_counter() > deadline:
            timed_out = True
            return False
        if idx == len(fault_list):
            return True
        for cand in cands_per_step[idx]:
            if instance.policy.uniq_reuse and cand.name in used_names:
                continue
            # Check budget bound incrementally (all costs >= 1)
            over = False
            for r in range(d):
                if running_cost[r] + cand.cost[r] > budget[r]:
                    over = True
                    break
            if over:
                continue
            # Check cross-step conflicts with earlier steps
            conflict = False
            for prev_idx in range(idx):
                prev_cand = chosen[prev_idx]
                assert prev_cand is not None
                if instance.policy.has_conflict(prev_cand.name, cand.name):
                    conflict = True
                    break
            if conflict:
                continue
            chosen[idx] = cand
            used_names.add(cand.name)
            for r in range(d):
                running_cost[r] += cand.cost[r]
            if dfs(idx + 1):
                return True
            for r in range(d):
                running_cost[r] -= cand.cost[r]
            used_names.remove(cand.name)
            chosen[idx] = None
            if timed_out:
                return False
        return False

    found = dfs(0)
    elapsed = (time.perf_counter() - t0) * 1000.0
    if timed_out:
        return OracleResult("TIMEOUT", elapsed_ms=elapsed)
    if found:
        witness = {fault_list[i]: chosen[i].name for i in range(len(fault_list)) if chosen[i]}
        ok, errs = instance.verify_assignment(fault_list, witness, mode=mode, schema_mode=schema_mode)
        assert ok, f"Oracle internal error: {errs}"
        return OracleResult("SAT", witness=witness, elapsed_ms=elapsed)
    return OracleResult("UNSAT", elapsed_ms=elapsed)


def bruteforce_solve_wfrk(
    instance: RecoveryInstance,
    k: int,
    mode: Literal["A", "B"] | None = None,
    schema_mode: Literal["sig", "sub"] | None = None,
    timeout_ms: int = 30_000,
) -> OracleResult:
    """Exact exhaustive oracle for WFR-k (Q3), using downward closure (Lemma 1)."""
    if k < 0:
        raise ValueError(f"WFR-k requires k >= 0, got {k}")
    t0 = time.perf_counter()
    deadline = t0 + timeout_ms / 1000.0
    eff_k = min(k, len(instance.plan.steps))
    if eff_k <= 0:
        ok = instance.plan.is_dag()
        return OracleResult(
            "SAT" if ok else "UNSAT",
            wfrk_witness={(): {}} if ok else None,
            elapsed_ms=(time.perf_counter() - t0) * 1000.0,
        )

    wfrk_plan: dict[tuple[str, ...], dict[str, str]] = {}
    for subset in itertools.combinations(instance.plan.steps, eff_k):
        rem_ms = max(1, int((deadline - time.perf_counter()) * 1000.0))
        if time.perf_counter() > deadline:
            return OracleResult("TIMEOUT", elapsed_ms=(time.perf_counter() - t0) * 1000.0)
        res = bruteforce_solve_pbr(
            instance, subset, mode=mode, schema_mode=schema_mode, timeout_ms=rem_ms
        )
        if res.status == "TIMEOUT":
            return OracleResult("TIMEOUT", elapsed_ms=(time.perf_counter() - t0) * 1000.0)
        if res.status == "UNSAT":
            return OracleResult(
                "UNSAT",
                counterexample_faults=subset,
                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            )
        assert res.witness is not None
        wfrk_plan[tuple(subset)] = dict(res.witness)
    return OracleResult("SAT", wfrk_witness=wfrk_plan, elapsed_ms=(time.perf_counter() - t0) * 1000.0)


# ---------------------------------------------------------------------------
# Real Anchor Instances (AC2: RePlanCheck-inspired scenarios + 6 negative cases)
# ---------------------------------------------------------------------------


def _make_ride_schema(
    sig: str,
    req: Sequence[str],
    extra: Sequence[str] = (),
    amount_range: tuple[int, int] = (0, 50000),
    eta_range: tuple[int, int] = (1, 120),
) -> SchemaSpec:
    all_fields = frozenset(list(req) + list(extra))
    ftypes: dict[str, str] = {}
    ndoms: dict[str, tuple[int, int]] = {}
    for f_name in all_fields:
        if f_name in ("amount", "fare_cents"):
            ftypes[f_name] = "num"
            ndoms[f_name] = amount_range
        elif f_name in ("eta_min", "latency_ms", "score"):
            ftypes[f_name] = "num"
            ndoms[f_name] = eta_range
        else:
            ftypes[f_name] = "str"
    return SchemaSpec(
        sig=sig,
        fields=all_fields,
        required_fields=frozenset(req),
        field_types=ftypes,
        num_domains=ndoms,
    )


def build_real_anchors() -> dict[str, tuple[RecoveryInstance, tuple[str, ...], Literal["SAT", "UNSAT"], str]]:
    """Build real-world-inspired anchor instances (AC2).

    Returns dict mapping anchor_id -> (instance, fault_steps, expected_status, expected_mus_hint).
    Covers QuickRide/QuickRideVerified/MetroHail SAT anchors plus 6 targeted UNSAT negative cases.
    """
    ride_in = _make_ride_schema("ride_quote_in_v1", ("pickup", "dropoff", "amount"), amount_range=(100, 20000))
    ride_out = _make_ride_schema("ride_quote_out_v1", ("quote_id", "amount", "eta_min"), amount_range=(100, 20000), eta_range=(1, 60))
    anchor_fields = ("pickup", "dropoff", "amount", "quote_id", "eta_min", "provider_meta")

    quickride = ToolContract(
        name="QuickRide",
        in_schema=ride_in,
        out_schema=ride_out,
        clearance=frozenset({"PUBLIC", "INTERNAL"}),
        permissions=frozenset({"NETWORK"}),
        effect=EffectType.READ_ONLY,
        idempotent=True,
        read_only=True,
        cost=(1,),
    )
    quickride_verified = ToolContract(
        name="QuickRideVerified",
        in_schema=_make_ride_schema("ride_quote_in_v1", ("pickup", "dropoff"), ("amount",), amount_range=(0, 50000)),
        out_schema=_make_ride_schema(
            "ride_quote_out_v1",
            ("quote_id", "amount", "eta_min"),
            ("provider_meta",),
            amount_range=(100, 15000),
            eta_range=(2, 45),
        ),
        clearance=frozenset({"PUBLIC", "INTERNAL"}),
        permissions=frozenset({"NETWORK"}),
        effect=EffectType.READ_ONLY,
        idempotent=True,
        read_only=True,
        cost=(1,),
    )
    metrohail = ToolContract(
        name="MetroHail",
        in_schema=ride_in,
        out_schema=ride_out,
        clearance=frozenset({"PUBLIC", "INTERNAL"}),
        permissions=frozenset({"NETWORK"}),
        effect=EffectType.IDEMPOTENT_WRITE,
        idempotent=True,
        read_only=False,
        cost=(2,),
    )

    plan1 = PlanDAG(steps=("s_quote",), edges=())

    def make_single(
        name: str,
        catalog: tuple[ToolContract, ...],
        step_budget: int = 1,
        global_budget: tuple[int, ...] = (2,),
        mode: Literal["A", "B"] = "A",
        schema_mode: Literal["sig", "sub"] = "sub",
    ) -> RecoveryInstance:
        return RecoveryInstance(
            name=name,
            plan=plan1,
            primary_map={"s_quote": quickride},
            catalog=catalog,
            budget=BudgetSpec(step_budget={"s_quote": step_budget}, global_budget=global_budget),
            policy=PolicySpec(
                allow_sub={"s_quote": True},
                clr_max={"s_quote": frozenset({"PUBLIC", "INTERNAL"})},
            ),
            perm_universe=DEFAULT_PERMS,
            label_universe=DEFAULT_LABELS,
            field_universe=anchor_fields,
            schema_mode=schema_mode,
            clearance_mode=mode,
            default_fault_steps=("s_quote",),
        )

    anchors: dict[str, tuple[RecoveryInstance, tuple[str, ...], Literal["SAT", "UNSAT"], str]] = {}

    # Positive anchor: QuickRide -> QuickRideVerified / MetroHail
    anchors["pos_quickride_verified"] = (
        make_single("pos_quickride_verified", (quickride_verified, metrohail)),
        ("s_quote",),
        "SAT",
        "",
    )

    # 1. Negative A2: Name isolation conflict (catalog tool has same name as primary)
    same_name_clone = ToolContract(
        name="QuickRide",
        in_schema=ride_in,
        out_schema=ride_out,
        clearance=frozenset({"PUBLIC", "INTERNAL"}),
        permissions=frozenset({"NETWORK"}),
        effect=EffectType.READ_ONLY,
        idempotent=True,
        read_only=True,
        cost=(1,),
    )
    anchors["neg_isolation"] = (
        make_single("neg_isolation", (same_name_clone,)),
        ("s_quote",),
        "UNSAT",
        "step_s_quote:isolation",
    )

    # 2. Negative A3: Clearance mismatch (Mode A requires exact equality)
    bad_clr = ToolContract(
        name="QuickRidePII",
        in_schema=ride_in,
        out_schema=ride_out,
        clearance=frozenset({"PUBLIC", "INTERNAL", "PII"}),
        permissions=frozenset({"NETWORK"}),
        effect=EffectType.READ_ONLY,
        idempotent=True,
        read_only=True,
        cost=(1,),
    )
    anchors["neg_clearance"] = (
        make_single("neg_clearance", (bad_clr,), mode="A"),
        ("s_quote",),
        "UNSAT",
        "step_s_quote:clr",
    )

    # 3. Negative A4: Permission escalation (adds EXECUTION)
    bad_perm = ToolContract(
        name="QuickRideExec",
        in_schema=ride_in,
        out_schema=ride_out,
        clearance=frozenset({"PUBLIC", "INTERNAL"}),
        permissions=frozenset({"NETWORK", "EXECUTION"}),
        effect=EffectType.READ_ONLY,
        idempotent=True,
        read_only=True,
        cost=(1,),
    )
    anchors["neg_perm"] = (
        make_single("neg_perm", (bad_perm,)),
        ("s_quote",),
        "UNSAT",
        "step_s_quote:perm",
    )

    # 4. Negative A5: Schema output interval violation (amount exceeds primary upper bound)
    bad_schema = ToolContract(
        name="QuickRideWideOut",
        in_schema=ride_in,
        out_schema=_make_ride_schema(
            "ride_quote_out_v2",
            ("quote_id", "amount", "eta_min"),
            amount_range=(100, 99999),
            eta_range=(1, 60),
        ),
        clearance=frozenset({"PUBLIC", "INTERNAL"}),
        permissions=frozenset({"NETWORK"}),
        effect=EffectType.READ_ONLY,
        idempotent=True,
        read_only=True,
        cost=(1,),
    )
    anchors["neg_schema"] = (
        make_single("neg_schema", (bad_schema,)),
        ("s_quote",),
        "UNSAT",
        "step_s_quote:schema_out",
    )

    # 5. Negative C-IdemRO: Non-idempotent financial write tool
    bad_effect = ToolContract(
        name="QuickRidePayNow",
        in_schema=ride_in,
        out_schema=ride_out,
        clearance=frozenset({"PUBLIC", "INTERNAL"}),
        permissions=frozenset({"NETWORK"}),
        effect=EffectType.FINANCIAL,
        idempotent=False,
        read_only=False,
        cost=(1,),
    )
    anchors["neg_non_idempotent"] = (
        make_single("neg_non_idempotent", (bad_effect,)),
        ("s_quote",),
        "UNSAT",
        "step_s_quote:idem_ro",
    )

    # 6. Negative Budget: Step budget zero
    anchors["neg_zero_budget"] = (
        make_single("neg_zero_budget", (quickride_verified,), step_budget=0),
        ("s_quote",),
        "UNSAT",
        "step_s_quote:step_budget",
    )

    return anchors


# ---------------------------------------------------------------------------
# Deterministic Synthetic Instance Generator (n in {10,20,50,100,500,1000})
# ---------------------------------------------------------------------------


def _make_universe(prefix: str, size: int, defaults: tuple[str, ...]) -> tuple[str, ...]:
    if size <= len(defaults):
        return defaults[:size]
    return defaults + tuple(f"{prefix}_{i}" for i in range(len(defaults), size))


def _build_dag(
    num_steps: int,
    topology: Literal["chain", "fanout", "diamond", "layered"],
    rng: random.Random,
) -> PlanDAG:
    steps = tuple(f"v{i}" for i in range(num_steps))
    if num_steps <= 1:
        return PlanDAG(steps=steps, edges=())
    edges: list[tuple[str, str]] = []
    if topology == "chain":
        edges = [(steps[i], steps[i + 1]) for i in range(num_steps - 1)]
    elif topology == "fanout":
        edges = [(steps[0], steps[i]) for i in range(1, num_steps)]
    elif topology == "diamond":
        if num_steps == 2:
            edges = [(steps[0], steps[1])]
        else:
            for i in range(1, num_steps - 1):
                edges.append((steps[0], steps[i]))
                edges.append((steps[i], steps[-1]))
    else:  # layered DAG
        for i in range(num_steps):
            for j in range(i + 1, min(num_steps, i + 3)):
                if rng.random() < 0.65:
                    edges.append((steps[i], steps[j]))
        if not edges and num_steps >= 2:
            edges.append((steps[0], steps[1]))
    return PlanDAG(steps=steps, edges=tuple(edges))


def _make_schema_pair(
    sig_idx: int,
    fields: tuple[str, ...],
    in_amount: tuple[int, int],
    out_amount: tuple[int, int],
    in_req: Sequence[str],
    out_req: Sequence[str],
    extra_in: Sequence[str] = (),
    extra_out: Sequence[str] = (),
) -> tuple[SchemaSpec, SchemaSpec]:
    def build(sig: str, req: Sequence[str], extra: Sequence[str], num_range: tuple[int, int]) -> SchemaSpec:
        fset = frozenset(list(req) + list(extra))
        ftypes: dict[str, str] = {}
        ndoms: dict[str, tuple[int, int]] = {}
        for fn in fset:
            if fn in ("amount", "latency_ms", "score"):
                ftypes[fn] = "num"
                ndoms[fn] = num_range
            elif fn == "status":
                ftypes[fn] = "enum"
            else:
                ftypes[fn] = "str"
        return SchemaSpec(
            sig=sig,
            fields=fset,
            required_fields=frozenset(req),
            field_types=ftypes,
            num_domains=ndoms,
        )

    in_s = build(f"sig_in_{sig_idx}", in_req, extra_in, in_amount)
    out_s = build(f"sig_out_{sig_idx}", out_req, extra_out, out_amount)
    return in_s, out_s


def generate_instance(
    n: int,
    query: Literal["SSR", "PBR", "WFRk"] = "PBR",
    regime: Literal["SAT-easy", "SAT-tight", "UNSAT-conflict"] = "SAT-tight",
    mode: Literal["A", "B"] = "B",
    schema_mode: Literal["sig", "sub"] = "sub",
    pbr_type: Literal["uniform", "coupled"] = "coupled",
    seed: int = 42,
    perm_bits: int = 4,
    label_bits: int = 4,
    num_steps: int | None = None,
    fault_size: int | None = None,
    k: int = 2,
    topology: Literal["chain", "fanout", "diamond", "layered"] = "layered",
) -> tuple[RecoveryInstance, tuple[str, ...]]:
    """Deterministic synthetic instance generator for catalog scales 10..1000.

    Returns (instance, target_fault_steps).
    For WFRk, target_fault_steps contains all plan steps (use k separately in solve).
    """
    if n < 1:
        raise ValueError(f"Catalog size n must be >= 1, got {n}")
    rng = random.Random(seed)

    perm_universe = _make_universe("PERM", perm_bits, DEFAULT_PERMS)
    label_universe = _make_universe("LBL", label_bits, DEFAULT_LABELS)
    field_universe = DEFAULT_FIELDS

    if num_steps is None:
        if query == "SSR":
            num_steps = 1
        elif query == "PBR":
            num_steps = 5
        else:
            num_steps = 4
    if fault_size is None:
        fault_size = 1 if query == "SSR" else min(4, num_steps)
    fault_size = max(1, min(fault_size, num_steps))

    plan = _build_dag(num_steps, topology, rng)
    cost_dim = 2 if (query == "PBR" and pbr_type == "coupled") else 1

    # Construct primary tools and clearance bounds per step
    primary_map: dict[str, ToolContract] = {}
    clr_max_map: dict[str, frozenset[str]] = {}
    step_sigs: dict[str, int] = {}

    for idx, v in enumerate(plan.steps):
        # Assign each step a signature family (unique per step in WFRk UNSAT-conflict so
        # expensive steps cannot borrow cheap tools from other steps)
        if query == "WFRk" and regime == "UNSAT-conflict":
            sig_id = idx
        else:
            sig_id = idx % min(3, max(1, num_steps))
        step_sigs[v] = sig_id
        in_amt = (100 + idx * 10, 1000 - idx * 10) if (query == "WFRk" and regime == "UNSAT-conflict") else (100, 1000)
        out_amt = (idx * 100, idx * 100 + 50) if (query == "WFRk" and regime == "UNSAT-conflict") else (0, 2000)
        in_s, out_s = _make_schema_pair(
            sig_id,
            field_universe,
            in_amount=in_amt,
            out_amount=out_amt,
            in_req=("user_id", "amount"),
            out_req=("status", "amount"),
            extra_in=("query",),
            extra_out=("score",),
        )
        # Choose a non-trivial permission set (>= half the universe)
        p_count = max(2, len(perm_universe) // 2)
        t_perms = frozenset(rng.sample(perm_universe, k=min(p_count, len(perm_universe))))
        # Choose clearance lower bound and upper bound (Mode B: strict lattice interval when possible)
        base_lbl_cnt = max(1, len(label_universe) // 4)
        base_lbls = frozenset(rng.sample(label_universe, k=base_lbl_cnt))
        extra_pool = [lb for lb in label_universe if lb not in base_lbls]
        if mode == "B" and extra_pool:
            add_cnt = max(1, len(extra_pool) // 2)
            max_lbls = base_lbls.union(rng.sample(extra_pool, k=add_cnt))
        else:
            max_lbls = base_lbls
        clr_max_map[v] = max_lbls
        primary_map[v] = ToolContract(
            name=f"primary_{v}",
            in_schema=in_s,
            out_schema=out_s,
            clearance=base_lbls,
            permissions=t_perms,
            effect=EffectType.READ_ONLY,
            idempotent=True,
            read_only=True,
            cost=tuple(1 for _ in range(cost_dim)),
        )

    fault_steps = plan.steps[:fault_size]

    def make_compatible_tool(
        name: str,
        step: str,
        cost: tuple[int, ...],
        strict_sig: bool = True,
        wide_sub: bool = True,
    ) -> ToolContract:
        t_v = primary_map[step]
        sig_id = step_sigs[step]
        if schema_mode == "sig" or strict_sig:
            in_s = t_v.in_schema
            out_s = t_v.out_schema
        else:
            # Strictly contravariant input (wider interval, fewer required) & covariant output (narrower interval, extra field)
            in_s, out_s = _make_schema_pair(
                sig_id if not wide_sub else sig_id + 100,
                field_universe,
                in_amount=(0, 5000),
                out_amount=(50, 1500),
                in_req=("user_id",),
                out_req=("status", "amount"),
                extra_in=("amount", "query"),
                extra_out=("score", "region"),
            )
        # Subset permissions
        perm_list = sorted(t_v.permissions)
        sub_p_cnt = rng.randint(1, len(perm_list)) if perm_list else 0
        c_perms = frozenset(rng.sample(perm_list, k=sub_p_cnt)) if sub_p_cnt else frozenset()
        # Clearance within [clr(t_v), clr_max(v)]
        if mode == "A":
            c_clr = t_v.clearance
        else:
            diff = sorted(clr_max_map[step] - t_v.clearance)
            add_k = rng.randint(0, len(diff)) if diff else 0
            c_clr = t_v.clearance.union(rng.sample(diff, k=add_k)) if add_k else t_v.clearance
        ro = rng.random() < 0.7
        return ToolContract(
            name=name,
            in_schema=in_s,
            out_schema=out_s,
            clearance=c_clr,
            permissions=c_perms,
            effect=EffectType.READ_ONLY if ro else EffectType.IDEMPOTENT_WRITE,
            idempotent=True,
            read_only=ro,
            cost=cost,
        )

    def make_incompatible_tool(name: str, step: str, cost: tuple[int, ...], fail_kind: int) -> ToolContract:
        t_v = primary_map[step]
        sig_id = step_sigs[step]
        in_s, out_s = t_v.in_schema, t_v.out_schema
        c_perms = t_v.permissions
        c_clr = t_v.clearance
        eff = EffectType.READ_ONLY
        ro, idem = True, True

        kind = fail_kind % 5
        if kind == 0:
            # Schema mismatch (incompatible sig and output interval wider than primary)
            in_s, out_s = _make_schema_pair(
                sig_id + 50,
                field_universe,
                in_amount=(200, 900),  # narrower input fails contravariance
                out_amount=(-500, 9000),  # wider output fails covariance
                in_req=("user_id", "amount", "region"),
                out_req=("status",),
            )
        elif kind == 1:
            # Permission escalation
            extra_p = [p for p in perm_universe if p not in t_v.permissions]
            if extra_p:
                c_perms = t_v.permissions.union({extra_p[0]})
            else:
                eff = EffectType.NON_IDEMPOTENT_WRITE
                ro, idem = False, False
        elif kind == 2:
            # Clearance violation (outside [clr(t_v), clr_max(v)])
            outside = [lb for lb in label_universe if lb not in clr_max_map[step]]
            if outside:
                c_clr = clr_max_map[step].union({outside[0]})
            elif t_v.clearance:
                c_clr = frozenset()
            else:
                eff = EffectType.FINANCIAL
                ro, idem = False, False
        elif kind == 3:
            # Side-effect violation (non-idempotent write / financial)
            eff = rng.choice([EffectType.NON_IDEMPOTENT_WRITE, EffectType.EXTERNAL_NOTIFY, EffectType.FINANCIAL])
            ro, idem = False, False
        else:
            # Schema output interval overflow only (subtle subtyping failure)
            _, out_s = _make_schema_pair(
                sig_id + 77,
                field_universe,
                in_amount=(100, 1000),
                out_amount=(0, 5000),
                in_req=("user_id", "amount"),
                out_req=("status", "amount"),
            )

        return ToolContract(
            name=name,
            in_schema=in_s,
            out_schema=out_s,
            clearance=c_clr,
            permissions=c_perms,
            effect=eff,
            idempotent=idem,
            read_only=ro,
            cost=cost,
        )

    catalog: list[ToolContract] = []
    conflicts: set[tuple[str, str]] = set()
    uniq_reuse = False
    step_budget = {v: 1 for v in plan.steps}
    global_budget: tuple[int, ...] = tuple(10 for _ in range(cost_dim))

    if query == "SSR":
        target = fault_steps[0]
        if regime == "SAT-easy":
            n_compat = max(2, int(round(0.3 * n)))
            for j in range(n):
                cname = f"cat_{j}"
                cost = (rng.randint(1, 5),)
                if j < n_compat:
                    catalog.append(make_compatible_tool(cname, target, cost, strict_sig=(j % 2 == 0)))
                else:
                    catalog.append(make_incompatible_tool(cname, target, cost, j))
            global_budget = (10,)
        elif regime == "SAT-tight":
            # Only 2 compatible tools exist; budget tightly matches the cheaper one
            witness_cost = 7
            catalog.append(make_compatible_tool("cat_0", target, (witness_cost,), strict_sig=False))
            if n >= 2:
                catalog.append(make_compatible_tool("cat_1", target, (witness_cost + 5,), strict_sig=True))
            for j in range(2, n):
                cost = (rng.randint(1, 4),)  # cheaper decoys fail single-step contract
                catalog.append(make_incompatible_tool(f"cat_{j}", target, cost, j))
            global_budget = (witness_cost,)
        else:  # UNSAT-conflict
            # Half fail clearance/perm/schema, rest are compatible except cost > budget
            for j in range(n):
                if j < max(1, n // 5):
                    # Compatible tool, but over budget -> budget + step constraints interact
                    catalog.append(make_compatible_tool(f"cat_{j}", target, (15 + j % 5,), strict_sig=True))
                else:
                    catalog.append(make_incompatible_tool(f"cat_{j}", target, (2,), j))
            global_budget = (5,)

    elif query == "PBR":
        m = len(fault_steps)
        if pbr_type == "uniform":
            # d = 1, conflicts = empty
            if regime == "SAT-easy":
                uniq_reuse = False
                n_compat_per_step = max(2, (int(0.35 * n) + m - 1) // m)
                idx_c = 0
                for step in fault_steps:
                    for _ in range(n_compat_per_step):
                        if idx_c >= n:
                            break
                        catalog.append(
                            make_compatible_tool(f"cat_{idx_c}", step, (rng.randint(1, 4),), strict_sig=(idx_c % 2 == 0))
                        )
                        idx_c += 1
                while idx_c < n:
                    step = fault_steps[idx_c % m]
                    catalog.append(make_incompatible_tool(f"cat_{idx_c}", step, (rng.randint(1, 3),), idx_c))
                    idx_c += 1
                global_budget = (6 * m,)
            elif regime == "SAT-tight":
                uniq_reuse = True if n >= m else False
                planted_costs: list[int] = []
                for idx_c, step in enumerate(fault_steps):
                    if idx_c < n:
                        c_val = rng.randint(4, 7)
                        planted_costs.append(c_val)
                        catalog.append(make_compatible_tool(f"cat_{idx_c}", step, (c_val,), strict_sig=False))
                idx_c = len(catalog)
                # Add slightly more expensive compatible tools and cheap incompatible decoys
                while idx_c < n:
                    step = fault_steps[idx_c % m]
                    if idx_c % 3 == 0:
                        catalog.append(make_compatible_tool(f"cat_{idx_c}", step, (rng.randint(8, 12),), strict_sig=True))
                    else:
                        catalog.append(make_incompatible_tool(f"cat_{idx_c}", step, (rng.randint(1, 3),), idx_c))
                    idx_c += 1
                global_budget = (sum(planted_costs),)
            else:  # UNSAT-conflict (budget squeeze: each step has valid tool, sum > B)
                uniq_reuse = True if n >= m else False
                min_cost = 6
                idx_c = 0
                for step in fault_steps:
                    if idx_c < n:
                        catalog.append(make_compatible_tool(f"cat_{idx_c}", step, (min_cost + (idx_c % 2),), strict_sig=True))
                        idx_c += 1
                while idx_c < n:
                    step = fault_steps[idx_c % m]
                    if idx_c % 4 == 0:
                        catalog.append(make_compatible_tool(f"cat_{idx_c}", step, (min_cost + rng.randint(1, 4),), strict_sig=False))
                    else:
                        catalog.append(make_incompatible_tool(f"cat_{idx_c}", step, (1,), idx_c))
                    idx_c += 1
                # Global budget strictly below m * min_cost, so every single step fits alone, but joint sum is UNSAT!
                global_budget = (max(1, m * min_cost - 2),)

        else:  # pbr_type == "coupled" (d = 2 + cross-step conflicts X)
            if regime == "SAT-easy":
                uniq_reuse = False
                planted_names: list[str] = []
                b0, b1 = 0, 0
                for idx_c, step in enumerate(fault_steps):
                    if idx_c >= n:
                        break
                    c0, c1 = rng.randint(2, 5), rng.randint(2, 5)
                    b0 += c0
                    b1 += c1
                    cname = f"cat_{idx_c}"
                    planted_names.append(cname)
                    catalog.append(make_compatible_tool(cname, step, (c0, c1), strict_sig=True))
                idx_c = len(catalog)
                compat_others: list[str] = []
                while idx_c < n:
                    step = fault_steps[idx_c % m]
                    cname = f"cat_{idx_c}"
                    if idx_c < max(m, int(0.35 * n)):
                        catalog.append(
                            make_compatible_tool(cname, step, (rng.randint(2, 7), rng.randint(2, 7)), strict_sig=(idx_c % 2 == 0))
                        )
                        compat_others.append(cname)
                    else:
                        catalog.append(
                            make_incompatible_tool(cname, step, (rng.randint(1, 3), rng.randint(1, 3)), idx_c)
                        )
                    idx_c += 1
                # Light conflicts only among non-planted compatible tools
                for a_i in range(len(compat_others)):
                    for b_i in range(a_i + 1, min(len(compat_others), a_i + 4)):
                        if rng.random() < 0.25:
                            u_n, v_n = compat_others[a_i], compat_others[b_i]
                            conflicts.add((u_n, v_n))
                            conflicts.add((v_n, u_n))
                global_budget = (b0 + 4 * m, b1 + 4 * m)

            elif regime == "SAT-tight":
                uniq_reuse = True if n >= m else False
                planted_names = []
                b0, b1 = 0, 0
                for idx_c, step in enumerate(fault_steps):
                    if idx_c >= n:
                        break
                    # Balanced 2D costs for planted witness
                    c0 = rng.randint(4, 6)
                    c1 = rng.randint(4, 6)
                    b0 += c0
                    b1 += c1
                    cname = f"cat_{idx_c}"
                    planted_names.append(cname)
                    catalog.append(make_compatible_tool(cname, step, (c0, c1), strict_sig=False))
                idx_c = len(catalog)
                decoy_names: list[str] = []
                while idx_c < n:
                    step = fault_steps[idx_c % m]
                    cname = f"cat_{idx_c}"
                    if idx_c < max(m + 2, int(0.45 * n)):
                        # Skewed 2D tradeoff decoys (cheap on dim 0, pricey on dim 1 or vice versa)
                        if idx_c % 2 == 0:
                            cost_2d = (rng.randint(1, 3), rng.randint(8, 12))
                        else:
                            cost_2d = (rng.randint(8, 12), rng.randint(1, 3))
                        catalog.append(make_compatible_tool(cname, step, cost_2d, strict_sig=True))
                        decoy_names.append(cname)
                    else:
                        catalog.append(make_incompatible_tool(cname, step, (1, 1), idx_c))
                    idx_c += 1
                # Add moderate conflicts among decoys and between decoys & planted (never between planted items!)
                for a_i in range(len(decoy_names)):
                    for b_i in range(a_i + 1, min(len(decoy_names), a_i + 6)):
                        if rng.random() < 0.35:
                            u_n, v_n = decoy_names[a_i], decoy_names[b_i]
                            conflicts.add((u_n, v_n))
                            conflicts.add((v_n, u_n))
                for d_name in decoy_names:
                    if planted_names and rng.random() < 0.25:
                        p_name = rng.choice(planted_names)
                        conflicts.add((d_name, p_name))
                        conflicts.add((p_name, d_name))
                global_budget = (b0, b1)

            else:  # UNSAT-conflict (2D Pareto/conflict squeeze: every step feasible alone, jointly UNSAT)
                uniq_reuse = False
                compat_names: list[str] = []
                idx_c = 0
                # Create compatible tools with 2D tradeoff: every compatible tool has cost0 + cost1 >= 14
                # Specifically either (2, 12) or (12, 2) or (7, 7), while global_budget is (6*m, 6*m) -> sum <= 12*m < 14*m!
                while idx_c < n:
                    step = fault_steps[idx_c % m]
                    cname = f"cat_{idx_c}"
                    if idx_c < max(m * 2, int(0.4 * n)):
                        pattern = idx_c % 3
                        cost_2d = (2, 12) if pattern == 0 else ((12, 2) if pattern == 1 else (7, 7))
                        catalog.append(make_compatible_tool(cname, step, cost_2d, strict_sig=True))
                        compat_names.append(cname)
                    else:
                        catalog.append(make_incompatible_tool(cname, step, (1, 1), idx_c))
                    idx_c += 1
                # Also add conflict edges between some compatible tools
                for a_i in range(len(compat_names)):
                    for b_i in range(a_i + 1, min(len(compat_names), a_i + 4)):
                        if rng.random() < 0.3:
                            u_n, v_n = compat_names[a_i], compat_names[b_i]
                            conflicts.add((u_n, v_n))
                            conflicts.add((v_n, u_n))
                # Each single dim can fit m*2 <= 6*m, and each single tool fits (12 <= 6*m when m>=2),
                # yet c0 + c1 >= 14 per step => sum(c0)+sum(c1) >= 14*m > 12*m = B0 + B1 => strictly UNSAT!
                if m == 1:
                    global_budget = (6, 6)
                else:
                    global_budget = (6 * m, 6 * m)

    else:  # WFRk
        eff_k = max(1, min(k, len(plan.steps)))
        fault_steps = plan.steps  # WFRk quantifies over all |F| <= k subsets of plan.steps
        if regime == "SAT-easy":
            uniq_reuse = False
            idx_c = 0
            for step in plan.steps:
                for rep in range(2):
                    if idx_c >= n:
                        break
                    catalog.append(make_compatible_tool(f"cat_{idx_c}", step, (rng.randint(1, 3),), strict_sig=(rep == 0)))
                    idx_c += 1
            while idx_c < n:
                step = plan.steps[idx_c % len(plan.steps)]
                if idx_c < int(0.4 * n):
                    catalog.append(make_compatible_tool(f"cat_{idx_c}", step, (rng.randint(2, 5),), strict_sig=False))
                else:
                    catalog.append(make_incompatible_tool(f"cat_{idx_c}", step, (1,), idx_c))
                idx_c += 1
            global_budget = (6 * eff_k,)

        elif regime == "SAT-tight":
            uniq_reuse = True if n >= len(plan.steps) else False
            safe_costs: list[int] = []
            idx_c = 0
            for step in plan.steps:
                if idx_c >= n:
                    break
                c_val = rng.randint(4, 6)
                safe_costs.append(c_val)
                catalog.append(make_compatible_tool(f"cat_{idx_c}", step, (c_val,), strict_sig=False))
                idx_c += 1
            while idx_c < n:
                step = plan.steps[idx_c % len(plan.steps)]
                if idx_c % 3 == 0:
                    catalog.append(make_compatible_tool(f"cat_{idx_c}", step, (rng.randint(7, 10),), strict_sig=True))
                else:
                    catalog.append(make_incompatible_tool(f"cat_{idx_c}", step, (1,), idx_c))
                idx_c += 1
            top_k_sum = sum(sorted(safe_costs, reverse=True)[:eff_k])
            global_budget = (top_k_sum,)

        else:  # UNSAT-conflict (each step individually recoverable, but last eff_k steps exceed budget)
            uniq_reuse = False
            idx_c = 0
            for i, step in enumerate(plan.steps):
                if idx_c >= n:
                    break
                # Make the last eff_k steps expensive (cost=8), others cheap (cost=2);
                # use strict_sig=True and distinct numeric intervals so steps do not cross-match under sub mode
                c_val = 8 if i >= len(plan.steps) - eff_k else 2
                t_v = primary_map[step]
                # Ensure unique output field range per step to isolate steps under sub mode as well
                catalog.append(
                    ToolContract(
                        name=f"cat_{idx_c}",
                        in_schema=t_v.in_schema,
                        out_schema=t_v.out_schema,
                        clearance=t_v.clearance,
                        permissions=t_v.permissions,
                        effect=EffectType.READ_ONLY,
                        idempotent=True,
                        read_only=True,
                        cost=(c_val,),
                    )
                )
                idx_c += 1
            while idx_c < n:
                step = plan.steps[idx_c % len(plan.steps)]
                catalog.append(make_incompatible_tool(f"cat_{idx_c}", step, (1,), idx_c))
                idx_c += 1
            # Single step (8) <= budget (8*eff_k - 2) if eff_k >= 2, but failing all last eff_k steps costs 8*eff_k > budget!
            global_budget = (max(1, 8 * eff_k - 2),) if eff_k >= 2 else (5,)

    # Shuffle catalog deterministically so witness isn't always at index 0
    rng.shuffle(catalog)

    inst = RecoveryInstance(
        name=f"gen_{query}_{pbr_type if query == 'PBR' else 'std'}_{regime}_n{n}_m{mode}_s{seed}",
        plan=plan,
        primary_map=primary_map,
        catalog=tuple(catalog),
        budget=BudgetSpec(step_budget=step_budget, global_budget=global_budget),
        policy=PolicySpec(
            conflicts=frozenset(conflicts),
            uniq_reuse=uniq_reuse,
            allow_sub={v: True for v in plan.steps},
            clr_max=clr_max_map,
        ),
        perm_universe=perm_universe,
        label_universe=label_universe,
        field_universe=field_universe,
        schema_mode=schema_mode,
        clearance_mode=mode,
        default_fault_steps=tuple(fault_steps),
    )
    return inst, tuple(fault_steps)
