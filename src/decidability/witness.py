"""Independent pure-Python witness verifiers for P8 (zero Z3 dependency).

Implements mechanical verification for:
- SSR / PBR recovery assignments: ``verify_pbr(model, fault_steps, assignment)``
- WFR-k (Theorem 4 / Q3) SAT Skolem witnesses:
  ``verify_wfrk(model, F, plan, k=...)`` checking:
    1. Plan DAG acyclicity ``DAG(G)``;
    2. Fault-set validity: every fault set in ``F`` / ``plan`` has distinct valid steps
       and size ``|F_i| <= k``;
    3. Coverage completeness under downward closure (Lemma 1): every maximal fault set
       ``F_i subseteq V`` of size ``min(k, |V|)`` is covered (hence all ``|F_i| <= k``);
    4. Fault-injection & recovery validity for every ``(F_i, theta_i)`` in ``plan``:
       primary tools for ``F_i`` are excluded (isolation ``theta_i(v) != primary(v)``),
       every step in ``F_i`` has a valid contract-compliant substitute in ``R`` respecting
       provenance, step budget, schema, permissions, clearance, idempotency/read-only,
       cross-step conflicts/unique-reuse, and global budget ``<= B``.
- WFR-k UNSAT counterexample verification (negated ``exists F, |F|<=k: forall theta: not Psi``):
  ``verify_wfrk_counterexample(model, F, k=...)``.
"""

from __future__ import annotations

import itertools
from collections.abc import Iterable, Mapping, Sequence, Set as AbstractSet
from typing import Any, Literal

from decidability.model import RecoveryInstance, bruteforce_solve_pbr

WFRkPlan = dict[tuple[str, ...], dict[str, str]]


def verify_pbr(
    model: RecoveryInstance,
    fault_steps: Sequence[str],
    assignment: Mapping[str, str] | None,
    *,
    mode: Literal["A", "B"] | None = None,
    schema_mode: Literal["sig", "sub"] | None = None,
) -> bool:
    """Verify a single-scenario SSR/PBR witness assignment in pure Python."""
    if assignment is None or not isinstance(assignment, Mapping):
        return False
    ok, _ = model.verify_assignment(
        fault_steps, assignment, mode=mode, schema_mode=schema_mode
    )
    return ok


def _is_step_container(obj: Any) -> bool:
    """Return True if ``obj`` is a non-string Sequence/Set/Iterable of step names."""
    if isinstance(obj, (str, bytes, Mapping)):
        return False
    return isinstance(obj, (Sequence, AbstractSet))


def _canonicalize_fault_set(
    raw_subset: Any,
    *,
    step_order: dict[str, int],
    k_val: int,
    label: str,
    errors: list[str],
) -> tuple[str, ...] | None:
    """Validate and canonicalize a single fault set against ``V`` and ``|F| <= k``."""
    if not _is_step_container(raw_subset):
        errors.append(f"{label}:invalid_fault_set_type({type(raw_subset).__name__})")
        return None
    items = list(raw_subset)
    if not all(isinstance(s, str) for s in items):
        errors.append(f"{label}:non_string_step({raw_subset!r})")
        return None
    if len(set(items)) != len(items):
        errors.append(f"{label}:duplicate_steps({items!r})")
        return None
    unknown = [s for s in items if s not in step_order]
    if unknown:
        errors.append(f"{label}:unknown_steps({unknown!r})")
        return None
    if len(items) > k_val:
        errors.append(f"{label}:size_exceeds_k({len(items)}>{k_val})")
        return None
    return tuple(sorted(items, key=lambda s: step_order[s]))


def _classify_fault_arg(F: Any) -> Literal["none", "int", "empty", "single", "family", "invalid"]:
    """Classify the ``F`` argument to ``verify_wfrk`` unambiguously."""
    if F is None:
        return "none"
    if isinstance(F, int) and not isinstance(F, bool):
        return "int"
    if not _is_step_container(F):
        return "invalid"
    items = list(F)
    if not items:
        return "empty"
    if all(isinstance(x, str) for x in items):
        return "single"
    if all(_is_step_container(x) for x in items):
        return "family"
    return "invalid"


def _classify_plan_arg(plan: Any) -> Literal["empty", "flat", "skolem", "invalid"]:
    """Classify ``plan`` as empty, flat assignment ``{step: tool}``, or Skolem table ``{subset: {step: tool}}``."""
    if not isinstance(plan, Mapping):
        return "invalid"
    if not plan:
        return "empty"
    keys = list(plan.keys())
    if all(isinstance(k, str) for k in keys) and all(isinstance(v, str) for v in plan.values()):
        return "flat"
    if all(_is_step_container(k) for k in keys) and all(isinstance(v, Mapping) for v in plan.values()):
        return "skolem"
    return "invalid"


def verify_wfrk_detailed(
    model: RecoveryInstance,
    F: Sequence[Sequence[str]] | Sequence[str] | AbstractSet[Any] | int | None,
    plan: Mapping[Any, Any] | None,
    *,
    k: int | None = None,
    mode: Literal["A", "B"] | None = None,
    schema_mode: Literal["sig", "sub"] | None = None,
) -> tuple[bool, list[str]]:
    """Independently verify a WFR-k SAT witness in pure Python and return ``(ok, errors)``.

    Verifies the Theorem 4 / Q3 semantics:
      ``DAG(G) and forall F_i subseteq V, |F_i| <= k: exists theta_i: Psi(I, F_i, theta_i)``
    via Lemma 1 downward closure over all maximal fault subsets ``|F_i| = min(k, |V|)``.

    Parameters
    ----------
    model:
        The ``RecoveryInstance`` being verified.
    F:
        Fault-set specification covered by the witness:
        - a collection of fault subsets (e.g., ``tuple(plan.keys())``) where each ``|F_i| <= k``;
        - a single fault subset (e.g., ``("v0",)`` when ``min(k, |V|) == 1`` and ``|V| == 1``,
          or ``()`` when ``k == 0``);
        - an ``int`` specifying ``k`` directly;
        - or ``None`` (requires ``k`` keyword argument).
    plan:
        Recovery strategy witnessing WFR-k SAT:
        - Skolem table ``Mapping[tuple[str, ...], Mapping[str, str]]`` mapping every
          required fault subset ``F_i`` (``|F_i| = min(k, |V|)``) to a valid recovery
          assignment ``theta_i``;
        - or a flat single-scenario assignment ``Mapping[str, str]`` when ``F`` is a
          single fault subset and there is only one required maximal subset (e.g., ``|V|=1``
          or ``k=0`` or ``k>=|V|``).
    k:
        Fault-tolerance order ``k >= 0``. Optional if ``F`` is an ``int`` or non-empty
        fault-set specification; if provided alongside ``F``, every fault set in ``F``
        and ``plan`` is strictly checked for ``|F_i| <= k``.
    """
    errors: list[str] = []
    if not isinstance(model, RecoveryInstance):
        return False, ["model:invalid_type"]

    if plan is None:
        return False, ["plan:missing"]
    plan_kind = _classify_plan_arg(plan)
    if plan_kind == "invalid":
        return False, ["plan:invalid_structure"]

    f_kind = _classify_fault_arg(F)
    if f_kind == "invalid":
        return False, ["F:invalid_structure"]

    # 1. Resolve and validate fault-tolerance order k >= 0
    k_val: int | None
    if f_kind == "int":
        assert isinstance(F, int)
        if k is not None and k != F:
            errors.append(f"k:mismatch(F={F},k={k})")
        k_val = F
    elif k is not None:
        if isinstance(k, bool) or not isinstance(k, int):
            return False, ["k:invalid_type"]
        k_val = k
    elif f_kind == "single":
        k_val = len(F)  # type: ignore[arg-type]
    elif f_kind == "empty":
        k_val = 0
    elif f_kind == "family":
        k_val = max(len(sub) for sub in F)  # type: ignore[union-attr]
    else:
        return False, ["k:missing"]

    if k_val < 0:
        return False, [f"k:negative({k_val})"]

    # 2. Plan DAG acyclicity is mandatory for WFR-k (even for k = 0)
    if not model.plan.is_dag():
        errors.append("global:dag_acyclic")

    steps = model.plan.steps
    step_order = {v: idx for idx, v in enumerate(steps)}
    eff_k = min(k_val, len(steps))
    required_subsets: set[tuple[str, ...]] = set(itertools.combinations(steps, eff_k))

    # 3. Validate and canonicalize declared fault sets in F
    declared_subsets: set[tuple[str, ...]] | None = None
    single_f_canon: tuple[str, ...] | None = None

    if f_kind == "empty":
        # Empty tuple/set F=() represents the single empty fault set when eff_k == 0,
        # or an empty family (missing coverage) when eff_k > 0.
        if eff_k == 0:
            single_f_canon = ()
            declared_subsets = {()}
        else:
            declared_subsets = set()
    elif f_kind == "single":
        canon = _canonicalize_fault_set(
            F, step_order=step_order, k_val=k_val, label="F", errors=errors
        )
        if canon is not None:
            single_f_canon = canon
            declared_subsets = {canon}
    elif f_kind == "family":
        declared_subsets = set()
        for idx, raw_sub in enumerate(F):  # type: ignore[union-attr]
            canon = _canonicalize_fault_set(
                raw_sub, step_order=step_order, k_val=k_val, label=f"F[{idx}]", errors=errors
            )
            if canon is not None:
                if canon in declared_subsets:
                    errors.append(f"F[{idx}]:duplicate_fault_set({canon})")
                declared_subsets.add(canon)

    # 4. Validate and normalize plan into Skolem table: canonical_subset -> assignment
    normalized_plan: WFRkPlan = {}
    if plan_kind == "empty":
        if f_kind == "empty" and eff_k == 0 and single_f_canon == ():
            normalized_plan[()] = {}
        else:
            errors.append("plan:empty")
    elif plan_kind == "flat":
        if single_f_canon is not None:
            normalized_plan[single_f_canon] = {str(sv): str(tv) for sv, tv in plan.items()}
        elif f_kind == "single":
            # Single F failed canonicalization (e.g. |F| > k); error already recorded
            pass
        else:
            errors.append("plan:flat_assignment_requires_single_fault_set")
    else:  # plan_kind == "skolem"
        for raw_sub, raw_theta in plan.items():
            canon = _canonicalize_fault_set(
                raw_sub, step_order=step_order, k_val=k_val, label="plan_key", errors=errors
            )
            if canon is None:
                continue
            if canon in normalized_plan:
                errors.append(f"plan:duplicate_fault_set({canon})")
                continue
            if not all(isinstance(sv, str) and isinstance(tv, str) for sv, tv in raw_theta.items()):
                errors.append(f"plan[{canon}]:non_string_assignment")
                continue
            normalized_plan[canon] = dict(raw_theta)

    # 5. Consistency between declared F and plan keys, plus Theorem 4 completeness
    if declared_subsets is not None and not errors:
        if declared_subsets != set(normalized_plan.keys()):
            missing_in_plan = sorted(declared_subsets - set(normalized_plan.keys()))
            extra_in_plan = sorted(set(normalized_plan.keys()) - declared_subsets)
            if missing_in_plan:
                errors.append(f"plan:missing_declared_subsets({missing_in_plan})")
            if extra_in_plan:
                errors.append(f"plan:extra_undeclared_subsets({extra_in_plan})")

    missing_required = sorted(required_subsets - set(normalized_plan.keys()))
    if missing_required:
        errors.append(f"coverage:missing_required_fault_sets({missing_required})")

    # 6. Verify every (fault_set, recovery_assignment) entry against full contract & budget Psi
    for sub in sorted(normalized_plan.keys()):
        theta = normalized_plan[sub]
        ok_sub, sub_errs = model.verify_assignment(
            sub, theta, mode=mode, schema_mode=schema_mode
        )
        if not ok_sub:
            for err in sub_errs:
                errors.append(f"subset={sub}:{err}")

    return len(errors) == 0, errors


def verify_wfrk(
    model: RecoveryInstance,
    F: Sequence[Sequence[str]] | Sequence[str] | AbstractSet[Any] | int | None,
    plan: Mapping[Any, Any] | None,
    *,
    k: int | None = None,
    mode: Literal["A", "B"] | None = None,
    schema_mode: Literal["sig", "sub"] | None = None,
) -> bool:
    """Boolean wrapper around ``verify_wfrk_detailed`` for WFR-k SAT witness verification."""
    ok, _ = verify_wfrk_detailed(
        model, F, plan, k=k, mode=mode, schema_mode=schema_mode
    )
    return ok


def verify_wfrk_counterexample_detailed(
    model: RecoveryInstance,
    F: Sequence[str] | AbstractSet[str] | None,
    *,
    k: int,
    mode: Literal["A", "B"] | None = None,
    schema_mode: Literal["sig", "sub"] | None = None,
    timeout_ms: int = 30_000,
) -> tuple[bool, list[str]]:
    """Independently verify a WFR-k UNSAT counterexample fault set ``F*``.

    Checks the negated Theorem 4 ``exists F*, |F*| <= k: forall theta: not Psi(I, F*, theta)``:
      1. ``k >= 0`` and ``F* subseteq V`` with distinct steps and ``|F*| <= k``;
      2. After injecting faults in ``F*``, no valid recovery assignment exists under the
         pure-Python brute-force oracle.
    """
    errors: list[str] = []
    if not isinstance(model, RecoveryInstance):
        return False, ["model:invalid_type"]
    if isinstance(k, bool) or not isinstance(k, int) or k < 0:
        return False, [f"k:invalid({k!r})"]
    if F is None:
        return False, ["counterexample:missing"]

    step_order = {v: idx for idx, v in enumerate(model.plan.steps)}
    canon = _canonicalize_fault_set(
        F, step_order=step_order, k_val=k, label="counterexample", errors=errors
    )
    if canon is None or errors:
        return False, errors

    oracle_res = bruteforce_solve_pbr(
        model, canon, mode=mode, schema_mode=schema_mode, timeout_ms=timeout_ms
    )
    if oracle_res.status == "UNSAT":
        return True, []
    if oracle_res.status == "SAT":
        return False, [f"counterexample:recoverable_by({oracle_res.witness})"]
    return False, [f"counterexample:oracle_{oracle_res.status.lower()}"]


def verify_wfrk_counterexample(
    model: RecoveryInstance,
    F: Sequence[str] | AbstractSet[str] | None,
    *,
    k: int,
    mode: Literal["A", "B"] | None = None,
    schema_mode: Literal["sig", "sub"] | None = None,
    timeout_ms: int = 30_000,
) -> bool:
    """Boolean wrapper around ``verify_wfrk_counterexample_detailed``."""
    ok, _ = verify_wfrk_counterexample_detailed(
        model, F, k=k, mode=mode, schema_mode=schema_mode, timeout_ms=timeout_ms
    )
    return ok


__all__ = [
    "WFRkPlan",
    "verify_pbr",
    "verify_wfrk",
    "verify_wfrk_detailed",
    "verify_wfrk_counterexample",
    "verify_wfrk_counterexample_detailed",
]
