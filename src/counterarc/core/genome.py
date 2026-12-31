"""Schema- and domain-neutral genome containers, slot roles, and canonical hashing.

``SlotSpec`` and ``GenomeSchema`` describe evolvable slots declaratively.
``core/genome.py`` contains zero concrete slot filenames, zero GEN0 seed
strings, and zero environment vocabulary; concrete runtime schemas live in
``counterarc.runtime.schema`` and are injected explicitly by higher layers.
"""

from __future__ import annotations

import ast
import hashlib
import math
import re
from collections.abc import Mapping, Sequence
from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

SlotKind = Literal["python", "markdown"]
SlotReturnKind = Literal["dict", "float", "text"]


class SlotRole(StrEnum):
    """Semantic role of a genome slot, decoupling callers from filenames."""

    BELIEF_MODULATOR = "belief_modulator"
    LEAF_EVALUATOR = "leaf_evaluator"
    FRONTIER_POLICY = "frontier_policy"
    DISCOURSE_POLICY = "discourse_policy"
    STRATEGIC_PLAYBOOK = "strategic_playbook"
    PERSUASION_FRAMER = "persuasion_framer"


def _canonical_ast_dump(node: object) -> str:
    """Version-stable Python 3.11+ AST serializer preserving canonical genome hashes."""
    if isinstance(node, ast.AST):
        cls_dict = type(node).__dict__
        parts: list[str] = []
        for field_name, value in ast.iter_fields(node):
            if field_name == "type_params" and not value:
                continue
            if value is None and field_name in cls_dict and cls_dict[field_name] is None:
                continue
            parts.append(f"{field_name}={_canonical_ast_dump(value)}")
        joined = ", ".join(parts)
        return f"{type(node).__name__}({joined})"
    if isinstance(node, list):
        joined = ", ".join(_canonical_ast_dump(item) for item in node)
        return f"[{joined}]"
    return repr(node)


def _strip_docstrings(tree: ast.AST) -> None:
    """Strips leading module/function/class docstring expressions in-place."""
    for node in ast.walk(tree):
        if isinstance(
            node,
            (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef),
        ):
            if (
                node.body
                and isinstance(node.body[0], ast.Expr)
                and isinstance(node.body[0].value, ast.Constant)
                and isinstance(node.body[0].value.value, str)
            ):
                node.body = node.body[1:] or [ast.Pass()]


def normalized_python_ast_hash(source: str) -> str:
    """Hash Python source modulo comments, formatting, and docstrings."""
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return hashlib.sha256(source.encode("utf-8")).hexdigest()
    _strip_docstrings(tree)
    dumped = _canonical_ast_dump(tree)
    return hashlib.sha256(dumped.encode("utf-8")).hexdigest()


def slot_references_key(source: str, key: str) -> bool:
    """Returns True iff executable Python AST references string constant ``key``.

    Comments and leading module/function/class docstrings are stripped before
    inspection so prose mentions never trigger false positives.
    """
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return False
    _strip_docstrings(tree)
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            if node.value == key:
                return True
    return False


def infer_slot_kind(slot_name: str) -> SlotKind | None:
    """Infers ``"python"`` or ``"markdown"`` from a slot filename suffix when unset."""
    clean = str(slot_name).strip().lower()
    if clean.endswith(".py"):
        return "python"
    if clean.endswith(".md"):
        return "markdown"
    return None


def canonical_slot_hash(
    slot_name: str,
    source: str,
    *,
    kind: SlotKind | None = None,
) -> str:
    """Computes a canonical digest for one slot (AST for Python, stripped text for Markdown)."""
    text = str(source)
    resolved_kind = kind if kind is not None else infer_slot_kind(slot_name)
    if resolved_kind == "python":
        return normalized_python_ast_hash(text)
    stripped = re.sub(r"<!--.*?-->", " ", text, flags=re.S)
    lines = [
        line
        for line in stripped.splitlines()
        if not line.lstrip().startswith(("# Reflection", "- Reflection"))
    ]
    normalized = " ".join("\n".join(lines).split())
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def canonical_genome_hash(genome: HarnessGenome) -> str:
    """Computes a canonical digest ignoring Python comments/docstrings and MD comments/ws."""
    hasher = hashlib.sha256()
    for slot_name in sorted(genome.slots):
        kind = genome.slot_kinds.get(slot_name)
        digest = canonical_slot_hash(slot_name, str(genome.slots[slot_name]), kind=kind)
        hasher.update(f"{slot_name}:{digest}\n".encode())
    return hasher.hexdigest()


def canonical_changed_slots(
    candidate: HarnessGenome,
    baseline: HarnessGenome,
) -> list[str]:
    """Returns slot names whose canonical AST / stripped-comment hash differs."""
    all_slots = set(candidate.slots) | set(baseline.slots)
    changed: list[str] = []
    for slot in sorted(all_slots):
        cand_kind = candidate.slot_kinds.get(slot) or baseline.slot_kinds.get(slot)
        base_kind = baseline.slot_kinds.get(slot) or candidate.slot_kinds.get(slot)
        if canonical_slot_hash(
            slot, candidate.slots.get(slot, ""), kind=cand_kind
        ) != canonical_slot_hash(slot, baseline.slots.get(slot, ""), kind=base_kind):
            changed.append(slot)
    return changed


def _coerce_finite_float(value: Any, default: float = 0.0) -> float:
    if isinstance(value, bool) or value is None:
        return default
    try:
        converted = float(value)
    except (TypeError, ValueError):
        return default
    return converted if math.isfinite(converted) else default


def _neutral_default_for(template_value: Any) -> Any:
    if isinstance(template_value, bool):
        return False
    if isinstance(template_value, int):
        return 0
    if isinstance(template_value, float):
        return 0.0
    if isinstance(template_value, str):
        return ""
    if template_value is None:
        return None
    if isinstance(template_value, Mapping):
        return {}
    if isinstance(template_value, Sequence):
        return []
    return None


def _clone_default(value: Any) -> Any:
    if isinstance(value, Mapping):
        return dict(value)
    if isinstance(value, list):
        return list(value)
    if isinstance(value, tuple):
        return list(value)
    return value


def _normalize_mapping_with_template(
    raw: Mapping[str, Any],
    template: Mapping[str, Any],
    explicit_defaults: Mapping[str, Any],
) -> dict[str, Any]:
    out: dict[str, Any] = {
        str(k): _neutral_default_for(v) for k, v in template.items()
    }
    for k, v in explicit_defaults.items():
        out[str(k)] = _clone_default(v)
    for k, v in raw.items():
        key = str(k)
        out[key] = dict(v) if isinstance(v, Mapping) else v

    # Preserve mathematical consistency on omitted derived keys.
    if "support_weight" in out and "support_weight" not in raw and "support" in raw:
        support_val = max(0.0, _coerce_finite_float(out.get("support"), 1.0))
        out["support_weight"] = 2.0 * (support_val / (support_val + 1.0))

    if (
        "unconditional_signal" in out
        and "continuation_value" in out
    ):
        sig = _coerce_finite_float(out.get("unconditional_signal"), 0.0)
        cont = _coerce_finite_float(out.get("continuation_value"), 0.0)
        if "signal_lower" in out and "signal_lower" not in raw:
            out["signal_lower"] = sig
        if "signal_upper" in out and "signal_upper" not in raw:
            out["signal_upper"] = sig
        sig_lo = _coerce_finite_float(out.get("signal_lower"), sig)
        sig_hi = _coerce_finite_float(out.get("signal_upper"), sig)
        if "signal_width" in out and "signal_width" not in raw:
            out["signal_width"] = max(0.0, sig_hi - sig_lo)

        if "continuation_lower" in out and "continuation_lower" not in raw:
            out["continuation_lower"] = cont
        if "continuation_upper" in out and "continuation_upper" not in raw:
            out["continuation_upper"] = cont
        cont_lo = _coerce_finite_float(out.get("continuation_lower"), cont)
        cont_hi = _coerce_finite_float(out.get("continuation_upper"), cont)
        if "continuation_width" in out and "continuation_width" not in raw:
            out["continuation_width"] = max(0.0, cont_hi - cont_lo)

        if "credal_width" in out and "credal_width" not in raw:
            sw = _coerce_finite_float(out.get("signal_width"), max(0.0, sig_hi - sig_lo))
            cw = _coerce_finite_float(
                out.get("continuation_width"), max(0.0, cont_hi - cont_lo)
            )
            out["credal_width"] = sw + cw
        if "safety_value" in out and "safety_value" not in raw:
            exp_risk = _coerce_finite_float(out.get("expected_risk"), 0.0)
            is_term = bool(out.get("terminal_transition", False))
            out["safety_value"] = -exp_risk - (1.0 if is_term else 0.0)
        if "total_value" in out and "total_value" not in raw:
            out["total_value"] = sig + cont

    # Derived prior-predictive surprisal keys for observation payloads.
    if (
        "actor_prior" in out
        and "label_likelihoods" in out
        and (
            ("expected_action_likelihood" in out and "expected_action_likelihood" not in raw)
            or ("prior_plausibility" in out and "prior_plausibility" not in raw)
            or ("prior_surprise" in out and "prior_surprise" not in raw)
            or ("actor_frequency_excess" in out and "actor_frequency_excess" not in raw)
        )
    ):
        actor_prior = out.get("actor_prior")
        label_ll = out.get("label_likelihoods")
        raw_labels = out.get("labels")
        if isinstance(actor_prior, Mapping) and isinstance(label_ll, Mapping):
            labels = (
                [str(lbl) for lbl in raw_labels]
                if isinstance(raw_labels, Sequence)
                and not isinstance(raw_labels, (str, bytes))
                and raw_labels
                else [str(lbl) for lbl in label_ll]
            )
            prior_mass = sum(
                max(0.0, _coerce_finite_float(actor_prior.get(lbl, 0.0), 0.0))
                for lbl in labels
            )
            peak_ll = max(
                (
                    max(0.0, _coerce_finite_float(label_ll.get(lbl, 0.0), 0.0))
                    for lbl in labels
                    if _coerce_finite_float(actor_prior.get(lbl, 0.0), 0.0) > 1e-12
                ),
                default=0.0,
            )
            if peak_ll > 0.0 and prior_mass > 0.0:
                exp_ll = (
                    sum(
                        max(0.0, _coerce_finite_float(actor_prior.get(lbl, 0.0), 0.0))
                        * max(0.0, _coerce_finite_float(label_ll.get(lbl, 0.0), 0.0))
                        for lbl in labels
                    )
                    / prior_mass
                )
                prior_plaus = max(0.0, min(1.0, exp_ll / max(peak_ll, 1e-12)))
            else:
                exp_ll = 0.0
                prior_plaus = 1.0
            prior_surp = max(0.0, min(1.0, 1.0 - prior_plaus))
            if "expected_action_likelihood" in out and "expected_action_likelihood" not in raw:
                out["expected_action_likelihood"] = float(exp_ll)
            if "prior_plausibility" in out and "prior_plausibility" not in raw:
                out["prior_plausibility"] = float(prior_plaus)
            if "prior_surprise" in out and "prior_surprise" not in raw:
                out["prior_surprise"] = float(prior_surp)
            if "actor_frequency_excess" in out and "actor_frequency_excess" not in raw:
                choice_count = int(_coerce_finite_float(out.get("choice_count"), 2.0))
                actor_total = int(_coerce_finite_float(out.get("actor_total_actions"), 0.0))
                actor_share = _coerce_finite_float(out.get("actor_action_share"), 0.0)
                if choice_count >= 2 and actor_total > 0:
                    exp_rate = (
                        max(1e-3, min(1.0, exp_ll))
                        if peak_ll <= 1.0
                        else (1.0 / float(max(1, choice_count)))
                    )
                    out["actor_frequency_excess"] = float(actor_share - exp_rate)
                else:
                    out["actor_frequency_excess"] = 0.0

    return out


class SlotSpec(BaseModel):
    """Declarative contract for one evolvable genome slot."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str
    kind: SlotKind
    role: SlotRole | None = None
    requires_communication: bool = False
    entrypoint: str | None = None
    return_kind: SlotReturnKind = "text"
    allowed_return_keys: frozenset[str] = Field(default_factory=frozenset)
    scalar_bounds: dict[str, tuple[float, float]] = Field(default_factory=dict)
    int_bounds: dict[str, tuple[int, int]] = Field(default_factory=dict)
    map_value_bounds: dict[str, tuple[float, float]] = Field(default_factory=dict)
    sequence_choices: dict[str, frozenset[str]] = Field(default_factory=dict)
    required_sequence_items: dict[str, frozenset[str]] = Field(default_factory=dict)
    bool_keys: frozenset[str] = Field(default_factory=frozenset)
    id_collection_keys: frozenset[str] = Field(default_factory=frozenset)
    payload_defaults: dict[str, Any] = Field(default_factory=dict)
    nested_sequence_defaults: dict[str, dict[str, Any]] = Field(default_factory=dict)
    contract_samples: tuple[dict[str, Any], ...] = ()
    contract_doc: str = ""
    seed_content: str = ""

    @field_validator("name")
    @classmethod
    def _clean_name(cls, value: str) -> str:
        clean = str(value).strip()
        if not clean:
            raise ValueError("slot name must be non-empty")
        return clean

    @field_validator(
        "scalar_bounds",
        "int_bounds",
        "map_value_bounds",
        "sequence_choices",
        "required_sequence_items",
        "payload_defaults",
        mode="before",
    )
    @classmethod
    def _coerce_mapping(cls, value: Any) -> Any:
        if isinstance(value, Mapping):
            return dict(value)
        return value

    @field_validator("nested_sequence_defaults", mode="before")
    @classmethod
    def _coerce_nested_defaults(cls, value: Any) -> Any:
        if isinstance(value, Mapping):
            return {
                str(k): dict(v) if isinstance(v, Mapping) else {}
                for k, v in value.items()
            }
        return value

    @field_validator("contract_samples", mode="before")
    @classmethod
    def _coerce_samples(cls, value: Any) -> Any:
        if value is None:
            return ()
        return tuple(dict(sample) for sample in value)

    @model_validator(mode="after")
    def _validate_entrypoint(self) -> SlotSpec:
        if self.kind == "python" and not self.entrypoint:
            raise ValueError(f"python slot {self.name!r} requires an entrypoint")
        return self

    @property
    def is_python(self) -> bool:
        return self.kind == "python"

    def normalize_payload(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        """Backfills missing guaranteed contract keys without clobbering present keys."""
        template: Mapping[str, Any] = (
            self.contract_samples[0] if self.contract_samples else {}
        )
        out = _normalize_mapping_with_template(payload, template, self.payload_defaults)

        seq_keys: set[str] = set(self.nested_sequence_defaults)
        for key, tmpl_val in template.items():
            if (
                isinstance(tmpl_val, Sequence)
                and not isinstance(tmpl_val, (str, bytes))
                and tmpl_val
                and isinstance(tmpl_val[0], Mapping)
            ):
                seq_keys.add(str(key))

        for seq_key in seq_keys:
            raw_seq = out.get(seq_key)
            if not isinstance(raw_seq, Sequence) or isinstance(raw_seq, (str, bytes)):
                continue
            tmpl_seq = template.get(seq_key)
            item_template: Mapping[str, Any] = (
                tmpl_seq[0]
                if isinstance(tmpl_seq, Sequence)
                and not isinstance(tmpl_seq, (str, bytes))
                and tmpl_seq
                and isinstance(tmpl_seq[0], Mapping)
                else {}
            )
            item_defaults = self.nested_sequence_defaults.get(seq_key, {})
            out[seq_key] = [
                _normalize_mapping_with_template(item, item_template, item_defaults)
                if isinstance(item, Mapping)
                else item
                for item in raw_seq
            ]
        return out


class GenomeSchema(BaseModel):
    """A complete, ordered set of evolvable slots."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    slots: dict[str, SlotSpec]
    architecture_overview: str = ""

    @field_validator("slots", mode="before")
    @classmethod
    def _coerce_slots(cls, value: Any) -> dict[str, SlotSpec]:
        if not isinstance(value, Mapping):
            raise TypeError("GenomeSchema.slots must be a mapping")
        clean = {str(key): val for key, val in value.items()}
        if not clean:
            raise ValueError("genome schema requires at least one slot")
        return clean

    def slot_names(self) -> tuple[str, ...]:
        return tuple(self.slots)

    def python_slots(self, *, communication_enabled: bool = True) -> tuple[SlotSpec, ...]:
        return tuple(
            spec
            for spec in self.slots.values()
            if spec.is_python and (communication_enabled or not spec.requires_communication)
        )

    def markdown_slots(self, *, communication_enabled: bool = True) -> tuple[SlotSpec, ...]:
        return tuple(
            spec
            for spec in self.slots.values()
            if not spec.is_python and (communication_enabled or not spec.requires_communication)
        )

    def communication_slots(self) -> tuple[SlotSpec, ...]:
        return tuple(spec for spec in self.slots.values() if spec.requires_communication)

    def expected_functions(self) -> dict[str, str]:
        return {
            spec.name: str(spec.entrypoint)
            for spec in self.slots.values()
            if spec.is_python and spec.entrypoint
        }

    def seed_slots(self) -> dict[str, str]:
        return {name: spec.seed_content for name, spec in self.slots.items()}

    def slot_kinds(self) -> dict[str, SlotKind]:
        return {name: spec.kind for name, spec in self.slots.items()}

    def slot(self, name: str) -> SlotSpec:
        if name not in self.slots:
            raise KeyError(f"unknown genome slot {name!r}")
        return self.slots[name]

    def has_role(self, role: SlotRole) -> bool:
        return any(spec.role == role for spec in self.slots.values())

    def slot_for_role(self, role: SlotRole) -> SlotSpec:
        for spec in self.slots.values():
            if spec.role == role:
                return spec
        raise KeyError(f"genome schema has no slot with role {role!r}")

    def slot_name_for_role(self, role: SlotRole) -> str:
        return self.slot_for_role(role).name

    def target_slots(
        self,
        *,
        requested: Sequence[str] | None = None,
        communication_enabled: bool = True,
    ) -> tuple[str, ...]:
        """Returns requested slots, gated by channel availability when unrequested."""
        if requested is not None:
            missing = [name for name in requested if name not in self.slots]
            if missing:
                raise KeyError(f"unknown target genome slots: {missing}")
            return tuple(str(name) for name in requested)
        return tuple(
            name
            for name, spec in self.slots.items()
            if communication_enabled or not spec.requires_communication
        )


class HarnessGenome(BaseModel):
    """Immutable snapshot of the bounded evolvable artifacts."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    genome_id: str
    generation: int = 0
    parent_ids: tuple[str, ...] = ()
    slots: dict[str, str] = Field(default_factory=dict)
    slot_kinds: dict[str, SlotKind] = Field(default_factory=dict)

    @field_validator("slots", "slot_kinds", mode="before")
    @classmethod
    def _coerce_mapping(cls, value: Any) -> Any:
        if isinstance(value, Mapping):
            return {str(k): v for k, v in value.items()}
        return value

    @model_validator(mode="after")
    def _default_slot_kinds(self) -> HarnessGenome:
        merged: dict[str, SlotKind] = dict(self.slot_kinds)
        changed = False
        for slot_name in self.slots:
            if slot_name not in merged:
                inferred = infer_slot_kind(slot_name)
                if inferred is not None:
                    merged[slot_name] = inferred
                    changed = True
        if changed:
            object.__setattr__(self, "slot_kinds", merged)
        return self

    def slot(self, name: str) -> str:
        if name not in self.slots:
            raise KeyError(f"unknown genome slot {name!r}")
        return self.slots[name]

    def with_slot(self, name: str, value: str) -> HarnessGenome:
        return self.with_slots({str(name): str(value)})

    def with_slots(
        self,
        updates: Mapping[str, str],
        *,
        genome_id: str | None = None,
        generation: int | None = None,
        parent_ids: Sequence[str] | None = None,
    ) -> HarnessGenome:
        updated = dict(self.slots)
        updated.update({str(key): str(value) for key, value in updates.items()})
        return HarnessGenome(
            genome_id=self.genome_id if genome_id is None else str(genome_id),
            generation=self.generation if generation is None else int(generation),
            parent_ids=self.parent_ids if parent_ids is None else tuple(str(p) for p in parent_ids),
            slots=updated,
            slot_kinds=dict(self.slot_kinds),
        )

    @property
    def genome_hash(self) -> str:
        """Single canonical digest used across archive, optimizers, and reports."""
        return canonical_genome_hash(self)

    @property
    def raw_content_hash(self) -> str:
        """Diagnostic byte-exact digest of all slot contents (sensitive to formatting)."""
        digest = hashlib.sha256()
        for name in sorted(self.slots):
            digest.update(name.encode("utf-8"))
            digest.update(b"\0")
            digest.update(self.slots[name].encode("utf-8"))
            digest.update(b"\0")
        return digest.hexdigest()


class ReflectiveCase(BaseModel):
    """Compact, slot- or role-targeted post-mortem case produced by the critic."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    case_id: str = "case"
    target_slot: str = ""
    target_role: SlotRole | None = None
    category: str = "general"
    summary: str = ""
    step: int = 0
    severity: float = 0.5
    evidence: tuple[str, ...] = ()
    metrics: dict[str, float] = Field(default_factory=dict)
    metadata: dict[str, Any] = Field(default_factory=dict)

    @field_validator("metrics", "metadata", mode="before")
    @classmethod
    def _coerce_mapping(cls, value: Any) -> Any:
        if isinstance(value, Mapping):
            return dict(value)
        return value

    def resolved_slot(self, schema: GenomeSchema) -> str:
        """Resolves this case's concrete slot name against ``schema``."""
        if self.target_slot and self.target_slot in schema.slots:
            return self.target_slot
        if self.target_role is not None and schema.has_role(self.target_role):
            return schema.slot_name_for_role(self.target_role)
        if self.target_slot:
            return self.target_slot
        return schema.slot_names()[0]


__all__ = [
    "GenomeSchema",
    "HarnessGenome",
    "ReflectiveCase",
    "SlotKind",
    "SlotReturnKind",
    "SlotRole",
    "SlotSpec",
    "canonical_changed_slots",
    "canonical_genome_hash",
    "canonical_slot_hash",
    "infer_slot_kind",
    "normalized_python_ast_hash",
    "slot_references_key",
]
