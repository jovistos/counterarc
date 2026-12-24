"""Automated v2 benchmark report integrity gates & Markdown table generator.

Enforces 6 hard gates before any run JSON can enter published benchmark tables:
  1. ``schema_version == 2``
  2. ``split == "sealed_report"``
  3. Unique canonical 6-slot ``genome_hash`` per ``(env, opponent)``
  4. Non-empty AST/prompt diff vs ``gen0`` for non-baseline rows
  5. ``anti_cipher.passed == True`` and ``speech_fallback_rate <= 0.10``
  6. Mandatory paired CI (3-element ``utility_delta_ci``) and p-value columns
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from counterarc.archive.rung0_gate import canonical_changed_slots, canonical_genome_hash
from counterarc.core.genome_schema import GEN0_GENOME, HarnessGenome

REPORT_SCHEMA_VERSION = 2
MAX_SPEECH_FALLBACK_RATE = 0.10


def infer_split_provenance(preset_name: str | None, override: str | None = None) -> str:
    """Maps a preset deck name to canonical provenance: ``train | select | sealed_report``."""
    if override and str(override).strip():
        clean = str(override).strip().lower()
        if clean in {"train", "select", "sealed_report"}:
            return clean
        raise ValueError(f"invalid --split {override!r}; expected train, select, or sealed_report")
    low = str(preset_name or "").strip().lower()
    if any(tok in low for tok in ("holdout", "report", "sealed", "full_240")):
        return "sealed_report"
    if any(tok in low for tok in ("val", "select")):
        return "select"
    return "train"


def _speech_fallback_rate(payload: Mapping[str, Any]) -> float:
    sr = payload.get("sealed_report")
    sources: list[Any] = []
    if isinstance(sr, Mapping):
        sources.append(sr.get("candidate"))
    sources.append(payload.get("candidate"))
    for candidate in sources:
        if isinstance(candidate, Mapping):
            if "speech_fallback_rate" in candidate:
                return float(candidate["speech_fallback_rate"])
            counters = candidate.get("counters")
            if isinstance(counters, Mapping):
                speeches = int(counters.get("speeches", 0))
                fallbacks = int(counters.get("speech_fallbacks", 0))
                if speeches > 0:
                    return fallbacks / float(speeches)
    champion = payload.get("champion")
    if isinstance(champion, Mapping):
        meta = champion.get("metadata")
        if isinstance(meta, Mapping):
            feas = meta.get("feasibility")
            if isinstance(feas, Mapping):
                viols = feas.get("violations")
                if isinstance(viols, Mapping) and "speech_fallback_rate" in viols:
                    return MAX_SPEECH_FALLBACK_RATE + float(viols["speech_fallback_rate"])
    return 0.0


def _extract_ci_and_p(
    payload: Mapping[str, Any],
) -> tuple[list[float] | None, float | None, float | None]:
    sr = payload.get("sealed_report")
    src = sr if isinstance(sr, Mapping) else payload
    raw_ci = src.get("utility_delta_ci")
    ci: list[float] | None = None
    if isinstance(raw_ci, list) and len(raw_ci) == 3:
        ci = [float(x) for x in raw_ci]
    elif all(k in src for k in ("mean_utility_delta", "ci_low", "ci_high")):
        ci = [
            float(src["mean_utility_delta"]),
            float(src["ci_low"]),
            float(src["ci_high"]),
        ]
    sf_p = src.get("sign_flip_p")
    mc_p = src.get("mcnemar_p")
    return (
        ci,
        (float(sf_p) if sf_p is not None else None),
        (float(mc_p) if mc_p is not None else None),
    )


_BASELINE_GENOME_IDS = frozenset(
    {"gen0", "gen-0", "seed", GEN0_GENOME.genome_id.strip().lower()}
)


def _is_baseline_row(payload: Mapping[str, Any]) -> bool:
    if str(payload.get("command") or "").strip().lower() in {"evolve", "ablate"}:
        return False
    gid = str(payload.get("genome_id") or "").strip().lower()
    if gid in _BASELINE_GENOME_IDS:
        return True
    champion = payload.get("champion")
    if isinstance(champion, Mapping):
        return (
            str(champion.get("genome_id") or "").strip().lower()
            in _BASELINE_GENOME_IDS
        )
    return False


def _genome_hash(payload: Mapping[str, Any]) -> str:
    raw = payload.get("genome_hash")
    if raw:
        return str(raw)
    champion = payload.get("champion")
    if isinstance(champion, Mapping) and champion.get("genome_hash"):
        return str(champion["genome_hash"])
    return ""


def _anti_cipher_passed(payload: Mapping[str, Any]) -> bool:
    sr = payload.get("sealed_report")
    if isinstance(sr, Mapping) and "anti_cipher_passed" in sr:
        if not bool(sr.get("anti_cipher_passed")):
            return False
    ac = payload.get("anti_cipher")
    if isinstance(ac, Mapping):
        return bool(ac.get("passed", False))
    champion = payload.get("champion")
    if isinstance(champion, Mapping):
        meta = champion.get("metadata")
        if isinstance(meta, Mapping) and "anti_cipher_passed" in meta:
            return bool(meta["anti_cipher_passed"])
    return False


def _changed_slots_vs_gen0(payload: Mapping[str, Any]) -> list[str]:
    # Recompute canonical AST / stripped-comment diff whenever slots are embedded
    # so whitespace or ``# Reflection`` comment changes cannot bypass Gate 4.
    champion = payload.get("champion")
    slot_map: Mapping[str, Any] | None = None
    if isinstance(champion, Mapping) and isinstance(champion.get("slots"), Mapping):
        slot_map = champion["slots"]
    elif isinstance(payload.get("slots"), Mapping):
        slot_map = payload["slots"]
    if slot_map is not None:
        cand_genome = HarnessGenome(
            genome_id=str(payload.get("genome_id") or "candidate"),
            slots={str(k): str(v) for k, v in slot_map.items()},
        )
        return canonical_changed_slots(cand_genome, GEN0_GENOME)
    raw = payload.get("changed_slots_vs_gen0")
    if isinstance(raw, list):
        return [str(s) for s in raw]
    raw2 = payload.get("changed_slots")
    if isinstance(raw2, list):
        return [str(s) for s in raw2]
    return []


def validate_report_record(
    payload: Mapping[str, Any],
    *,
    path: str,
    seen_hashes: set[tuple[str, str, str]],
    allow_stub_speech: bool = False,
    gen0_hash: str | None = None,
) -> tuple[bool, list[str], dict[str, Any]]:
    """Validates a single run JSON against all 6 automated report integrity gates."""
    errors: list[str] = []

    sv = payload.get("schema_version")
    if sv != REPORT_SCHEMA_VERSION:
        errors.append(
            f"gate1_schema_version: expected {REPORT_SCHEMA_VERSION}, got {sv!r}"
        )

    split = str(payload.get("split") or "")
    if split != "sealed_report":
        errors.append(f"gate2_split: expected 'sealed_report', got {split!r}")

    env = str(payload.get("env") or "unknown")
    raw_opp = payload.get("opponent_id")
    if not raw_opp:
        maybe_opp = payload.get("opponent")
        raw_opp = maybe_opp if isinstance(maybe_opp, str) else "default"
    opp = str(raw_opp)
    ghash = _genome_hash(payload)
    if not ghash:
        errors.append("gate3_genome_hash: missing canonical 6-slot genome_hash")
    else:
        dedup_key = (env, opp, ghash)
        if dedup_key in seen_hashes:
            errors.append(
                f"gate3_duplicate_hash: duplicate genome_hash {ghash[:12]} for {env} vs {opp}"
            )
        seen_hashes.add(dedup_key)

    is_base = _is_baseline_row(payload)
    changed = _changed_slots_vs_gen0(payload)
    effective_gen0_hash = gen0_hash or canonical_genome_hash(GEN0_GENOME)
    if not is_base:
        if effective_gen0_hash and ghash and ghash == effective_gen0_hash:
            errors.append("gate4_noop_diff: genome_hash equals gen0 baseline")
        elif not changed and payload.get("command") in {"evolve", "ablate"}:
            errors.append("gate4_noop_diff: missing non-empty changed_slots_vs_gen0")

    ac_ok = _anti_cipher_passed(payload)
    if not ac_ok:
        errors.append("gate5_anti_cipher: anti_cipher.passed is not True")
    fb_rate = _speech_fallback_rate(payload)
    is_stub = str(payload.get("provider") or "").lower() == "stub"
    if not (allow_stub_speech and is_stub) and fb_rate > MAX_SPEECH_FALLBACK_RATE:
        errors.append(
            f"gate5_speech_fallback: {fb_rate:.4f} > {MAX_SPEECH_FALLBACK_RATE:.2f}"
        )

    ci, sf_p, mc_p = _extract_ci_and_p(payload)
    if ci is None or len(ci) != 3:
        errors.append("gate6_paired_ci: missing 3-element utility_delta_ci")
    if sf_p is None and mc_p is None:
        errors.append("gate6_pvalue: missing sign_flip_p and mcnemar_p")

    sr_raw = payload.get("sealed_report")
    sr_cand = (
        sr_raw.get("candidate")
        if isinstance(sr_raw, Mapping) and isinstance(sr_raw.get("candidate"), Mapping)
        else None
    )
    cand_raw = sr_cand if sr_cand is not None else payload.get("candidate")
    cand: Mapping[str, Any] = cand_raw if isinstance(cand_raw, Mapping) else {}
    opp_agg_raw = payload.get("opponent")
    opp_agg: Mapping[str, Any] = (
        opp_agg_raw if isinstance(opp_agg_raw, Mapping) else {}
    )
    champ_raw = payload.get("champion")
    champ: Mapping[str, Any] = champ_raw if isinstance(champ_raw, Mapping) else {}
    if isinstance(sr_raw, Mapping):
        delta_ref = f"vs {sr_raw.get('reference_baseline') or 'gen0'}"
    else:
        delta_ref = f"vs {opp}"
    row = {
        "path": path,
        "env": env,
        "command": str(payload.get("command") or ""),
        "genome_id": str(payload.get("genome_id") or champ.get("genome_id") or ""),
        "genome_hash": ghash[:12] if ghash else "",
        "opponent": opp,
        "provider": str(payload.get("provider") or ""),
        "split": split,
        "presets": int(payload.get("presets") or 0),
        "win_rate": float(cand.get("win_rate", 0.0)) if cand else None,
        "mean_norm_u": (
            float(cand.get("mean_normalized_utility", 0.0)) if cand else None
        ),
        "brier": cand.get("brier_score") if cand else None,
        "side_brier": cand.get("side_brier_score") if cand else None,
        "opponent_brier": opp_agg.get("brier_score") if opp_agg else None,
        "opponent_side_brier": opp_agg.get("side_brier_score") if opp_agg else None,
        "delta_ref": delta_ref,
        "utility_delta_ci": ci,
        "sign_flip_p": sf_p,
        "mcnemar_p": mc_p,
        "anti_cipher_passed": ac_ok,
        "speech_fallback_rate": round(fb_rate, 4),
        "tokens_per_deal": float(payload.get("tokens_per_deal") or 0.0),
        "changed_slots": changed,
        "errors": errors,
    }
    return (not errors, errors, row)


def render_markdown_table(rows: Sequence[Mapping[str, Any]]) -> str:
    lines = [
        "| Env | Genome | Hash | Opp | Provider | Split | U_norm | Delta Ref | Delta [95% CI] | p (SF / McN) | Anti-Cipher | Fallback |",
        "| --- | --- | --- | --- | --- | --- | ---: | --- | --- | --- | :---: | ---: |",
    ]
    for r in rows:
        u_str = f"{r['mean_norm_u']:.3f}" if r.get("mean_norm_u") is not None else "—"
        d_ref = str(r.get("delta_ref") or f"vs {r.get('opponent', 'opp')}")
        ci = r.get("utility_delta_ci")
        if ci and len(ci) == 3:
            ci_str = f"{ci[0]:+.3f} [{ci[1]:+.3f}, {ci[2]:+.3f}]"
        else:
            ci_str = "—"
        sf_s = f"{r['sign_flip_p']:.4f}" if r.get("sign_flip_p") is not None else "—"
        mc_s = f"{r['mcnemar_p']:.4f}" if r.get("mcnemar_p") is not None else "—"
        ac_s = "PASS" if r.get("anti_cipher_passed") else "FAIL"
        lines.append(
            f"| {r['env']} | `{r['genome_id']}` | `{r['genome_hash']}` | `{r['opponent']}` "
            f"| `{r['provider']}` | `{r['split']}` | {u_str} | `{d_ref}` | {ci_str} | {sf_s} / {mc_s} "
            f"| {ac_s} | {r['speech_fallback_rate']:.3f} |"
        )
    return "\n".join(lines) + "\n"


def build_report(
    input_paths: Sequence[str | Path],
    *,
    output_md: str | Path | None = None,
    output_json: str | Path | None = None,
    allow_stub_speech: bool = False,
    strict: bool = True,
) -> dict[str, Any]:
    """Validates input run JSONs and renders a gated Markdown benchmark table."""
    files: list[Path] = []
    for raw in input_paths:
        p = Path(raw)
        if p.is_dir():
            files.extend(sorted(p.glob("*.json")))
        elif p.is_file():
            files.append(p)
        else:
            raise FileNotFoundError(f"report input not found: {p}")

    payloads: list[tuple[Path, dict[str, Any]]] = []
    gen0_hashes: dict[str, str] = {}
    for fpath in files:
        data = json.loads(fpath.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            continue
        payloads.append((fpath, data))
        if _is_baseline_row(data):
            gh = _genome_hash(data)
            if gh:
                gen0_hashes[str(data.get("env") or "")] = gh

    seen_hashes: set[tuple[str, str, str]] = set()
    accepted: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []
    for fpath, data in payloads:
        env = str(data.get("env") or "")
        ok, errs, row = validate_report_record(
            data,
            path=str(fpath),
            seen_hashes=seen_hashes,
            allow_stub_speech=allow_stub_speech,
            gen0_hash=gen0_hashes.get(env),
        )
        if ok:
            accepted.append(row)
        else:
            rejected.append({"path": str(fpath), "errors": errs, "row": row})

    markdown = render_markdown_table(accepted)
    if output_md is not None:
        out_p = Path(output_md)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(markdown, encoding="utf-8")

    summary: dict[str, Any] = {
        "schema_version": REPORT_SCHEMA_VERSION,
        "accepted_count": len(accepted),
        "rejected_count": len(rejected),
        "accepted": accepted,
        "rejected": rejected,
        "markdown": markdown,
    }
    if output_json is not None:
        out_j = Path(output_json)
        out_j.parent.mkdir(parents=True, exist_ok=True)
        out_j.write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")
    if strict and rejected:
        raise ValueError(
            f"build-report rejected {len(rejected)} file(s): "
            + "; ".join(f"{r['path']}={r['errors']}" for r in rejected[:3])
        )
    return summary


__all__ = [
    "MAX_SPEECH_FALLBACK_RATE",
    "REPORT_SCHEMA_VERSION",
    "build_report",
    "infer_split_provenance",
    "render_markdown_table",
    "validate_report_record",
]
