from __future__ import annotations

import json
from pathlib import Path

import pytest

from counterarc.archive.rung0_gate import canonical_genome_hash
from counterarc.runtime.schema import GEN0_GENOME
from counterarc.suite.report import (
    build_report,
    infer_split_provenance,
    validate_report_record,
)


def test_report_integrity_gates_and_build_report(tmp_path: Path) -> None:
    assert infer_split_provenance("holdout") == "sealed_report"
    assert infer_split_provenance("val") == "select"
    assert infer_split_provenance("train") == "train"

    gen0_hash = canonical_genome_hash(GEN0_GENOME)
    valid_gen0 = {
        "schema_version": 2,
        "command": "crossplay",
        "env": "leduc",
        "genome_id": "gen0",
        "genome_hash": gen0_hash,
        "opponent": "naive",
        "provider": "stub",
        "split": "sealed_report",
        "presets": 16,
        "candidate": {"win_rate": 0.5, "mean_normalized_utility": 0.52, "counters": {"speeches": 0}},
        "utility_delta_ci": [0.02, -0.01, 0.05],
        "sign_flip_p": 0.25,
        "mcnemar_p": 0.5,
        "anti_cipher": {"passed": True},
    }
    p_valid = tmp_path / "valid.json"
    p_valid.write_text(json.dumps(valid_gen0), encoding="utf-8")

    # Duplicate hash rejected by gate 3
    seen: set[tuple[str, str, str]] = set()
    ok1, errs1, _ = validate_report_record(valid_gen0, path="a.json", seen_hashes=seen)
    ok2, errs2, _ = validate_report_record(valid_gen0, path="b.json", seen_hashes=seen)
    assert ok1 and not errs1
    assert not ok2 and any("gate3_duplicate_hash" in e for e in errs2)

    # Wrong schema/split/anti-cipher/CI rejected
    bad = dict(valid_gen0, schema_version=1, split="train", anti_cipher={"passed": False}, utility_delta_ci=[])
    bad.pop("sign_flip_p")
    bad.pop("mcnemar_p")
    ok_bad, errs_bad, _ = validate_report_record(bad, path="bad.json", seen_hashes=set())
    assert not ok_bad
    joined = " ".join(errs_bad)
    for tag in ("gate1_schema_version", "gate2_split", "gate5_anti_cipher", "gate6_paired_ci", "gate6_pvalue"):
        assert tag in joined

    res = build_report([p_valid], strict=True)
    assert res["accepted_count"] == 1
    assert res["rejected_count"] == 0
    assert "| leduc |" in res["markdown"]
    assert "| Delta Ref |" in res["markdown"]
    assert "`vs naive`" in res["markdown"]

def test_gate4_uses_canonical_ast_and_comment_stripped_diff() -> None:
    from counterarc.archive.rung0_gate import canonical_changed_slots

    # Whitespace + # Reflection comment on .md and comment on .py must be canonical no-ops
    noop_md = GEN0_GENOME.slots["strategic_playbook.md"] + "\n\n# Reflection note only\n<!-- comment -->\n"
    noop_py = GEN0_GENOME.slots["likelihood_modulator.py"] + "\n# harmless trailing comment\n"
    noop_genome = GEN0_GENOME.with_slots(
        {"strategic_playbook.md": noop_md, "likelihood_modulator.py": noop_py},
        genome_id="noop-mut",
    )
    assert canonical_changed_slots(noop_genome, GEN0_GENOME) == []
    payload = {
        "schema_version": 2,
        "command": "evolve",
        "env": "leduc",
        "genome_id": "noop-mut",
        "genome_hash": canonical_genome_hash(noop_genome),
        "changed_slots_vs_gen0": ["strategic_playbook.md", "likelihood_modulator.py"],
        "champion": {"genome_id": "noop-mut", "slots": dict(noop_genome.slots)},
        "opponent": "cfr",
        "provider": "stub",
        "split": "sealed_report",
        "candidate": {"win_rate": 0.5, "mean_normalized_utility": 0.5, "counters": {"speeches": 0}},
        "sealed_report": {
            "mean_utility_delta": 0.0,
            "ci_low": 0.0,
            "ci_high": 0.0,
            "sign_flip_p": 1.0,
            "mcnemar_p": 1.0,
            "reference_baseline": "gen0",
        },
        "anti_cipher": {"passed": True},
    }
    ok, errs, row = validate_report_record(payload, path="noop.json", seen_hashes=set())
    assert not ok
    assert any("gate4_noop_diff" in e for e in errs)
    assert row["delta_ref"] == "vs gen0"
    assert row["mean_norm_u"] == pytest.approx(0.5)

def test_gate4_accepts_gen0_counterarc_baseline_and_rejects_noop_evolve() -> None:
    gen0_hash = canonical_genome_hash(GEN0_GENOME)
    baseline_payload = {
        "schema_version": 2,
        "command": "crossplay",
        "env": "avalon",
        "genome_id": GEN0_GENOME.genome_id,
        "genome_hash": gen0_hash,
        "opponent_id": "naive",
        "provider": "deepseek",
        "split": "sealed_report",
        "presets": 6,
        "candidate": {
            "win_rate": 0.6,
            "mean_normalized_utility": 0.6,
            "brier_score": 0.07,
            "side_brier_score": 0.03,
            "counters": {"speeches": 20, "speech_fallbacks": 0},
        },
        "opponent": {
            "brier_score": 0.09,
            "side_brier_score": 0.09,
        },
        "utility_delta_ci": [0.2, -0.1, 0.5],
        "sign_flip_p": 0.5,
        "mcnemar_p": 0.5,
        "anti_cipher": {"passed": True},
    }
    ok, errs, row = validate_report_record(
        baseline_payload, path="gen0.json", seen_hashes=set()
    )
    assert ok, f"GEN0_GENOME baseline should pass Gate 4, got {errs}"
    assert row["side_brier"] == pytest.approx(0.03)
    assert row["opponent_side_brier"] == pytest.approx(0.09)

    noop_evolve = {
        "schema_version": 2,
        "command": "evolve",
        "env": "avalon",
        "genome_id": GEN0_GENOME.genome_id,
        "genome_hash": gen0_hash,
        "opponent_id": "naive",
        "provider": "deepseek",
        "split": "sealed_report",
        "presets": 6,
        "candidate": baseline_payload["candidate"],
        "sealed_report": {
            "utility_delta_ci": [0.2, -0.1, 0.5],
            "sign_flip_p": 0.5,
            "mcnemar_p": 0.5,
            "reference_baseline": "gen0",
        },
        "anti_cipher": {"passed": True},
    }
    ok_evo, errs_evo, _ = validate_report_record(
        noop_evolve, path="noop_evolve.json", seen_hashes=set()
    )
    assert not ok_evo
    assert any("gate4_noop_diff" in e for e in errs_evo)


def test_build_report_dir_ignores_summary_and_output_json_artifacts(tmp_path: Path) -> None:
    gen0_hash = canonical_genome_hash(GEN0_GENOME)
    valid_run = {
        "schema_version": 2,
        "command": "crossplay",
        "env": "avalon",
        "genome_id": "gen0",
        "genome_hash": gen0_hash,
        "opponent": "naive",
        "provider": "deepseek",
        "split": "sealed_report",
        "presets": 6,
        "candidate": {
            "win_rate": 0.7,
            "mean_normalized_utility": 0.7,
            "counters": {"speeches": 10, "speech_fallbacks": 0},
        },
        "utility_delta_ci": [0.2, 0.05, 0.35],
        "sign_flip_p": 0.03,
        "mcnemar_p": 0.04,
        "anti_cipher": {"passed": True},
    }
    (tmp_path / "avalon_gen0_holdout.json").write_text(
        json.dumps(valid_run), encoding="utf-8"
    )
    # Non-run artifacts that commonly live inside runs/v2_live/<env>/
    (tmp_path / "champion.json").write_text(
        json.dumps({"genome_id": "champ", "slots": {}}), encoding="utf-8"
    )
    (tmp_path / "best_response.json").write_text(
        json.dumps({"genome_id": "br", "slots": {}}), encoding="utf-8"
    )
    (tmp_path / "custom_meta.json").write_text(
        json.dumps({"notes": "metadata without command"}), encoding="utf-8"
    )

    out_json = tmp_path / "report.json"
    out_md = tmp_path / "report.md"
    first = build_report(
        [tmp_path], output_md=out_md, output_json=out_json, strict=True
    )
    assert first["accepted_count"] == 1
    assert first["rejected_count"] == 0
    assert out_json.exists()

    # Re-running build_report on the same directory must not choke on its own report.json.
    second = build_report(
        [tmp_path], output_md=out_md, output_json=out_json, strict=True
    )
    assert second["accepted_count"] == 1
    assert second["rejected_count"] == 0

    # Even with a custom output_json name inside the same directory, re-running succeeds.
    alt_out = tmp_path / "summary_out.json"
    third = build_report([tmp_path], output_json=alt_out, strict=True)
    assert third["accepted_count"] == 1
    fourth = build_report([tmp_path], output_json=alt_out, strict=True)
    assert fourth["accepted_count"] == 1
