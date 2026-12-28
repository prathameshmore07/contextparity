"""End-to-end tests for budget audit and paired model experiment orchestration."""

from __future__ import annotations

from pathlib import Path

from contextparity.evaluation import export_audit_bundle, run_budget_audit, run_model_experiment
from contextparity.inference import EvidencePresenceOracle
from contextparity.schemas import AlignedExample
from contextparity.stats import exact_match_score
from contextparity.tokenization import ByteTokenizerAdapter


def test_run_budget_audit_and_export(
    sample_examples: list[AlignedExample], byte_tokenizer: ByteTokenizerAdapter, tmp_path: Path
) -> None:
    audit = run_budget_audit(
        sample_examples,
        byte_tokenizer,
        budget=1100,
        languages=["en", "hi", "mr"],
        truncation_strategy="right",
        matching_strategy="shared_prefix",
        seed=42,
    )
    assert audit["validation"]["valid"] is True
    assert audit["matched_context"]["summary"]["consistent_rate"] == 1.0
    assert audit["matched_context"]["summary"]["mean_retention_gap"] == 0.0
    assert audit["matched_context"]["summary"]["examples_with_budget_violations"] == 0
    assert audit["tokenization_diagnostics"]["total_prompts_checked"] == len(sample_examples) * 3

    paths = export_audit_bundle(audit, tmp_path / "audit_out")
    assert paths["audit_report"].exists()
    assert paths["matched_dataset"].exists()
    assert (
        paths["matched_dataset"].read_text(encoding="utf-8").strip().count("\n")
        == len(sample_examples) - 1
    )


def test_run_model_experiment_with_synthetic_oracle(
    simple_example: AlignedExample, byte_tokenizer: ByteTokenizerAdapter
) -> None:
    oracle = EvidencePresenceOracle(
        {
            "Fact one is alpha.": "alpha",
            "पहला तथ्य अल्फ़ा है।": "अल्फ़ा",
            "पहिले तथ्य अल्फा आहे।": "अल्फा",
        }
    )
    result = run_model_experiment(
        [simple_example],
        byte_tokenizer,
        oracle,
        budget=400,
        languages=["en", "hi", "mr"],
        truncation_strategy="right",
        matching_strategy="shared_prefix",
        scorer=exact_match_score,
        reference_language="en",
        seed=42,
    )
    stats = result["statistics"]["all_samples"]
    assert "full_context" in stats["by_condition"]
    assert "conventional_truncation" in stats["by_condition"]
    assert "mandatory_preserving_truncation" in stats["by_condition"]
    assert "matched_context" in stats["by_condition"]
    assert stats["by_condition"]["full_context"]["en"]["accuracy_wilson_ci"]["estimate"] == 1.0
    assert stats["by_condition"]["full_context"]["hi"]["accuracy_wilson_ci"]["estimate"] == 1.0
    assert stats["by_condition"]["matched_context"]["en"]["budget_violations"] == 0
    assert stats["by_condition"]["matched_context"]["hi"]["budget_violations"] == 0
