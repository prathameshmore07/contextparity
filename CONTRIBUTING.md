# Contributing to ContextParity

Thank you for contributing to ContextParity. Because this library is intended for
scientifically credible AI evaluation research, contributions should prioritize
correctness, mathematical honesty, reproducibility, and minimal dependencies.

## Development Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip setuptools wheel build
python -m pip install -e ".[dev]"
# Optional: Hugging Face tokenizers & PyTorch inference
python -m pip install -e ".[eval]"
```

> **Note (macOS Python 3.14):** If an editable `.pth` file receives the macOS
> `UF_HIDDEN` attribute and imports fail, install the built wheel instead:
> `python -m pip install --no-build-isolation --no-deps .`

## Quality Gates

Every pull request must pass:

```bash
ruff check src tests scripts
mypy src/contextparity
pytest
python -m build --no-isolation --outdir dist/
```

## Research & Algorithmic Standards

1. **Never assume additive token counts** or unverified monotone pruning on subword tokenizers.
2. **Never claim optimality or infeasibility is proven** unless mathematically justified (`exact_proven`, `monotone_proven`, `infeasible_proven`).
3. **Never mark AI-generated translations as `human_verified`.** Always record dataset license, revision, and provenance.
4. **Never pass `evidence_section_ids` or `reference_answer` into matching algorithms.**
5. **Report negative and null results honestly.** Do not fabricate numbers or hide failed/empty cases.
