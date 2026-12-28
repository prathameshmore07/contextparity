"""Model inference engine (verified token-ID execution + deterministic runners)."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any, Protocol, runtime_checkable


@runtime_checkable
class ModelRunner(Protocol):
    """Protocol for text-generation backends evaluated by ContextParity."""

    @property
    def name(self) -> str: ...

    def generate(self, prompt_text: str, *, max_new_tokens: int = 64) -> str: ...


class CallableRunner:
    """Wrap any deterministic Python callable ``(prompt_text) -> response``."""

    def __init__(self, fn: Callable[[str], str], *, name: str = "callable_runner") -> None:
        self._fn = fn
        self._name = name

    @property
    def name(self) -> str:
        return self._name

    def generate(self, prompt_text: str, *, max_new_tokens: int = 64) -> str:
        return self._fn(prompt_text)


class EvidencePresenceOracle:
    """SYNTHETIC diagnostic runner for software verification and controlled ablations.

    NOT a language model. Returns the gold answer iff the specified evidence cue
    substring appears intact in the prompt text (otherwise returns ``abstention``).
    Never report outputs from this runner as empirical LLM performance!
    """

    def __init__(
        self,
        cue_to_answer: dict[str, str],
        *,
        abstention: str = "UNKNOWN",
        name: str = "synthetic_evidence_oracle",
    ) -> None:
        self._cue_to_answer = dict(cue_to_answer)
        self._abstention = abstention
        self._name = name

    @property
    def name(self) -> str:
        return self._name

    def generate(self, prompt_text: str, *, max_new_tokens: int = 64) -> str:
        for cue, answer in self._cue_to_answer.items():
            if cue in prompt_text:
                return answer
        return self._abstention


class HuggingFaceCausalLMRunner:
    """Open-weight Hugging Face causal LM runner supporting CPU, CUDA, and Apple MPS.

    Key guarantees:
    1. ``generate_from_token_ids`` feeds the EXACT audited token IDs and attention
       mask directly into ``model.generate()`` without unintended re-tokenization.
    2. Validates ``len(input_ids) + max_new_tokens <= effective_context_limit``
       to prevent hidden truncation or silent positional overflow.
    3. Slices strictly ``[input_len:]`` so prompt tokens are never included in
       scored generated answers.
    4. Uses deterministic greedy decoding (``do_sample=False``) and defaults
       ``trust_remote_code=False`` for safety.
    """

    def __init__(
        self,
        model_id_or_path: str,
        *,
        revision: str | None = None,
        device: str = "auto",
        torch_dtype: str = "auto",
        effective_context_limit: int | None = None,
        trust_remote_code: bool = False,
        hf_kwargs: dict[str, Any] | None = None,
    ) -> None:
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as exc:
            raise ImportError(
                "HuggingFaceCausalLMRunner requires 'torch' and 'transformers'. "
                "Install with: pip install 'contextparity[eval]'"
            ) from exc

        self._torch = torch
        self._name = model_id_or_path

        if device == "auto":
            if torch.cuda.is_available():
                resolved_device = "cuda"
            elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
                resolved_device = "mps"
            else:
                resolved_device = "cpu"
        else:
            resolved_device = device
        self._device = resolved_device

        dtype_arg: Any
        if torch_dtype == "auto":
            if resolved_device == "cuda":
                dtype_arg = torch.bfloat16
            elif resolved_device == "mps":
                dtype_arg = torch.float16
            else:
                dtype_arg = torch.float32
        else:
            dtype_arg = getattr(torch, torch_dtype)

        kwargs = dict(hf_kwargs or {})
        if revision is not None:
            kwargs["revision"] = revision

        self._tokenizer: Any = AutoTokenizer.from_pretrained(
            model_id_or_path,
            trust_remote_code=trust_remote_code,
            **({"revision": revision} if revision is not None else {}),
        )
        self._model: Any = AutoModelForCausalLM.from_pretrained(
            model_id_or_path,
            dtype=dtype_arg,
            trust_remote_code=trust_remote_code,
            **kwargs,
        )
        self._model.to(self._device)
        self._model.eval()  # type: ignore[no-untyped-call]

        cfg_max = getattr(self._model.config, "max_position_embeddings", None)
        if effective_context_limit is not None:
            self._context_limit: int = effective_context_limit
        elif isinstance(cfg_max, int) and cfg_max > 0:
            self._context_limit = cfg_max
        else:
            self._context_limit = 4096

        self._revision: str | None = revision or getattr(self._model.config, "_commit_hash", None)

    @property
    def name(self) -> str:
        return self._name

    @property
    def device(self) -> str:
        return self._device

    @property
    def revision(self) -> str | None:
        return self._revision

    @property
    def effective_context_limit(self) -> int:
        return self._context_limit

    def generate_from_token_ids(
        self,
        token_ids: Sequence[int],
        *,
        attention_mask: Sequence[int] | None = None,
        max_new_tokens: int = 32,
    ) -> str:
        """Generate greedily directly from verified input token IDs (zero re-tokenization)."""
        if not token_ids:
            raise ValueError("Cannot generate from empty token_ids.")
        input_len = len(token_ids)
        if input_len + max_new_tokens > self._context_limit:
            raise ValueError(
                f"Context limit exceeded: input_tokens ({input_len}) + "
                f"max_new_tokens ({max_new_tokens}) = {input_len + max_new_tokens} > "
                f"effective_context_limit ({self._context_limit})."
            )

        torch = self._torch
        ids_tensor = torch.tensor([list(token_ids)], dtype=torch.long, device=self._device)
        mask_vals = list(attention_mask) if attention_mask is not None else [1] * input_len
        if len(mask_vals) != input_len:
            raise ValueError(
                f"attention_mask length ({len(mask_vals)}) != token_ids length ({input_len})."
            )
        mask_tensor = torch.tensor([mask_vals], dtype=torch.long, device=self._device)

        pad_id = self._tokenizer.pad_token_id
        if pad_id is None:
            pad_id = self._tokenizer.eos_token_id

        with torch.inference_mode():
            output_ids = self._model.generate(
                input_ids=ids_tensor,
                attention_mask=mask_tensor,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=pad_id,
                eos_token_id=self._tokenizer.eos_token_id,
                temperature=None,
                top_p=None,
                top_k=None,
            )

        new_tokens = output_ids[0, input_len:].tolist()
        decoded: str = self._tokenizer.decode(new_tokens, skip_special_tokens=True)
        return decoded.strip()

    def generate(self, prompt_text: str, *, max_new_tokens: int = 32) -> str:
        """Fallback text-based generation (prefers ``generate_from_token_ids``)."""
        encoded = self._tokenizer(prompt_text, add_special_tokens=False, return_attention_mask=True)
        return self.generate_from_token_ids(
            encoded["input_ids"],
            attention_mask=encoded["attention_mask"],
            max_new_tokens=max_new_tokens,
        )
