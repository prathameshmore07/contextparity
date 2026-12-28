"""Model-specific tokenization and canonical chat-template engine.

Design principles:
1. Never assume independently tokenized sections sum to the full prompt length.
   BPE/Unigram merges across boundaries and chat-template special tokens make
   tokenization non-additive (and potentially non-monotonic).
2. For Hugging Face models with chat templates, use canonical
   ``apply_chat_template(tokenize=True, add_generation_prompt=...)`` directly
   so BOS/EOS/special tokens are NEVER double-added.
3. Explicitly handle models whose chat template rejects ``system`` role by
   folding instructions into the leading ``user`` message and recording
   ``system_role_folded=True``.
4. Detect repeated section text and flag ``spans_unambiguous=False`` rather than
   silently trusting ambiguous substring locations.
5. Clearly distinguish exact model tokenizers (``is_exact_model_tokenizer=True``)
   and guaranteed-monotone tokenizers (``is_guaranteed_monotone=True``).
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable

from contextparity.schemas import (
    AdditivityAudit,
    ChatMessage,
    FormattedPrompt,
    LocalizedSection,
    LocalizedVariant,
    RenderConfig,
    SectionSpan,
    TruncationStrategy,
)


@dataclass(frozen=True)
class RawTruncationOutput:
    """Low-level token-sequence truncation result."""

    text: str
    token_ids: tuple[int, ...]
    original_token_count: int
    truncated_token_count: int
    kept_token_indices: tuple[int, ...]
    token_offsets: tuple[tuple[int, int], ...]
    offset_mapping_exact: bool


@runtime_checkable
class TokenizerAdapter(Protocol):
    """Protocol implemented by all ContextParity tokenizer backends."""

    @property
    def name(self) -> str: ...

    @property
    def is_exact_model_tokenizer(self) -> bool: ...

    @property
    def is_guaranteed_monotone(self) -> bool: ...

    @property
    def supports_chat_template(self) -> bool: ...

    def render_messages(
        self,
        messages: Sequence[ChatMessage],
        *,
        add_generation_prompt: bool = True,
        use_chat_template: bool = True,
    ) -> str: ...

    def encode(self, text: str, *, add_special_tokens: bool = False) -> list[int]: ...

    def encode_with_offsets(
        self, text: str, *, add_special_tokens: bool = False
    ) -> tuple[list[int], list[tuple[int, int]], bool]: ...

    def decode(self, token_ids: Sequence[int], *, skip_special_tokens: bool = False) -> str: ...

    def count_tokens(self, text: str, *, add_special_tokens: bool = True) -> int: ...


def _plain_render_messages(
    messages: Sequence[ChatMessage], *, add_generation_prompt: bool = True
) -> str:
    """Deterministic fallback renderer when no chat template is used."""
    parts: list[str] = []
    for msg in messages:
        if msg.role == "system":
            parts.append(f"System: {msg.content}")
        elif msg.role == "user":
            parts.append(f"User: {msg.content}")
        else:
            parts.append(f"Assistant: {msg.content}")
    rendered = "\n\n".join(parts)
    if add_generation_prompt:
        rendered += "\n\nAssistant:"
    return rendered


def _extract_token_ids(result: Any) -> list[int]:
    """Normalize Hugging Face apply_chat_template(tokenize=True) outputs across versions."""
    if isinstance(result, list):
        return [int(x) for x in result]
    if hasattr(result, "get"):
        ids = result.get("input_ids")
        if ids is not None:
            raw = ids.tolist() if hasattr(ids, "tolist") else list(ids)
            if raw and isinstance(raw[0], list):
                return [int(x) for x in raw[0]]
            return [int(x) for x in raw]
    if hasattr(result, "tolist"):
        raw = result.tolist()
        if raw and isinstance(raw[0], list):
            return [int(x) for x in raw[0]]
        return [int(x) for x in raw]
    raise TypeError(
        f"Unsupported apply_chat_template(tokenize=True) return type: {type(result).__name__}."
    )


def _format_section_text(section: LocalizedSection, cfg: RenderConfig) -> str:
    """Format a single section with its optional role header."""
    header = {
        "instruction": cfg.instruction_header,
        "context": cfg.context_header,
        "query": cfg.query_header,
        "designated": cfg.designated_header,
        "metadata": "",
    }[section.role]
    if header:
        return f"{header}{section.text}"
    return section.text


def _locate_section_spans(
    *,
    formatted_text: str,
    ordered_sections: Sequence[LocalizedSection],
    cfg: RenderConfig,
) -> tuple[list[SectionSpan], bool]:
    """Locate monotonic character spans and flag repeated/ambiguous section text."""
    spans: list[SectionSpan] = []
    cursor = 0
    all_unambiguous = True

    rendered_list = [_format_section_text(sec, cfg) for sec in ordered_sections]
    counts: dict[str, int] = {}
    for txt in rendered_list:
        if txt:
            counts[txt] = counts.get(txt, 0) + 1

    for sec, rendered_sec in zip(ordered_sections, rendered_list, strict=True):
        if not rendered_sec:
            spans.append(
                SectionSpan(
                    section_id=sec.section_id,
                    role=sec.role,
                    required=sec.required,
                    weight=sec.weight,
                    char_start=cursor,
                    char_end=cursor,
                    ambiguous=False,
                )
            )
            continue

        is_ambiguous = (counts.get(rendered_sec, 0) > 1) or (formatted_text.count(rendered_sec) > 1)
        idx = formatted_text.find(rendered_sec, cursor)
        if idx == -1:
            idx = formatted_text.find(sec.text, cursor)
            if idx == -1:
                idx = formatted_text.find(rendered_sec)
                if idx != -1:
                    is_ambiguous = True
            if idx == -1:
                all_unambiguous = False
                continue
            char_end = idx + len(sec.text)
            if formatted_text.count(sec.text) > 1:
                is_ambiguous = True
        else:
            char_end = idx + len(rendered_sec)

        if is_ambiguous:
            all_unambiguous = False

        spans.append(
            SectionSpan(
                section_id=sec.section_id,
                role=sec.role,
                required=sec.required,
                weight=sec.weight,
                char_start=idx,
                char_end=char_end,
                ambiguous=is_ambiguous,
            )
        )
        cursor = char_end
    return spans, all_unambiguous


def _prepare_messages(
    variant: LocalizedVariant,
    selected_section_ids: set[str] | None,
    cfg: RenderConfig,
) -> tuple[list[ChatMessage], list[LocalizedSection]]:
    ordered = variant.ordered_sections()
    chosen = [
        sec
        for sec in ordered
        if selected_section_ids is None or sec.section_id in selected_section_ids
    ]
    sys_parts: list[str] = []
    user_parts: list[str] = []
    sys_meta: list[LocalizedSection] = []
    user_meta: list[LocalizedSection] = []
    for sec in chosen:
        if cfg.include_system_instructions and sec.role == "instruction":
            sys_parts.append(_format_section_text(sec, cfg))
            sys_meta.append(sec)
        else:
            user_parts.append(_format_section_text(sec, cfg))
            user_meta.append(sec)
    messages: list[ChatMessage] = []
    if sys_parts:
        messages.append(ChatMessage(role="system", content=cfg.section_separator.join(sys_parts)))
    if user_parts or not messages:
        messages.append(ChatMessage(role="user", content=cfg.section_separator.join(user_parts)))
    return messages, sys_meta + user_meta


def count_prompt_tokens(
    variant: LocalizedVariant,
    tokenizer: TokenizerAdapter,
    *,
    selected_section_ids: set[str] | None = None,
    render_config: RenderConfig | None = None,
) -> int:
    """Compute exact full-input token count without retaining prompt text or spans.

    Uses the EXACT same message construction and canonical chat-template
    tokenization path as :func:`build_prompt`.
    """
    cfg = render_config or RenderConfig()
    messages, _ = _prepare_messages(variant, selected_section_ids, cfg)
    use_template = cfg.use_chat_template and tokenizer.supports_chat_template
    if isinstance(tokenizer, HuggingFaceTokenizerAdapter) and use_template:
        _, token_ids, _ = tokenizer.render_and_tokenize_chat(
            messages, add_generation_prompt=cfg.add_generation_prompt
        )
        return len(token_ids)
    formatted_text = tokenizer.render_messages(
        messages,
        add_generation_prompt=cfg.add_generation_prompt,
        use_chat_template=use_template,
    )
    return len(tokenizer.encode(formatted_text, add_special_tokens=cfg.add_special_tokens))


def build_prompt(
    variant: LocalizedVariant,
    tokenizer: TokenizerAdapter,
    *,
    selected_section_ids: set[str] | None = None,
    render_config: RenderConfig | None = None,
) -> FormattedPrompt:
    """Build and EXACTLY tokenize a complete formatted prompt for a language variant.

    Uses canonical ``apply_chat_template(tokenize=True)`` on Hugging Face adapters
    to avoid double-BOS bugs and guarantee audited token IDs match model inference IDs.
    """
    cfg = render_config or RenderConfig()
    messages, ordered_for_spans = _prepare_messages(variant, selected_section_ids, cfg)

    use_template = cfg.use_chat_template and tokenizer.supports_chat_template
    system_folded = False
    canonical_ids = False
    revision: str | None = None

    if isinstance(tokenizer, HuggingFaceTokenizerAdapter) and use_template:
        revision = tokenizer.revision
        formatted_text, token_ids, system_folded = tokenizer.render_and_tokenize_chat(
            messages,
            add_generation_prompt=cfg.add_generation_prompt,
        )
        canonical_ids = True
    else:
        if isinstance(tokenizer, HuggingFaceTokenizerAdapter):
            revision = tokenizer.revision
        formatted_text = tokenizer.render_messages(
            messages,
            add_generation_prompt=cfg.add_generation_prompt,
            use_chat_template=use_template,
        )
        token_ids = tokenizer.encode(formatted_text, add_special_tokens=cfg.add_special_tokens)

    spans, spans_unambiguous = _locate_section_spans(
        formatted_text=formatted_text,
        ordered_sections=ordered_for_spans,
        cfg=cfg,
    )

    return FormattedPrompt(
        language=variant.language,
        messages=tuple(messages),
        formatted_text=formatted_text,
        token_count=len(token_ids),
        used_chat_template=use_template,
        canonical_chat_template_ids=canonical_ids,
        system_role_folded=system_folded,
        add_special_tokens=cfg.add_special_tokens,
        add_generation_prompt=cfg.add_generation_prompt,
        spans_unambiguous=spans_unambiguous,
        section_spans=tuple(spans),
        token_ids=tuple(token_ids),
        attention_mask=(1,) * len(token_ids),
        tokenizer_revision=revision,
    )


def measure_non_additivity(
    example_id: str,
    variant: LocalizedVariant,
    tokenizer: TokenizerAdapter,
    *,
    render_config: RenderConfig | None = None,
) -> AdditivityAudit:
    """Compare exact full-prompt token count against the sum of independent section counts."""
    cfg = render_config or RenderConfig()
    prompt = build_prompt(variant, tokenizer, render_config=cfg)
    per_section: dict[str, int] = {}
    for sec in variant.ordered_sections():
        text = _format_section_text(sec, cfg)
        per_section[sec.section_id] = len(tokenizer.encode(text, add_special_tokens=False))
    indep_sum = sum(per_section.values())
    delta = prompt.token_count - indep_sum
    return AdditivityAudit(
        example_id=example_id,
        language=variant.language,
        exact_full_token_count=prompt.token_count,
        independent_section_sum=indep_sum,
        additivity_delta=delta,
        is_additive=(delta == 0),
        per_section_independent_counts=per_section,
    )


def select_kept_token_indices(
    length: int,
    budget: int,
    strategy: TruncationStrategy,
    *,
    head_ratio: float = 0.5,
) -> list[int]:
    """Compute token indices kept under a conventional truncation strategy."""
    if budget < 0:
        raise ValueError(f"Budget must be non-negative, got {budget}.")
    if length <= budget:
        return list(range(length))
    if budget == 0:
        return []
    if strategy == "right":
        return list(range(budget))
    if strategy == "left":
        return list(range(length - budget, length))
    if strategy == "head_tail":
        if not 0.0 <= head_ratio <= 1.0:
            raise ValueError(f"head_ratio must be in [0, 1], got {head_ratio}.")
        head = round(budget * head_ratio)
        head = max(0, min(budget, head))
        tail = budget - head
        indices = list(range(head))
        if tail > 0:
            indices.extend(range(length - tail, length))
        return indices
    if strategy == "middle_out":
        head = (budget + 1) // 2
        tail = budget - head
        indices = list(range(head))
        if tail > 0:
            indices.extend(range(length - tail, length))
        return indices
    raise ValueError(f"Unsupported truncation strategy: {strategy!r}")


def truncate_formatted_prompt(
    prompt: FormattedPrompt,
    tokenizer: TokenizerAdapter,
    budget: int,
    strategy: TruncationStrategy,
    *,
    head_ratio: float = 0.5,
) -> RawTruncationOutput:
    """Truncate a formatted prompt directly using its canonical ``token_ids``."""
    token_ids = list(prompt.token_ids)
    orig_len = len(token_ids)
    kept_indices = select_kept_token_indices(orig_len, budget, strategy, head_ratio=head_ratio)
    kept_ids = [token_ids[i] for i in kept_indices]

    add_special = (not prompt.canonical_chat_template_ids) and prompt.add_special_tokens
    _, offsets, exact_offsets = tokenizer.encode_with_offsets(
        prompt.formatted_text, add_special_tokens=add_special
    )
    if exact_offsets and len(offsets) != orig_len:
        exact_offsets = False
        offsets = []
    kept_offsets = [offsets[i] for i in kept_indices] if exact_offsets else []

    if orig_len <= budget:
        rendered = prompt.formatted_text
    elif strategy in ("head_tail", "middle_out") and kept_indices:
        head_end = 0
        for idx in range(len(kept_indices) - 1):
            if kept_indices[idx + 1] != kept_indices[idx] + 1:
                head_end = idx + 1
                break
        if head_end > 0:
            head_text = tokenizer.decode(kept_ids[:head_end], skip_special_tokens=False)
            tail_text = tokenizer.decode(kept_ids[head_end:], skip_special_tokens=False)
            rendered = head_text + tail_text
        else:
            rendered = tokenizer.decode(kept_ids, skip_special_tokens=False)
    else:
        rendered = tokenizer.decode(kept_ids, skip_special_tokens=False)

    return RawTruncationOutput(
        text=rendered,
        token_ids=tuple(kept_ids),
        original_token_count=orig_len,
        truncated_token_count=len(kept_ids),
        kept_token_indices=tuple(kept_indices),
        token_offsets=tuple(kept_offsets),
        offset_mapping_exact=exact_offsets,
    )


class ByteTokenizerAdapter:
    """Deterministic UTF-8 byte tokenizer requiring zero external downloads.

    NOTE: NOT a model subword tokenizer (``is_exact_model_tokenizer=False``).
    Its length IS provably monotone with respect to adding sections
    (``is_guaranteed_monotone=True``) because UTF-8 encodes every character
    independently without cross-boundary merges.
    """

    def __init__(
        self,
        *,
        bos_overhead: int = 1,
        eos_overhead: int = 1,
        name: str = "utf8_bytes",
    ) -> None:
        self._name = name
        self._bos_overhead = bos_overhead
        self._eos_overhead = eos_overhead

    @property
    def name(self) -> str:
        return self._name

    @property
    def is_exact_model_tokenizer(self) -> bool:
        return False

    @property
    def is_guaranteed_monotone(self) -> bool:
        return True

    @property
    def supports_chat_template(self) -> bool:
        return True

    def render_messages(
        self,
        messages: Sequence[ChatMessage],
        *,
        add_generation_prompt: bool = True,
        use_chat_template: bool = True,
    ) -> str:
        if not use_chat_template:
            return _plain_render_messages(messages, add_generation_prompt=add_generation_prompt)
        parts = [f"<|{m.role}|>\n{m.content}<|end|>" for m in messages]
        if add_generation_prompt:
            parts.append("<|assistant|>\n")
        return "\n".join(parts)

    def encode(self, text: str, *, add_special_tokens: bool = False) -> list[int]:
        raw = list(text.encode("utf-8"))
        if add_special_tokens:
            return ([256] * self._bos_overhead) + raw + ([257] * self._eos_overhead)
        return raw

    def encode_with_offsets(
        self, text: str, *, add_special_tokens: bool = False
    ) -> tuple[list[int], list[tuple[int, int]], bool]:
        tokens: list[int] = []
        offsets: list[tuple[int, int]] = []
        if add_special_tokens:
            for _ in range(self._bos_overhead):
                tokens.append(256)
                offsets.append((0, 0))
        for char_idx, ch in enumerate(text):
            for byte_val in ch.encode("utf-8"):
                tokens.append(byte_val)
                offsets.append((char_idx, char_idx + 1))
        if add_special_tokens:
            end_pos = len(text)
            for _ in range(self._eos_overhead):
                tokens.append(257)
                offsets.append((end_pos, end_pos))
        return tokens, offsets, True

    def decode(self, token_ids: Sequence[int], *, skip_special_tokens: bool = False) -> str:
        byte_vals = [t for t in token_ids if 0 <= t <= 255]
        return bytes(byte_vals).decode("utf-8", errors="replace")

    def count_tokens(self, text: str, *, add_special_tokens: bool = True) -> int:
        return len(self.encode(text, add_special_tokens=add_special_tokens))


class PairMergeTestTokenizer:
    """Synthetic greedy-merge tokenizer used to test non-additive boundary behavior.

    Explicitly marked ``is_exact_model_tokenizer=False`` and
    ``is_guaranteed_monotone=False``.
    """

    def __init__(
        self,
        merge_pairs: Iterable[str] = (),
        *,
        special_overhead: int = 2,
        name: str = "synthetic_pair_merge",
    ) -> None:
        self._name = name
        self._merges = tuple(sorted(set(merge_pairs), key=len, reverse=True))
        self._special_overhead = special_overhead
        self._vocab: dict[str, int] = {}

    @property
    def name(self) -> str:
        return self._name

    @property
    def is_exact_model_tokenizer(self) -> bool:
        return False

    @property
    def is_guaranteed_monotone(self) -> bool:
        return False

    @property
    def supports_chat_template(self) -> bool:
        return True

    def _token_id(self, piece: str) -> int:
        if piece not in self._vocab:
            self._vocab[piece] = len(self._vocab) + 1
        return self._vocab[piece]

    def render_messages(
        self,
        messages: Sequence[ChatMessage],
        *,
        add_generation_prompt: bool = True,
        use_chat_template: bool = True,
    ) -> str:
        if not use_chat_template:
            return _plain_render_messages(messages, add_generation_prompt=add_generation_prompt)
        parts = [f"[{m.role}]{m.content}[/{m.role}]" for m in messages]
        if add_generation_prompt:
            parts.append("[assistant]")
        return "".join(parts)

    def _segment(self, text: str) -> list[tuple[str, int, int]]:
        out: list[tuple[str, int, int]] = []
        i = 0
        n = len(text)
        while i < n:
            matched: str | None = None
            for m in self._merges:
                if text.startswith(m, i):
                    matched = m
                    break
            if matched is not None:
                out.append((matched, i, i + len(matched)))
                i += len(matched)
            else:
                out.append((text[i], i, i + 1))
                i += 1
        return out

    def encode(self, text: str, *, add_special_tokens: bool = False) -> list[int]:
        ids = [self._token_id(piece) for piece, _, _ in self._segment(text)]
        if add_special_tokens:
            return ([0] * self._special_overhead) + ids
        return ids

    def encode_with_offsets(
        self, text: str, *, add_special_tokens: bool = False
    ) -> tuple[list[int], list[tuple[int, int]], bool]:
        ids: list[int] = []
        offsets: list[tuple[int, int]] = []
        if add_special_tokens:
            for _ in range(self._special_overhead):
                ids.append(0)
                offsets.append((0, 0))
        for piece, start, end in self._segment(text):
            ids.append(self._token_id(piece))
            offsets.append((start, end))
        return ids, offsets, True

    def decode(self, token_ids: Sequence[int], *, skip_special_tokens: bool = False) -> str:
        rev = {v: k for k, v in self._vocab.items()}
        pieces: list[str] = []
        for tid in token_ids:
            if tid == 0:
                if not skip_special_tokens:
                    pieces.append("")
                continue
            pieces.append(rev.get(tid, ""))
        return "".join(pieces)

    def count_tokens(self, text: str, *, add_special_tokens: bool = True) -> int:
        return len(self.encode(text, add_special_tokens=add_special_tokens))


def _fold_system_into_user(messages: Sequence[ChatMessage]) -> list[dict[str, str]]:
    """Fold leading system messages into the first user message."""
    sys_texts = [m.content for m in messages if m.role == "system"]
    rest = [{"role": m.role, "content": m.content} for m in messages if m.role != "system"]
    if not sys_texts:
        return rest
    prefix = "\n\n".join(sys_texts)
    if rest and rest[0]["role"] == "user":
        rest[0] = {"role": "user", "content": f"{prefix}\n\n{rest[0]['content']}"}
        return rest
    return [{"role": "user", "content": prefix}, *rest]


class HuggingFaceTokenizerAdapter:
    """Canonical wrapper around Hugging Face ``AutoTokenizer`` for open-weight models.

    Uses ``apply_chat_template(tokenize=True)`` for exact token IDs (preventing
    double-BOS bugs on Gemma/Llama) and automatically folds ``system`` messages
    if a model's chat template rejects them. ``trust_remote_code`` defaults to
    ``False`` for safety.
    """

    def __init__(
        self,
        model_id_or_path: str,
        *,
        revision: str | None = None,
        chat_template_override: str | None = None,
        trust_remote_code: bool = False,
        use_fast: bool = True,
        hf_kwargs: dict[str, Any] | None = None,
    ) -> None:
        try:
            from transformers import AutoTokenizer
        except ImportError as exc:
            raise ImportError(
                "HuggingFaceTokenizerAdapter requires 'transformers'. "
                "Install it with: pip install 'contextparity[hf]'"
            ) from exc

        kwargs = dict(hf_kwargs or {})
        if revision is not None:
            kwargs["revision"] = revision
        self._tokenizer: Any = AutoTokenizer.from_pretrained(
            model_id_or_path,
            trust_remote_code=trust_remote_code,
            use_fast=use_fast,
            **kwargs,
        )
        if chat_template_override is not None:
            self._tokenizer.chat_template = chat_template_override
        self._name = model_id_or_path
        self._revision = revision or getattr(self._tokenizer, "init_kwargs", {}).get("_commit_hash")

    @property
    def raw_tokenizer(self) -> Any:
        return self._tokenizer

    @property
    def name(self) -> str:
        return self._name

    @property
    def revision(self) -> str | None:
        return self._revision

    @property
    def is_exact_model_tokenizer(self) -> bool:
        return True

    @property
    def is_guaranteed_monotone(self) -> bool:
        # Subword BPE/Unigram tokenizers can merge across boundaries non-monotonically.
        return False

    @property
    def supports_chat_template(self) -> bool:
        return bool(getattr(self._tokenizer, "chat_template", None))

    def render_and_tokenize_chat(
        self,
        messages: Sequence[ChatMessage],
        *,
        add_generation_prompt: bool = True,
    ) -> tuple[str, list[int], bool]:
        """Render and canonically tokenize chat messages without double special tokens."""
        raw_msgs = [{"role": m.role, "content": m.content} for m in messages]
        folded = False
        try:
            formatted: str = self._tokenizer.apply_chat_template(
                raw_msgs,
                tokenize=False,
                add_generation_prompt=add_generation_prompt,
            )
            tok_out = self._tokenizer.apply_chat_template(
                raw_msgs,
                tokenize=True,
                add_generation_prompt=add_generation_prompt,
            )
        except Exception as exc:
            msg_low = str(exc).lower()
            has_system = any(m.role == "system" for m in messages)
            if has_system and ("system" in msg_low or "role" in msg_low):
                folded_msgs = _fold_system_into_user(messages)
                formatted = self._tokenizer.apply_chat_template(
                    folded_msgs,
                    tokenize=False,
                    add_generation_prompt=add_generation_prompt,
                )
                tok_out = self._tokenizer.apply_chat_template(
                    folded_msgs,
                    tokenize=True,
                    add_generation_prompt=add_generation_prompt,
                )
                folded = True
            else:
                raise
        return formatted, _extract_token_ids(tok_out), folded

    def render_messages(
        self,
        messages: Sequence[ChatMessage],
        *,
        add_generation_prompt: bool = True,
        use_chat_template: bool = True,
    ) -> str:
        if not use_chat_template or not self.supports_chat_template:
            return _plain_render_messages(messages, add_generation_prompt=add_generation_prompt)
        formatted, _, _ = self.render_and_tokenize_chat(
            messages, add_generation_prompt=add_generation_prompt
        )
        return formatted

    def encode(self, text: str, *, add_special_tokens: bool = False) -> list[int]:
        encoded = self._tokenizer(
            text,
            add_special_tokens=add_special_tokens,
            return_attention_mask=False,
        )
        return [int(x) for x in encoded["input_ids"]]

    def encode_with_offsets(
        self, text: str, *, add_special_tokens: bool = False
    ) -> tuple[list[int], list[tuple[int, int]], bool]:
        if getattr(self._tokenizer, "is_fast", False):
            encoded = self._tokenizer(
                text,
                add_special_tokens=add_special_tokens,
                return_offsets_mapping=True,
                return_attention_mask=False,
            )
            ids = [int(x) for x in encoded["input_ids"]]
            offsets = [(int(s), int(e)) for s, e in encoded["offset_mapping"]]
            return ids, offsets, True
        ids = self.encode(text, add_special_tokens=add_special_tokens)
        return ids, [], False

    def decode(self, token_ids: Sequence[int], *, skip_special_tokens: bool = False) -> str:
        decoded: str = self._tokenizer.decode(
            list(token_ids), skip_special_tokens=skip_special_tokens
        )
        return decoded

    def count_tokens(self, text: str, *, add_special_tokens: bool = True) -> int:
        return len(self.encode(text, add_special_tokens=add_special_tokens))


def load_tokenizer(spec: str, *, revision: str | None = None) -> TokenizerAdapter:
    """Factory resolving a tokenizer specification string.

    Supported formats:
    - ``"utf8_bytes"`` -> :class:`ByteTokenizerAdapter`
    - ``"hf:<model_id_or_path>"`` -> :class:`HuggingFaceTokenizerAdapter`
    - Any other string containing ``/`` is treated as a Hugging Face repo ID.
    """
    if spec == "utf8_bytes":
        return ByteTokenizerAdapter()
    if spec.startswith("hf:"):
        return HuggingFaceTokenizerAdapter(spec[3:], revision=revision)
    if "/" in spec:
        return HuggingFaceTokenizerAdapter(spec, revision=revision)
    raise ValueError(
        f"Unrecognized tokenizer spec {spec!r}. Use 'utf8_bytes' or 'hf:<repo_id_or_path>'."
    )
