"""
Interrogative Tokenizer — Rule-based 6W1H axis tagging via spaCy POS/NER.

Approach 1 (immediate): Map spaCy POS tags + NER entity types to 6W1H axes
per the mapping defined in docs/6w1hDocuments/6w1h Citations.txt:

  PROPN/NOUN → WHAT     PERSON/ORG → WHO      LOC/GPE → WHERE
  DATE/TIME  → WHEN     VERB → HOW

This gives us 6W1H-pretagged data without needing a trained classifier.

Usage:
    from magi.tokenization.interrogative_tokenizer import InterrogativeTokenizer

    tokenizer = InterrogativeTokenizer()
    encoded = tokenizer.encode_interrogative("The cat sat on the mat in London.")
    # encoded.axis_ids: [WHAT, WHAT, HOW, WHICH, WHAT, WHICH, WHERE, ...]
    # encoded.confidence: [0.9, 0.7, 0.8, ...]
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

from magi.types import L1_AXES, L2_AXES, L2_DEPENDENCIES

# ── spaCy is required for rule-based tagging ────────────────────────────────
try:
    import spacy

    _SPACY = True
except ImportError:
    _SPACY = False


# ═══════════════════════════════════════════════════════════════════════════════
# Axis tag constants (matching magi.types.AxisID + sixw1h_router indices)
# ═══════════════════════════════════════════════════════════════════════════════

AXIS_NAMES = ["WHAT", "WHERE", "WHEN", "WHY", "WHO", "HOW", "WHICH"]
AXIS_TO_IDX = {ax: i for i, ax in enumerate(AXIS_NAMES)}
IDX_TO_AXIS = {i: ax for i, ax in enumerate(AXIS_NAMES)}

# ═══════════════════════════════════════════════════════════════════════════════
# spaCy POS → 6W1H mapping (rule-based, per Citations.txt)
# ═══════════════════════════════════════════════════════════════════════════════

# POS tag → (primary_axis, default_confidence)
POS_TO_AXIS: Dict[str, Tuple[str, float]] = {
    # WHAT: identity, entity
    "PROPN": ("WHAT", 0.90),
    "NOUN": ("WHAT", 0.80),
    "PRON": ("WHAT", 0.60),  # pronouns weakly identify
    # WHERE: spatial
    "ADP": ("WHERE", 0.50),  # prepositions often indicate location
    # WHEN: temporal
    "NUM": ("WHEN", 0.40),  # numbers can be dates
    # HOW: procedural
    "VERB": ("HOW", 0.75),
    "AUX": ("HOW", 0.55),
    # HOW modifier
    "ADV": ("HOW", 0.55),
    # WHICH: selection, modification
    "ADJ": ("WHICH", 0.70),
    "DET": ("WHICH", 0.50),
}

# NER entity type → (primary_axis, default_confidence)
NER_TO_AXIS: Dict[str, Tuple[str, float]] = {
    "PERSON": ("WHO", 0.95),
    "ORG": ("WHO", 0.85),
    "GPE": ("WHERE", 0.95),
    "LOC": ("WHERE", 0.90),
    "FAC": ("WHERE", 0.85),
    "DATE": ("WHEN", 0.95),
    "TIME": ("WHEN", 0.90),
    "EVENT": ("WHEN", 0.70),
    "PRODUCT": ("WHAT", 0.85),
    "WORK_OF_ART": ("WHAT", 0.75),
    "LAW": ("WHAT", 0.70),
    "MONEY": ("WHAT", 0.70),
    "QUANTITY": ("WHEN", 0.60),  # quantities often temporal
    "PERCENT": ("WHEN", 0.55),
    "CARDINAL": ("WHEN", 0.40),
}

# WH-word → axis mapping (for question classification)
WH_TO_AXIS: Dict[str, str] = {
    "what": "WHAT",
    "which": "WHICH",
    "where": "WHERE",
    "when": "WHEN",
    "why": "WHY",
    "who": "WHO",
    "how": "HOW",
}

# Causal keywords that indicate WHY axis
CAUSAL_WORDS: set = {
    "because", "therefore", "thus", "hence", "consequently",
    "accordingly", "reason", "cause", "causation", "causal",
    "explanation", "explain", "explains", "explained",
    "owing", "due", "thereby", "wherefore",
    "motivation", "motive", "rationale", "justification",
}


# ═══════════════════════════════════════════════════════════════════════════════
# Encoded output dataclass
# ═══════════════════════════════════════════════════════════════════════════════


@dataclass
class InterrogativeEncoding:
    """Output of interrogative tokenization."""

    input_ids: List[int] = field(default_factory=list)
    tokens: List[str] = field(default_factory=list)
    axis_ids: List[int] = field(default_factory=list)
    axis_names: List[str] = field(default_factory=list)
    confidence_mask: List[float] = field(default_factory=list)
    attention_mask: List[int] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "input_ids": self.input_ids,
            "tokens": self.tokens,
            "axis_ids": self.axis_ids,
            "axis_names": self.axis_names,
            "confidence_mask": self.confidence_mask,
            "attention_mask": self.attention_mask,
        }

    def axis_distribution(self) -> Dict[str, int]:
        """Count tokens per axis."""
        dist = {ax: 0 for ax in AXIS_NAMES}
        for name in self.axis_names:
            if name in dist:
                dist[name] += 1
        return dist


# ═══════════════════════════════════════════════════════════════════════════════
# Tokenizer
# ═══════════════════════════════════════════════════════════════════════════════


class InterrogativeTokenizer:
    """Rule-based 6W1H tokenizer using spaCy POS + NER.

    Maps every token to a 6W1H axis tag with a confidence score.
    Does NOT subword-tokenize — outputs word-level tokens with axis tags.
    For subword tokenization, wrap with a HuggingFace tokenizer downstream.
    """

    def __init__(
        self,
        spacy_model: str = "en_core_web_sm",
        vocab_size: int = 4096,
        default_axis: str = "WHAT",
        default_confidence: float = 0.5,
    ):
        if not _SPACY:
            raise ImportError(
                "spaCy is required for InterrogativeTokenizer. "
                "Install with: pip install spacy && python -m spacy download en_core_web_sm"
            )

        self.nlp = spacy.load(spacy_model)
        self.vocab_size = vocab_size
        self.default_axis = default_axis
        self.default_confidence = default_confidence

        # Simple word → id mapping (character-level fallback for unknown words)
        self._word_to_id: Dict[str, int] = {}
        self._next_id = 4  # 0=pad, 1=bos, 2=eos, 3=unk

    def _get_word_id(self, word: str) -> int:
        """Assign a stable integer ID to each unique word.

        Words beyond vocab_size map to UNK (3) instead of wrapping.
        """
        word_lower = word.lower()
        if word_lower not in self._word_to_id:
            if self._next_id >= self.vocab_size:
                return 3  # UNK — no wrap-around
            self._word_to_id[word_lower] = self._next_id
            self._next_id += 1
        return self._word_to_id[word_lower]

    def _token_to_axis(
        self, token: "spacy.tokens.Token"
    ) -> Tuple[str, float]:
        """Determine the 6W1H axis for a single spaCy token.

        Priority: NER entity type > POS tag > WH-word > default.
        NER gives the strongest signal (e.g., PERSON→WHO with 0.95 confidence).
        POS tags are weaker but always available.
        """
        # 1. NER entity type (strongest signal)
        if token.ent_type_ and token.ent_type_ in NER_TO_AXIS:
            axis, conf = NER_TO_AXIS[token.ent_type_]
            return axis, conf

        # 2. WH-word (question words)
        if token.text.lower() in WH_TO_AXIS:
            return WH_TO_AXIS[token.text.lower()], 0.95

        # 3. Causal keyword (WHY detection)
        if token.text.lower() in CAUSAL_WORDS:
            return "WHY", 0.85

        # 4. POS tag
        if token.pos_ in POS_TO_AXIS:
            axis, conf = POS_TO_AXIS[token.pos_]
            return axis, conf

        # 5. Default
        return self.default_axis, self.default_confidence

    def encode_interrogative(
        self,
        text: str,
        add_special_tokens: bool = True,
        max_length: int = 512,
        truncation: bool = True,
    ) -> InterrogativeEncoding:
        """Encode text with 6W1H axis tagging.

        Args:
            text: Raw text to encode.
            add_special_tokens: Add BOS/EOS tokens.
            max_length: Maximum sequence length.
            truncation: Whether to truncate to max_length.

        Returns:
            InterrogativeEncoding with axis_ids, confidence_mask, etc.
        """
        doc = self.nlp(text)

        input_ids = []
        tokens = []
        axis_ids = []
        axis_names = []
        confidence_mask = []

        if add_special_tokens:
            input_ids.append(1)  # BOS
            tokens.append("<bos>")
            axis_ids.append(AXIS_TO_IDX["WHAT"])
            axis_names.append("WHAT")
            confidence_mask.append(1.0)

        for token in doc:
            if token.is_space:
                continue

            axis_name, confidence = self._token_to_axis(token)
            axis_idx = AXIS_TO_IDX.get(axis_name, 0)
            word_id = self._get_word_id(token.text)

            input_ids.append(word_id)
            tokens.append(token.text)
            axis_ids.append(axis_idx)
            axis_names.append(axis_name)
            confidence_mask.append(confidence)

        if add_special_tokens:
            input_ids.append(2)  # EOS
            tokens.append("<eos>")
            axis_ids.append(AXIS_TO_IDX["WHAT"])
            axis_names.append("WHAT")
            confidence_mask.append(1.0)

        # Truncate
        if truncation and len(input_ids) > max_length:
            input_ids = input_ids[:max_length]
            tokens = tokens[:max_length]
            axis_ids = axis_ids[:max_length]
            axis_names = axis_names[:max_length]
            confidence_mask = confidence_mask[:max_length]

        attention_mask = [1] * len(input_ids)

        return InterrogativeEncoding(
            input_ids=input_ids,
            tokens=tokens,
            axis_ids=axis_ids,
            axis_names=axis_names,
            confidence_mask=confidence_mask,
            attention_mask=attention_mask,
        )

    def tag_tokens(self, text: str) -> List[Tuple[str, str, float]]:
        """Tag each token with its 6W1H axis. Lightweight — no ID assignment.

        Returns:
            List of (token_text, axis_name, confidence) tuples.
        """
        doc = self.nlp(text)
        results = []
        for token in doc:
            if token.is_space:
                continue
            axis_name, confidence = self._token_to_axis(token)
            results.append((token.text, axis_name, confidence))
        return results

    def tag_question(self, question: str) -> Optional[str]:
        """Classify a question into a single 6W1H axis.

        Returns:
            Axis name (WHAT/WHERE/etc.) or None if no WH-word detected.
        """
        doc = self.nlp(question.lower())
        for token in doc:
            if token.text in WH_TO_AXIS:
                return WH_TO_AXIS[token.text]
        return None

    def get_axis_ids_array(self, text: str, max_length: int = 512) -> np.ndarray:
        """Return axis_ids as numpy array [1, T] for direct use with SixW1HRouter."""
        enc = self.encode_interrogative(text, max_length=max_length)
        return np.array([enc.axis_ids], dtype=np.int64)

    def get_l1_grounded(
        self, confidence_mask: List[float], threshold: float = 0.6
    ) -> set:
        """Determine which L1 axes are grounded based on confidence scores.

        An L1 axis is "grounded" if at least one token with that axis tag
        has confidence >= threshold.
        """
        grounded = set()
        for ax_name, conf in zip(
            self.axis_names_from_mask(confidence_mask), confidence_mask
        ):
            if ax_name in {"WHAT", "WHERE", "WHEN"} and conf >= threshold:
                grounded.add(AXIS_TO_IDX[ax_name])
        return grounded

    @staticmethod
    def axis_names_from_mask(
        confidence_mask: List[float],
    ) -> List[str]:
        """Stub — returns empty list. Used by get_l1_grounded."""
        return []


# ═══════════════════════════════════════════════════════════════════════════════
# Convenience: tag a batch of texts
# ═══════════════════════════════════════════════════════════════════════════════


def tag_batch(
    texts: List[str],
    tokenizer: Optional[InterrogativeTokenizer] = None,
) -> List[InterrogativeEncoding]:
    """Tag a batch of texts with 6W1H axes.

    Args:
        texts: List of raw text strings.
        tokenizer: Existing tokenizer instance (created if None).

    Returns:
        List of InterrogativeEncoding objects.
    """
    if tokenizer is None:
        tokenizer = InterrogativeTokenizer()
    return [tokenizer.encode_interrogative(t) for t in texts]
