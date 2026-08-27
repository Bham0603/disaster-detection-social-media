"""Text Preprocessing and Normalization Module for Crisis Social Media Data.

Provides modular, highly optimized, and configurable text cleaning functions
specifically tuned for crisis informatics and emergency social media text.
Preserves crucial semantic entities (locations, numbers, disaster keywords, emojis)
while eliminating platform and encoding noise (URLs, @mentions, HTML entities,
character elongations).

Usage:
    from src.preprocessing.text_cleaner import PreprocessingConfig, preprocess_text

    # Default config (conservative, information-preserving)
    config = PreprocessingConfig()
    cleaned = preprocess_text("Urgent! #NepalEarthquake help needed at https://t.co/xyz @RedCross", config)
    # -> "Urgent! Nepal Earthquake help needed at <URL> <USER>"
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import html
from pathlib import Path
import re
from typing import Any, Literal
import unicodedata
import yaml

# =============================================================================
# Pre-compiled Regex Patterns for High Performance
# =============================================================================

# Matches HTTP, HTTPS, and www URLs
URL_PATTERN = re.compile(
    r"(?:https?://|www\.)[^\s<>()]+(?:\([^\s<>()]+\)|[^\s`!()\[\]{};:'\".,<>?«»“”‘’])?",
    re.IGNORECASE,
)

# Matches Twitter / social-media @mentions
MENTION_PATTERN = re.compile(r"(?<=^|(?<=\s))@[\w_]+", re.UNICODE)

# Matches Hashtags (#word)
HASHTAG_PATTERN = re.compile(r"#([A-Za-z0-9_]+)", re.UNICODE)

# Regex lookarounds for camelCase / PascalCase hashtag segmentation
CAMEL_CASE_1 = re.compile(r"([a-z0-9])([A-Z])")
CAMEL_CASE_2 = re.compile(r"([A-Z]+)([A-Z][a-z])")
CAMEL_CASE_3 = re.compile(r"([a-zA-Z])([0-9])")
CAMEL_CASE_4 = re.compile(r"([0-9])([a-zA-Z])")

# Whitespace cleaner
WHITESPACE_PATTERN = re.compile(r"\s+")

# Smart quotes, dashes, and typographic punctuation map
TYPO_TRANSLATION = str.maketrans({
    "‘": "'",
    "’": "'",
    "‚": "'",
    "“": '"',
    "”": '"',
    "„": '"',
    "′": "'",
    "″": '"',
    "–": "-",
    "—": "-",
    "―": "-",
    "…": "...",
})

# Emoji Unicode code point ranges
EMOJI_PATTERN = re.compile(
    "["
    "\U0001F600-\U0001F64F"  # Emoticons
    "\U0001F300-\U0001F5FF"  # Misc Symbols and Pictographs
    "\U0001F680-\U0001F6FF"  # Transport and Map
    "\U0001F1E0-\U0001F1FF"  # Flags & Regional Indicator
    "\U0001F900-\U0001F9FF"  # Supplemental Symbols and Pictographs
    "\U0001FA00-\U0001FA6F"  # Chess Symbols
    "\U0001FA70-\U0001FAFF"  # Symbols and Pictographs Extended-A
    "\U00002702-\U000027B0"  # Dingbats
    "\U000024C2-\U0001F251"  # Enclosed Characters
    "\U00002600-\U000026FF"  # Miscellaneous Symbols
    "\U00002300-\U000023FF"  # Miscellaneous Technical
    "]+",
    flags=re.UNICODE,
)


@dataclass
class PreprocessingConfig:
    """Configuration dataclass controlling text preprocessing behavior."""

    # Unicode & Encoding
    normalize_unicode: bool = True
    unicode_form: str = "NFKC"

    # HTML Entities
    normalize_html: bool = True

    # URLs
    replace_urls: bool = True
    url_token: str = "<URL>"

    # Mentions
    replace_mentions: bool = True
    mention_token: str = "<USER>"

    # Hashtags
    hashtag_mode: Literal["segment", "keep_hash", "strip_hash", "replace_token"] = "segment"
    split_camel_case: bool = True
    hashtag_token: str = "<HASHTAG>"

    # Emojis
    emoji_mode: Literal["preserve", "demojize", "replace_token", "remove"] = "preserve"
    emoji_token: str = "<EMOJI>"

    # Repeated Characters
    normalize_repeated_chars: bool = True
    max_repeated_chars: int = 2

    # Punctuation
    normalize_punctuation: bool = True
    max_punct_repeats: int = 1
    normalize_quotes_dashes: bool = True

    # Whitespace
    normalize_whitespace: bool = True

    # Casing
    lowercase: bool = False

    @classmethod
    def from_yaml(cls, yaml_path: str | Path) -> PreprocessingConfig:
        """Load configuration from a YAML file."""
        path = Path(yaml_path)
        if not path.is_file():
            raise FileNotFoundError(f"Configuration file not found: {path}")

        with open(path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}

        # If nested under 'preprocessing' key, extract inner dict
        cfg_dict = data.get("preprocessing", data)
        return cls.from_dict(cfg_dict)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> PreprocessingConfig:
        """Create config from dictionary, ignoring unknown keys."""
        valid_fields = cls.__dataclass_fields__.keys()  # type: ignore[attr-defined]
        filtered = {k: v for k, v in d.items() if k in valid_fields}
        return cls(**filtered)

    def to_dict(self) -> dict[str, Any]:
        """Convert configuration to dictionary."""
        return asdict(self)


# =============================================================================
# Modular Preprocessing Functions
# =============================================================================


def normalize_unicode(text: str, form: str = "NFKC") -> str:
    """Standardize Unicode representation using NFKC normalization.

    Converts full-width characters, compatibility characters, and ligatures
    into standard canonical forms while preserving underlying textual content.

    Args:
        text: Input string.
        form: Unicode normalization form ('NFKC', 'NFC', 'NFD', 'NFKD').

    Returns:
        Normalized Unicode string.
    """
    if not text:
        return ""
    return unicodedata.normalize(form, text)


def normalize_html_entities(text: str) -> str:
    """Decode HTML entities (e.g. &amp;, &lt;, &gt;, &#39;, &quot;) to plain text.

    Args:
        text: Input string.

    Returns:
        Decoded string with standard character representations.
    """
    if not text or "&" not in text:
        return text
    # Unescape HTML entities
    decoded = html.unescape(text)
    # Handle occasional double-encoded entities
    if "&amp;" in decoded or "&lt;" in decoded or "&gt;" in decoded:
        decoded = html.unescape(decoded)
    return decoded


def remove_or_replace_urls(text: str, replace_token: str = "<URL>") -> str:
    """Detect and replace URLs with a standardized token or empty space.

    Args:
        text: Input string.
        replace_token: Token to replace matched URLs with (e.g., '<URL>').
            If empty string, URLs are stripped.

    Returns:
        Text with URLs replaced or removed.
    """
    if not text:
        return ""
    if replace_token:
        return URL_PATTERN.sub(replace_token, text)
    return URL_PATTERN.sub("", text)


def normalize_mentions(text: str, replace_token: str = "<USER>") -> str:
    """Replace user mentions (@username) with a standardized token.

    Args:
        text: Input string.
        replace_token: Replacement token for mentions (default: '<USER>').
            If empty, mentions are stripped.

    Returns:
        Text with user handles normalized to replace_token.
    """
    if not text or "@" not in text:
        return text
    if replace_token:
        return MENTION_PATTERN.sub(replace_token, text)
    return MENTION_PATTERN.sub("", text)


def segment_hashtag_text(tag_body: str) -> str:
    """Segment camelCase, PascalCase, or alphanumeric hashtags into separate words.

    Examples:
        "NepalEarthquake" -> "Nepal Earthquake"
        "HoustonFloods" -> "Houston Floods"
        "Sandy2012" -> "Sandy 2012"
        "USARescue" -> "USA Rescue"
        "crisis_response" -> "crisis response"

    Args:
        tag_body: The hashtag text excluding the '#' symbol.

    Returns:
        Segmented space-separated words.
    """
    if not tag_body:
        return ""

    # Replace underscores with spaces
    s = tag_body.replace("_", " ")

    # Insert spaces between lowercase and uppercase (camelCase / PascalCase)
    s = CAMEL_CASE_1.sub(r"\1 \2", s)

    # Insert spaces between acronyms and capitalized words (e.g., USARescue -> USA Rescue)
    s = CAMEL_CASE_2.sub(r"\1 \2", s)

    # Insert spaces between letters and numbers (e.g., Sandy2012 -> Sandy 2012)
    s = CAMEL_CASE_3.sub(r"\1 \2", s)
    s = CAMEL_CASE_4.sub(r"\1 \2", s)

    return s


def process_hashtags(
    text: str,
    mode: Literal["segment", "keep_hash", "strip_hash", "replace_token"] = "segment",
    split_camel_case: bool = True,
    token: str = "<HASHTAG>",
) -> str:
    """Process hashtags according to the specified policy mode.

    Modes:
        - "segment": Removes '#' and splits compound camelCase words (#NepalEarthquake -> "Nepal Earthquake").
        - "keep_hash": Preserves original hashtag string as-is (#NepalEarthquake).
        - "strip_hash": Removes '#' prefix without word splitting (NepalEarthquake).
        - "replace_token": Replaces hashtag with a generic token (<HASHTAG>).

    Args:
        text: Input string.
        mode: Hashtag processing mode.
        split_camel_case: If True and mode is 'segment', performs camelCase splitting.
        token: Replacement token when mode is 'replace_token'.

    Returns:
        Text with processed hashtags.
    """
    if not text or "#" not in text:
        return text

    if mode == "keep_hash":
        return text

    if mode == "replace_token":
        return HASHTAG_PATTERN.sub(token, text)

    def _replace_hashtag(match: re.Match[str]) -> str:
        body = match.group(1)
        if mode == "segment":
            return segment_hashtag_text(body) if split_camel_case else body
        if mode == "strip_hash":
            return body
        return match.group(0)

    return HASHTAG_PATTERN.sub(_replace_hashtag, text)


def demojize_char(char: str) -> str:
    """Convert a single Unicode emoji character to a textual descriptor.

    Uses standard Unicode character database name formatted as :name:.
    Example: '🚨' -> ':police_car_light:'

    Args:
        char: Single character string.

    Returns:
        Formatted descriptor or the original character if name is unavailable.
    """
    try:
        name = unicodedata.name(char).lower().replace(" ", "_").replace("-", "_")
        return f":{name}:"
    except (ValueError, TypeError):
        return char


def normalize_emojis(
    text: str,
    mode: Literal["preserve", "demojize", "replace_token", "remove"] = "preserve",
    token: str = "<EMOJI>",
) -> str:
    """Handle emojis according to the configured mode.

    Modes:
        - "preserve": Retains original UTF-8 emoji glyphs.
        - "demojize": Converts emojis to standard descriptive tokens (e.g., :police_car_light:).
        - "replace_token": Replaces emojis with a generic token (e.g., '<EMOJI>').
        - "remove": Strips emojis entirely from the text.

    Args:
        text: Input string.
        mode: Emoji processing mode.
        token: Replacement token when mode is 'replace_token'.

    Returns:
        Text with processed emojis.
    """
    if not text or mode == "preserve":
        return text

    if mode == "remove":
        return EMOJI_PATTERN.sub("", text)

    if mode == "replace_token":
        return EMOJI_PATTERN.sub(token, text)

    if mode == "demojize":
        def _replace_emoji_match(m: re.Match[str]) -> str:
            chars = m.group(0)
            return " " + " ".join(demojize_char(c) for c in chars) + " "

        return EMOJI_PATTERN.sub(_replace_emoji_match, text)

    return text


def normalize_repeated_characters(text: str, max_repeats: int = 2) -> str:
    """Compress elongated character repetitions down to a maximum frequency.

    Examples (with max_repeats=2):
        "heeeelp" -> "heelp"
        "sooooo" -> "soo"
        "flood" -> "flood" (unaltered)
        "good" -> "good" (unaltered)

    Args:
        text: Input string.
        max_repeats: Maximum allowed consecutive identical characters (default: 2).

    Returns:
        Text with normalized character repetitions.
    """
    if not text or max_repeats < 1:
        return text

    pattern = re.compile(r"(.)\1{" + str(max_repeats) + r",}")
    replacement = r"\1" * max_repeats
    return pattern.sub(replacement, text)


def normalize_punctuation(
    text: str,
    max_punct_repeats: int = 1,
    normalize_quotes_dashes: bool = True,
) -> str:
    """Normalize punctuation marks and compress repeated exclamation/question marks.

    Args:
        text: Input string.
        max_punct_repeats: Maximum consecutive identical punctuation marks allowed.
        normalize_quotes_dashes: If True, maps typographic quotes and dashes to ASCII.

    Returns:
        Cleaned string with standardized punctuation.
    """
    if not text:
        return ""

    s = text

    # Standardize typographic quotes, dashes, ellipsis
    if normalize_quotes_dashes:
        s = s.translate(TYPO_TRANSLATION)

    # Compress multiple exclamation marks (e.g., "!!!" -> "!")
    s = re.sub(r"!{2,}", "!" * max_punct_repeats, s)

    # Compress multiple question marks (e.g., "???" -> "?")
    s = re.sub(r"\?{2,}", "?" * max_punct_repeats, s)

    # Compress mixed interrobangs (e.g., "?!?!" -> "?!")
    s = re.sub(r"([?!]){2,}", r"\1", s) if max_punct_repeats == 1 else s

    # Compress excessive dots (e.g., "....." -> "...")
    s = re.sub(r"\.{4,}", "...", s)

    return s


def normalize_whitespace(text: str) -> str:
    """Collapse consecutive spaces, tabs, and newlines into single spaces and strip margins.

    Args:
        text: Input string.

    Returns:
        Trimmed string with single space word separation.
    """
    if not text:
        return ""
    return WHITESPACE_PATTERN.sub(" ", text).strip()


def normalize_casing(text: str, lowercase: bool = False) -> str:
    """Convert text to lowercase if requested, else preserve case.

    Args:
        text: Input string.
        lowercase: If True, returns text.lower().

    Returns:
        Cased or lowercased string.
    """
    if not text or not lowercase:
        return text
    return text.lower()


# =============================================================================
# Top-Level Preprocessing Orchestrator
# =============================================================================


def preprocess_text(
    text: str | None,
    config: PreprocessingConfig | dict[str, Any] | None = None,
) -> str:
    """Preprocess a single raw social media text through the configured pipeline.

    The pipeline executes transformations in a strictly safe order:
    1. Handle null / non-string input
    2. Unicode normalization (NFKC)
    3. HTML entity decoding (&amp; -> &)
    4. URL masking / replacement (<URL>)
    5. User mention masking / replacement (<USER>)
    6. Hashtag processing / segmentation (#NepalEarthquake -> Nepal Earthquake)
    7. Emoji processing (preserve / demojize / replace)
    8. Repeated character compression (heeeelp -> heelp)
    9. Punctuation standardization
    10. Whitespace and newline collapsing
    11. Optional lowercasing

    Args:
        text: Raw input string (can be None or non-string).
        config: Preprocessing configuration instance or dictionary. If None,
            uses default PreprocessingConfig().

    Returns:
        Cleaned, normalized string suitable for downstream NLP models.
    """
    if text is None:
        return ""

    if not isinstance(text, str):
        text = str(text)

    # Resolve configuration
    if config is None:
        cfg = PreprocessingConfig()
    elif isinstance(config, dict):
        cfg = PreprocessingConfig.from_dict(config)
    elif isinstance(config, PreprocessingConfig):
        cfg = config
    else:
        raise TypeError(f"Invalid config type '{type(config)}'. Expected PreprocessingConfig or dict.")

    s = text

    # 1. Unicode Normalization
    if cfg.normalize_unicode:
        s = normalize_unicode(s, form=cfg.unicode_form)

    # 2. HTML Entities Decoding
    if cfg.normalize_html:
        s = normalize_html_entities(s)

    # 3. URL Replacement
    if cfg.replace_urls:
        s = remove_or_replace_urls(s, replace_token=cfg.url_token)

    # 4. User Mention Replacement
    if cfg.replace_mentions:
        s = normalize_mentions(s, replace_token=cfg.mention_token)

    # 5. Hashtag Processing
    if cfg.hashtag_mode:
        s = process_hashtags(
            s,
            mode=cfg.hashtag_mode,
            split_camel_case=cfg.split_camel_case,
            token=cfg.hashtag_token,
        )

    # 6. Emoji Handling
    if cfg.emoji_mode:
        s = normalize_emojis(
            s,
            mode=cfg.emoji_mode,
            token=cfg.emoji_token,
        )

    # 7. Repeated Character Normalization
    if cfg.normalize_repeated_chars:
        s = normalize_repeated_characters(s, max_repeats=cfg.max_repeated_chars)

    # 8. Punctuation Normalization
    if cfg.normalize_punctuation:
        s = normalize_punctuation(
            s,
            max_punct_repeats=cfg.max_punct_repeats,
            normalize_quotes_dashes=cfg.normalize_quotes_dashes,
        )

    # 9. Whitespace Normalization
    if cfg.normalize_whitespace:
        s = normalize_whitespace(s)

    # 10. Casing Normalization
    if cfg.lowercase:
        s = normalize_casing(s, lowercase=True)

    return s
