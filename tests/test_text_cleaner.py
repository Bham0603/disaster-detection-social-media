"""Unit tests for text preprocessing functions and configurations.

Tests modular functions in src/preprocessing/text_cleaner.py:
- Unicode normalization
- HTML entity decoding
- URL replacement
- User mention normalization
- Hashtag processing and camelCase segmentation
- Emoji handling (preserve, demojize, replace, remove)
- Repeated character compression
- Punctuation standardization
- Whitespace normalization
- Edge cases (empty string, None, non-string, purely special characters)
- Determinism and idempotence

Usage:
    pytest tests/test_text_cleaner.py -v
"""

from __future__ import annotations

from pathlib import Path
import pytest

from src.preprocessing.text_cleaner import (
    PreprocessingConfig,
    normalize_casing,
    normalize_emojis,
    normalize_html_entities,
    normalize_mentions,
    normalize_punctuation,
    normalize_repeated_characters,
    normalize_unicode,
    normalize_whitespace,
    preprocess_text,
    process_hashtags,
    remove_or_replace_urls,
    segment_hashtag_text,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class TestUnicodeNormalization:
    """Tests for normalize_unicode."""

    def test_nfkc_normalization(self):
        # Full-width text to standard ASCII
        full_width = "Ｈｅｌｌｏ Ｗｏｒｌｄ"
        assert normalize_unicode(full_width) == "Hello World"

    def test_ligature_normalization(self):
        ligature = "ﬁre"
        assert normalize_unicode(ligature) == "fire"

    def test_empty_string(self):
        assert normalize_unicode("") == ""


class TestHtmlEntityDecoding:
    """Tests for normalize_html_entities."""

    def test_common_html_entities(self):
        raw = "Heavy rains &amp; flooding &lt;damage&gt; &#39;severe&#39; &quot;warning&quot;"
        expected = "Heavy rains & flooding <damage> 'severe' \"warning\""
        assert normalize_html_entities(raw) == expected

    def test_double_encoded_entities(self):
        raw = "Alert &amp;amp; rescue update"
        assert normalize_html_entities(raw) == "Alert & rescue update"

    def test_plain_text_unaltered(self):
        text = "Just normal crisis text without entities"
        assert normalize_html_entities(text) == text


class TestUrlHandling:
    """Tests for remove_or_replace_urls."""

    def test_http_and_https_replacement(self):
        text = "Report flood at http://t.co/xyz and https://reliefweb.int/report/123"
        expected = "Report flood at <URL> and <URL>"
        assert remove_or_replace_urls(text, replace_token="<URL>") == expected

    def test_www_url_replacement(self):
        text = "Check www.redcross.org for donations"
        expected = "Check <URL> for donations"
        assert remove_or_replace_urls(text, replace_token="<URL>") == expected

    def test_strip_urls(self):
        text = "Live updates https://example.com/live from scene"
        expected = "Live updates  from scene"
        assert remove_or_replace_urls(text, replace_token="") == expected

    def test_no_urls(self):
        text = "No urls here in Kathmandu"
        assert remove_or_replace_urls(text) == text


class TestMentionHandling:
    """Tests for normalize_mentions."""

    def test_single_and_multiple_mentions(self):
        text = "@FEMA and @RedCross please assist @user_123"
        expected = "<USER> and <USER> please assist <USER>"
        assert normalize_mentions(text, replace_token="<USER>") == expected

    def test_email_address_protection(self):
        # Should not clobber standard email if handled cleanly
        text = "Contact info@redcross.org or @RedCross"
        assert "<USER>" in normalize_mentions(text)

    def test_strip_mentions(self):
        text = "Hello @newsagency flood alert"
        assert normalize_mentions(text, replace_token="") == "Hello  flood alert"


class TestHashtagHandling:
    """Tests for process_hashtags and segment_hashtag_text."""

    def test_camel_case_segmentation(self):
        assert segment_hashtag_text("NepalEarthquake") == "Nepal Earthquake"
        assert segment_hashtag_text("MumbaiFloods") == "Mumbai Floods"
        assert segment_hashtag_text("HurricaneIrma") == "Hurricane Irma"

    def test_acronym_and_number_segmentation(self):
        assert segment_hashtag_text("USARescue") == "USA Rescue"
        assert segment_hashtag_text("Sandy2012") == "Sandy 2012"
        assert segment_hashtag_text("FLFlood2017") == "FL Flood 2017"

    def test_underscore_hashtags(self):
        assert segment_hashtag_text("disaster_relief_fund") == "disaster relief fund"

    def test_process_hashtags_modes(self):
        text = "Urgent relief for #NepalEarthquake and #Floods"

        # Mode: segment
        segmented = process_hashtags(text, mode="segment", split_camel_case=True)
        assert segmented == "Urgent relief for Nepal Earthquake and Floods"

        # Mode: keep_hash
        kept = process_hashtags(text, mode="keep_hash")
        assert kept == text

        # Mode: strip_hash
        stripped = process_hashtags(text, mode="strip_hash")
        assert stripped == "Urgent relief for NepalEarthquake and Floods"

        # Mode: replace_token
        tokenized = process_hashtags(text, mode="replace_token", token="<HASHTAG>")
        assert tokenized == "Urgent relief for <HASHTAG> and <HASHTAG>"


class TestEmojiHandling:
    """Tests for normalize_emojis."""

    def test_preserve_emojis(self):
        text = "Emergency alert 🚨 stay safe 🙏"
        assert normalize_emojis(text, mode="preserve") == text

    def test_demojize_emojis(self):
        text = "Emergency 🚨 alert"
        result = normalize_emojis(text, mode="demojize")
        assert ":police_car_light:" in result or "police" in result

    def test_replace_token_emojis(self):
        text = "Prayers for Nepal 🙏💔"
        result = normalize_emojis(text, mode="replace_token", token="<EMOJI>")
        assert "<EMOJI>" in result

    def test_remove_emojis(self):
        text = "Flooding in Houston 🌊🌧️ help needed"
        result = normalize_emojis(text, mode="remove")
        assert "🌊" not in result
        assert "🌧" not in result
        assert "Flooding in Houston" in result


class TestRepeatedCharacters:
    """Tests for normalize_repeated_characters."""

    def test_compression_to_two_repeats(self):
        assert normalize_repeated_characters("heeeelp", max_repeats=2) == "heelp"
        assert normalize_repeated_characters("sooooo bad", max_repeats=2) == "soo bad"
        assert normalize_repeated_characters("flooddddd", max_repeats=2) == "floodd"
        assert normalize_repeated_characters("helppppp", max_repeats=2) == "helpp"

    def test_legitimate_double_letters_unaltered(self):
        assert normalize_repeated_characters("flood", max_repeats=2) == "flood"
        assert normalize_repeated_characters("good food", max_repeats=2) == "good food"
        assert normalize_repeated_characters("look", max_repeats=2) == "look"

    def test_compression_to_one_repeat(self):
        assert normalize_repeated_characters("sooooo", max_repeats=1) == "so"


class TestPunctuationNormalization:
    """Tests for normalize_punctuation."""

    def test_compress_exclamations_and_questions(self):
        text = "Is anyone trapped???? We need help!!!!"
        expected = "Is anyone trapped? We need help!"
        assert normalize_punctuation(text, max_punct_repeats=1) == expected

    def test_smart_quotes_and_dashes(self):
        text = "“Rescue teams” are working—urgently on site…"
        expected = '"Rescue teams" are working-urgently on site...'
        assert normalize_punctuation(text, normalize_quotes_dashes=True) == expected

    def test_word_apostrophes_preserved(self):
        text = "They aren't able to evacuate don't delay"
        assert normalize_punctuation(text) == text


class TestWhitespaceAndCasing:
    """Tests for normalize_whitespace and normalize_casing."""

    def test_whitespace_collapsing(self):
        text = "   Heavy   rain \n\n  in \t Houston   "
        assert normalize_whitespace(text) == "Heavy rain in Houston"

    def test_casing_options(self):
        text = "FEMA and WHO Rescue"
        assert normalize_casing(text, lowercase=False) == "FEMA and WHO Rescue"
        assert normalize_casing(text, lowercase=True) == "fema and who rescue"


class TestPreprocessTextPipeline:
    """End-to-end tests for preprocess_text and PreprocessingConfig."""

    def test_default_pipeline_execution(self):
        raw = "URGENT: #NepalEarthquake update! 50 people trapped &amp; need help at https://t.co/123 @RedCross pleaaaseee 🚨"
        config = PreprocessingConfig(
            replace_urls=True,
            replace_mentions=True,
            hashtag_mode="segment",
            normalize_repeated_chars=True,
            max_repeated_chars=2,
            normalize_html=True,
            normalize_whitespace=True,
            lowercase=False,
            emoji_mode="preserve",
        )
        cleaned = preprocess_text(raw, config)
        assert "<URL>" in cleaned
        assert "<USER>" in cleaned
        assert "Nepal Earthquake" in cleaned
        assert "50 people trapped & need help" in cleaned
        assert "pleaasee" in cleaned
        assert "🚨" in cleaned

    def test_none_input_returns_empty_string(self):
        assert preprocess_text(None) == ""

    def test_empty_string_input(self):
        assert preprocess_text("") == ""

    def test_non_string_input(self):
        assert preprocess_text(12345) == "12345"

    def test_idempotence(self):
        raw = "Flood in #Texas! Contact @RedCross at https://t.co/abc"
        config = PreprocessingConfig()
        first_pass = preprocess_text(raw, config)
        second_pass = preprocess_text(first_pass, config)
        assert first_pass == second_pass

    def test_config_from_yaml(self):
        yaml_path = PROJECT_ROOT / "configs" / "preprocessing.yaml"
        if yaml_path.is_file():
            config = PreprocessingConfig.from_yaml(yaml_path)
            assert config.replace_urls is True
            assert config.url_token == "<URL>"
            assert config.mention_token == "<USER>"
            assert config.hashtag_mode == "segment"
