"""Tests for topic/keyword extraction — the AI-logo-specific brand_name/logo_prompt
fields were removed once logo generation was replaced by user-uploaded logos."""
from unittest.mock import MagicMock

from template.providers.topic import extract_topic


def test_fallback_topic_has_no_brand_name_or_logo_prompt():
    cfg = MagicMock()
    cfg.openai_api_key = None
    result = extract_topic("We are delivering groceries to your doorstep in minutes.", cfg)
    assert "brand_name" not in result
    assert "logo_prompt" not in result
    assert set(result.keys()) == {"topic", "summary", "keywords"}


def test_fallback_topic_empty_transcript_has_no_brand_name_or_logo_prompt():
    cfg = MagicMock()
    cfg.openai_api_key = None
    result = extract_topic("", cfg)
    assert "brand_name" not in result
    assert "logo_prompt" not in result
    assert set(result.keys()) == {"topic", "summary", "keywords"}
