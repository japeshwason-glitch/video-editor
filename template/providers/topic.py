"""Topic extraction from a transcript.

Primary path: OpenAI chat model returns structured JSON. If no API key is set or
the call fails, a local frequency-based keyword extractor produces a usable result
so the pipeline always completes.

Return shape (always these keys):
    {topic, summary, keywords: list[str], brand_name, logo_prompt}
"""
import json
import logging
import re
from collections import Counter

log = logging.getLogger(__name__)

_MAX_TRANSCRIPT_CHARS = 6000

_STOPWORDS = {
    "the", "and", "for", "are", "but", "not", "you", "your", "with", "this", "that",
    "have", "has", "was", "were", "will", "would", "could", "should", "from", "they",
    "their", "what", "when", "where", "which", "who", "how", "why", "can", "all",
    "out", "get", "got", "one", "now", "see", "its", "it's", "i'm", "we're", "going",
    "just", "like", "really", "very", "okay", "yeah", "know", "think", "want", "make",
    "thing", "things", "kind", "lot", "about", "into", "than", "then", "them", "some",
    "here", "there", "been", "more", "most", "much", "also", "because", "over", "only",
}


def _fallback_topic(transcript: str) -> dict:
    words = re.findall(r"[a-zA-Z']{3,}", transcript.lower())
    keywords = [w for w in words if w not in _STOPWORDS]
    common = [w for w, _ in Counter(keywords).most_common(5)]

    if not common:
        return {
            "topic": "General Video",
            "summary": "No speech detected; using a generic brand theme.",
            "keywords": [],
            "brand_name": "Studio",
            "logo_prompt": (
                "A modern minimalist logo for a generic media studio. "
                "Flat vector, clean geometry, professional, high contrast, on white background."
            ),
        }

    topic = " ".join(w.capitalize() for w in common[:3])
    brand = common[0].capitalize() + (common[1].capitalize() if len(common) > 1 else "")
    return {
        "topic": topic,
        "summary": f"Auto-derived theme from transcript keywords: {', '.join(common)}.",
        "keywords": common,
        "brand_name": brand,
        "logo_prompt": (
            f"A modern minimalist logo for a brand about {topic}. "
            f"Keywords: {', '.join(common)}. Flat vector, clean geometry, professional, "
            f"high contrast, suitable as a small video watermark, on a transparent or white background."
        ),
    }


def _openai_topic(transcript: str, cfg) -> dict:
    from openai import OpenAI  # lazy import; optional dependency

    client = OpenAI(api_key=cfg.openai_api_key)
    snippet = transcript[:_MAX_TRANSCRIPT_CHARS]
    resp = client.chat.completions.create(
        model=cfg.openai_text_model,
        temperature=0.4,
        response_format={"type": "json_object"},
        messages=[
            {
                "role": "system",
                "content": (
                    "You analyze a video transcript and return ONLY a JSON object with keys: "
                    "topic (short string), summary (1-2 sentences), keywords (array of up to 5 "
                    "lowercase strings), brand_name (a short brandable name fitting the topic), "
                    "logo_prompt (a detailed image-generation prompt for a clean minimalist logo "
                    "for that brand, suitable as a small video watermark)."
                ),
            },
            {
                "role": "user",
                "content": f"Transcript:\n\n{snippet or '(no speech detected)'}",
            },
        ],
    )
    data = json.loads(resp.choices[0].message.content)
    # Normalize / guarantee keys.
    return {
        "topic":       str(data.get("topic", "")).strip() or "General Video",
        "summary":     str(data.get("summary", "")).strip(),
        "keywords":    [str(k).strip() for k in data.get("keywords", []) if str(k).strip()][:5],
        "brand_name":  str(data.get("brand_name", "")).strip() or "Studio",
        "logo_prompt": str(data.get("logo_prompt", "")).strip()
                       or f"A clean minimalist logo for {data.get('brand_name', 'a brand')}.",
    }


def extract_topic(transcript: str, cfg) -> dict:
    """Best-effort topic extraction. Never raises; always returns the full shape."""
    transcript = transcript or ""
    if cfg.openai_api_key:
        try:
            result = _openai_topic(transcript, cfg)
            log.info("Topic (OpenAI): %s", result.get("topic"))
            return result
        except Exception as e:
            log.warning("OpenAI topic extraction failed, using fallback: %s", e)
    result = _fallback_topic(transcript)
    log.info("Topic (fallback): %s", result.get("topic"))
    return result
