import pytest
import httpx

from ollama_client import (
    SentimentResult,
    extract_json_from_text,
    classify_sentiment_robust,
)

# ── Tests that DON'T need Ollama running ──

class TestSentimentResult:

    def test_valid_input(self):
        result = SentimentResult(
            sentiment="positive",
            confidence=0.95,
            reasoning="The text expresses clear satisfaction."
        )

        assert result.sentiment == "positive"
        assert result.confidence == 0.95

    def test_sentiment_normalization(self):
        result = SentimentResult(
            sentiment="NEGATIVE",
            confidence=0.8,
            reasoning="This is clearly bad."
        )

        assert result.sentiment == "negative"

    def test_confidence_clamped_at_1(self):
        result = SentimentResult(
            sentiment="neutral",
            confidence=1.5,
            reasoning="This is a test."
        )

        assert result.confidence == 1.0

    def test_confidence_clamped_at_0(self):
        result = SentimentResult(
            sentiment="neutral",
            confidence=-0.5,
            reasoning="This is a test."
        )

        assert result.confidence == 0.0

    def test_rejects_invalid_sentiment(self):
        with pytest.raises(ValueError):
            SentimentResult(
                sentiment="happy",
                confidence=0.5,
                reasoning="This is a test."
            )

    def test_rejects_short_reasoning(self):
        with pytest.raises(ValueError):
            SentimentResult(
                sentiment="neutral",
                confidence=0.5,
                reasoning="ok"
            )


class TestJsonExtraction:

    def test_direct_json(self):
        text = '{"sentiment": "positive", "confidence": 0.9, "reasoning": "Good."}'

        result = extract_json_from_text(text)

        assert result["sentiment"] == "positive"

    def test_json_in_markdown(self):
        text = (
            "Here is the result:\n\n"
            "```json\n"
            '{"sentiment": "negative", "confidence": 0.8, "reasoning": "Bad."}\n'
            "```\n\n"
            "That's it."
        )

        result = extract_json_from_text(text)

        assert result["sentiment"] == "negative"

    def test_json_with_surrounding_text(self):
        text = (
            'I think the answer is '
            '{"sentiment": "neutral", "confidence": 0.5, "reasoning": "Meh."} '
            'right?'
        )

        result = extract_json_from_text(text)

        assert result["sentiment"] == "neutral"

    def test_invalid_text_raises(self):
        with pytest.raises(ValueError):
            extract_json_from_text("No JSON here at all.")
