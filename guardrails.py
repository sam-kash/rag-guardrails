from config import THRESHOLD_DISTANCE, CONFIDENCE_THRESHOLD

def apply_guardrails(score, llm_response):
    # Retrieval guard
    if score > THRESHOLD_DISTANCE:
        return {
            "answer": "I don't know.",
            "confidence": 0.0,
            "source": None,
            "reason": "Low retrieval similarity"
        }

    # Confidence guard
    if llm_response.confidence < CONFIDENCE_THRESHOLD:
        return {
            "answer": "I don't know.",
            "confidence": llm_response.confidence,
            "source": None,
            "reason": "Low model confidence"
        }

    return {
        "answer": llm_response.answer,
        "confidence": llm_response.confidence,
        "source": llm_response.source,
        "reason": "Passed all guardrails"
    }