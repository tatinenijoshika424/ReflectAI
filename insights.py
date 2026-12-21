from emotion import analyze_emotions
from patterns import find_similar_reflections

RECOMMENDATIONS = {
    "nervousness": (
        "Consider preparing one small talking point "
        "before your next challenging interaction."
    ),
    "fear": (
        "Identify what concerns you and break the "
        "challenge into smaller, manageable steps."
    ),
    "joy": (
        "Reflect on what contributed to this positive "
        "experience and how you could repeat it."
    ),
    "pride": (
        "Document your achievement and the actions "
        "that helped you accomplish it."
    ),
    "sadness": (
        "Consider what support or changes might "
        "help you during difficult moments."
    ),
    "anger": (
        "Consider identifying the source of frustration "
        "before deciding how to respond."
    ),
    "gratitude": (
        "Consider expressing appreciation to the "
        "people who supported you."
    ),
    "disappointment": (
        "Reflect on your expectations and identify "
        "one constructive next step."
    )
}


def generate_insights(text):

    emotions = analyze_emotions(text)

    matches = find_similar_reflections(text)

    dominant = max(
        emotions,
        key=lambda x: x["score"]
    )

    label = dominant["label"]
    score = dominant["score"]

    if score >= 0.4:
        emotional_insight = (
            f"The reflection contains signals of {label}."
        )

        recommendation = RECOMMENDATIONS.get(
            label,
            "Reflect on what influenced your experience."
        )

    else:
        emotional_insight = (
            "No emotion was detected with a strong score."
        )

        recommendation = (
            "Consider reflecting on what went well "
            "and what you would like to improve."
        )

    if len(matches) >= 2:
        pattern = (
            f"Found {len(matches)} related past reflections. "
            "This may indicate a recurring theme."
        )

    elif len(matches) == 1:
        pattern = (
            "Found one related past reflection. "
            "More observations are needed to establish a pattern."
        )

    else:
        pattern = "No related historical reflections found."

    return {
        "emotion": label,
        "score": score,
        "emotional_insight": emotional_insight,
        "pattern": pattern,
        "recommendation": recommendation,
        "related_reflections": matches
    }


if __name__ == "__main__":

    text = input("Enter today's reflection: ")

    result = generate_insights(text)

    print("\nEmotional Insight:")
    print(result["emotional_insight"])

    print("\nBehavioral Pattern:")
    print(result["pattern"])

    print("\nPersonalized Recommendation:")
    print(result["recommendation"])