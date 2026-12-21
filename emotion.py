
from transformers import pipeline
from functools import lru_cache

from database import initialize_database, save_reflection


@lru_cache(maxsize=1)
def load_emotion_model():

    print("Loading RoBERTa model...")

    return pipeline(
        "text-classification",
        model="SamLowe/roberta-base-go_emotions",
        top_k=None
    )


def analyze_emotions(text):

    classifier = load_emotion_model()

    results = classifier(
        text,
        truncation=True
    )

    return results[0]


if __name__ == "__main__":

    initialize_database()

    reflection = input("Enter your daily reflection: ")

    emotions = analyze_emotions(reflection)

    save_reflection(reflection, emotions)

    print("\nTop 5 emotions:")

    for emotion in emotions[:5]:

        print(
            emotion["label"],
            round(emotion["score"] * 100, 2)
        )

    print("\nReflection saved successfully!")
