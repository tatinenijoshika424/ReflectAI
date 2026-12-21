
import json
import numpy as np

from database import (
    initialize_database,
    get_reflections,
    update_embedding
)

from embeddings import generate_embedding
from sklearn.metrics.pairwise import cosine_similarity


def find_similar_reflections(
    text,
    threshold=0.4,
    current_embedding=None
):

    initialize_database()

    history = get_reflections()

    if current_embedding is None:
        current_embedding = generate_embedding(text)

    matches = []

    for row in history:

        reflection_id = row[0]
        past_text = row[1]
        created_at = row[3]
        stored_embedding = row[4]

        # Reuse existing embedding

        if stored_embedding is not None:

            past_embedding = np.array(
                json.loads(stored_embedding)
            )

        # Generate missing embedding only once

        else:

            past_embedding = generate_embedding(past_text)

            update_embedding(
                reflection_id,
                past_embedding
            )

            print(
                f"Generated embedding for "
                f"reflection #{reflection_id}"
            )

        score = cosine_similarity(
            [current_embedding],
            [past_embedding]
        )[0][0]

        if score >= threshold:

            matches.append({
                "id": reflection_id,
                "reflection": past_text,
                "similarity": float(score),
                "date": created_at
            })

    matches.sort(
        key=lambda x: x["similarity"],
        reverse=True
    )

    return matches


if __name__ == "__main__":

    text = input("Enter today's reflection: ")

    matches = find_similar_reflections(text)

    if matches:

        print("\nRelated past reflections:")

        for match in matches:

            print("\nReflection:", match["reflection"])
            print("Similarity:", round(match["similarity"], 4))
            print("Date:", match["date"])

    else:

        print("No related past reflections found.")
