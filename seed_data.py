
import sqlite3
import json

from datetime import datetime, timedelta
from database import initialize_database, DB_NAME
from emotion import analyze_emotions
from embeddings import generate_embedding


DEMO_REFLECTIONS = [

    "I felt nervous about introducing myself "
    "during the team meeting today.",

    "I struggled to explain my ideas clearly "
    "and felt disappointed afterward.",

    "My colleague helped me understand a difficult "
    "task. I felt grateful for their support.",

    "I completed my assigned task ahead of schedule "
    "and felt proud of my progress.",

    "I was anxious about asking my manager a question "
    "because I was unsure how to explain the problem.",

    "I enjoyed collaborating with my teammates "
    "and felt happy about our progress.",

    "I prepared my talking points before the meeting. "
    "I was nervous but managed to share one idea.",

    "I encountered a difficult bug today and felt "
    "frustrated, but eventually resolved it.",

    "I shared my suggestions during the meeting "
    "and felt more comfortable than before.",

    "My teammate appreciated my contribution. "
    "I felt proud of the work I completed.",

    "I volunteered to explain our project "
    "and felt confident while presenting.",

    "I received constructive feedback today. "
    "Initially I felt disappointed, but later "
    "I understood how it could help me improve.",

    "I helped a colleague solve a technical problem "
    "and felt happy that I could contribute.",

    "Today I presented my ideas confidently. "
    "I remembered how nervous I was two weeks ago "
    "and felt proud of my progress."

]


def seed_database():

    initialize_database()

    conn = sqlite3.connect(DB_NAME)

    start_date = datetime.now() - timedelta(days=14)

    for index, reflection in enumerate(DEMO_REFLECTIONS):

        reflection = "[DEMO] " + reflection

        existing = conn.execute(
            "SELECT id FROM reflections WHERE reflection = ?",
            (reflection,)
        ).fetchone()

        if existing:
            print(f"Skipping existing demo #{index + 1}")
            continue

        text = reflection.removeprefix("[DEMO] ")

        emotions = analyze_emotions(text)

        embedding = generate_embedding(text)

        date = start_date + timedelta(days=index)

        conn.execute("""
            INSERT INTO reflections (
                reflection,
                emotions,
                created_at,
                embedding
            )
            VALUES (?, ?, ?, ?)
        """, (
            reflection,
            json.dumps(emotions),
            date.strftime("%Y-%m-%d %H:%M:%S"),
            json.dumps(embedding.tolist())
        ))

        conn.commit()

        print(
            f"Added demo reflection "
            f"{index + 1}/{len(DEMO_REFLECTIONS)}"
        )

    conn.close()

    print("\nDemo dataset ready!")


if __name__ == "__main__":

    seed_database()
