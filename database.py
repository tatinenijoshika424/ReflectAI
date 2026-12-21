
import sqlite3
import json

DB_NAME = "reflections.db"


def initialize_database():

    conn = sqlite3.connect(DB_NAME)

    cursor = conn.cursor()

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS reflections (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            reflection TEXT NOT NULL,
            emotions TEXT NOT NULL,
            created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
            embedding TEXT
        )
    """)

    # Upgrade existing database without deleting data

    cursor.execute("PRAGMA table_info(reflections)")

    columns = [
        column[1] for column in cursor.fetchall()
    ]

    if "embedding" not in columns:

        cursor.execute("""
            ALTER TABLE reflections
            ADD COLUMN embedding TEXT
        """)

    conn.commit()

    conn.close()


def save_reflection(
    reflection,
    emotions,
    embedding=None
):

    conn = sqlite3.connect(DB_NAME)

    cursor = conn.cursor()

    embedding_json = (
        json.dumps(embedding.tolist())
        if embedding is not None
        else None
    )

    cursor.execute("""
        INSERT INTO reflections (
            reflection,
            emotions,
            embedding
        )
        VALUES (?, ?, ?)
    """, (
        reflection,
        json.dumps(emotions),
        embedding_json
    ))

    conn.commit()

    conn.close()


def get_reflections():

    conn = sqlite3.connect(DB_NAME)

    cursor = conn.cursor()

    cursor.execute("""
        SELECT
            id,
            reflection,
            emotions,
            created_at,
            embedding
        FROM reflections
        ORDER BY created_at DESC, id DESC
    """)

    rows = cursor.fetchall()

    conn.close()

    return rows


def update_embedding(reflection_id, embedding):

    conn = sqlite3.connect(DB_NAME)

    cursor = conn.cursor()

    cursor.execute("""
        UPDATE reflections
        SET embedding = ?
        WHERE id = ?
    """, (
        json.dumps(embedding.tolist()),
        reflection_id
    ))

    conn.commit()

    conn.close()


if __name__ == "__main__":

    initialize_database()

    print("Database upgraded successfully!")
