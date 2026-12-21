
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from functools import lru_cache


@lru_cache(maxsize=1)
def load_embedding_model():

    print("Loading MiniLM model...")

    return SentenceTransformer(
        "all-MiniLM-L6-v2"
    )


def generate_embedding(text):

    model = load_embedding_model()

    return model.encode(text)


def calculate_similarity(text1, text2):

    embedding1 = generate_embedding(text1)

    embedding2 = generate_embedding(text2)

    similarity = cosine_similarity(
        [embedding1],
        [embedding2]
    )[0][0]

    return float(similarity)


if __name__ == "__main__":

    text1 = input("Enter first reflection: ")

    text2 = input("Enter second reflection: ")

    score = calculate_similarity(text1, text2)

    print("Similarity score:", round(score, 4))
