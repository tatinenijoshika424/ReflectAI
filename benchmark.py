
import time
import statistics

from emotion import analyze_emotions
from embeddings import generate_embedding
from patterns import find_similar_reflections
from database import initialize_database, get_reflections
from llm import generate_contextual_insights
from sklearn.metrics.pairwise import cosine_similarity


TEST_REFLECTION = (
    "I felt nervous about presenting my ideas "
    "during the team meeting, but I felt proud "
    "after successfully completing my presentation."
)


def benchmark(name, function, runs=5):

    timings = []

    for i in range(runs):

        start = time.perf_counter()

        function()

        end = time.perf_counter()

        elapsed = end - start

        timings.append(elapsed)

    average = statistics.mean(timings)

    print(f"\n{name}")
    print(f"Average: {average:.4f} seconds")
    print(f"Minimum: {min(timings):.4f} seconds")
    print(f"Maximum: {max(timings):.4f} seconds")

    return average


def unoptimized_retrieval(text):

    current_embedding = generate_embedding(text)

    history = get_reflections()

    matches = []

    for row in history:

        past_embedding = generate_embedding(row[1])

        score = cosine_similarity(
            [current_embedding],
            [past_embedding]
        )[0][0]

        if score >= 0.4:

            matches.append((row[0], score))

    matches.sort(
        key=lambda x: x[1],
        reverse=True
    )

    return matches


def full_pipeline():

    emotions = analyze_emotions(TEST_REFLECTION)

    embedding = generate_embedding(TEST_REFLECTION)

    matches = find_similar_reflections(
        TEST_REFLECTION,
        current_embedding=embedding
    )

    return generate_contextual_insights(
        TEST_REFLECTION,
        emotions,
        matches
    )


if __name__ == "__main__":

    initialize_database()

    print("=" * 50)
    print("ReflectAI Performance Benchmark")
    print("=" * 50)

    print("Historical reflections:", len(get_reflections()))

    print("\nWarming up AI models...")

    emotions = analyze_emotions(TEST_REFLECTION)

    embedding = generate_embedding(TEST_REFLECTION)

    matches = find_similar_reflections(
        TEST_REFLECTION,
        current_embedding=embedding
    )

    benchmark(
        "Emotion Classification",
        lambda: analyze_emotions(TEST_REFLECTION)
    )

    benchmark(
        "Embedding Generation",
        lambda: generate_embedding(TEST_REFLECTION)
    )

    old_time = benchmark(
        "Unoptimized Retrieval",
        lambda: unoptimized_retrieval(TEST_REFLECTION)
    )

    new_time = benchmark(
        "Optimized Retrieval",
        lambda: find_similar_reflections(TEST_REFLECTION)
    )

    improvement = (
        (old_time - new_time) / old_time
    ) * 100

    speedup = old_time / new_time

    print("\n" + "=" * 50)
    print("OPTIMIZATION RESULTS")
    print("=" * 50)

    print(f"Latency reduction: {improvement:.2f}%")
    print(f"Retrieval speedup: {speedup:.2f}x")

    print("\nWarming up local LLM...")

    generate_contextual_insights(
        TEST_REFLECTION,
        emotions,
        matches
    )

    benchmark(
        "Local LLM Generation",
        lambda: generate_contextual_insights(
            TEST_REFLECTION,
            emotions,
            matches
        ),
        runs=3
    )

    benchmark(
        "End-to-End Pipeline",
        full_pipeline,
        runs=3
    )

    print("\nBenchmark completed successfully!")
