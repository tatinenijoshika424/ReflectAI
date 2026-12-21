
# 🌱 ReflectAI

### AI-Powered Behavioral Reflection and Contextual Intelligence

ReflectAI is a local AI-powered reflection platform that combines
natural language processing, deep learning, semantic retrieval,
and generative AI to help users explore recurring experiences
and emotional patterns in their written reflections.

The platform uses historical context to generate personalized,
evidence-grounded insights while keeping inference and data
storage local.

## Key Features

- Multi-label emotion classification using RoBERTa
- Semantic similarity using 384-dimensional MiniLM embeddings
- Persistent vector storage using SQLite
- Retrieval-Augmented Generation (RAG)
- Local LLM inference using Llama 3.2
- Contextual insights based on historical reflections
- Interactive emotion trend visualization
- Deterministic quotation validation
- Automated unit testing
- Synthetic demonstration dataset

## Application Screenshots

### Overview Dashboard

![Overview Dashboard](screenshots/overview.jpeg)

![Dashboard Metrics](screenshots/overview_1.jpeg)

![Dashboard Details](screenshots/overview3.jpeg)

### AI-Powered Daily Reflection

![Daily Reflection](screenshots/daily.jpeg)

### Historical Reflection Memory

![Reflection History](screenshots/refelection.jpeg)

### Emotion Trends

![Emotion Trends](screenshots/trends.jpeg)

---

## System Architecture

```mermaid
flowchart TD
    A[User Reflection] --> B[RoBERTa Emotion Classification]
    A --> C[MiniLM Embedding Generation]
    C --> D[Cosine Similarity Search]
    E[(SQLite Historical Memory)] --> D
    D --> F[Context Retrieval]
    A --> G[Llama 3.2]
    F --> G
    G --> H[Evidence Validation]
    H --> I[Contextual Insights]
    B --> J[Streamlit Dashboard]
    I --> J
    B --> E
    C --> E
    A --> E
    E --> K[Emotion Trends]
    K --> J
```

## Technology Stack

| Component | Technology |
|---|---|
| Programming | Python |
| Deep Learning | PyTorch |
| Emotion Classification | RoBERTa, GoEmotions |
| Semantic Embeddings | Sentence Transformers, MiniLM |
| Generative AI | Llama 3.2 3B |
| Local Inference | Ollama |
| Retrieval | Cosine Similarity, Scikit-learn |
| Database | SQLite |
| Frontend | Streamlit |
| Visualization | Plotly, Pandas |
| Testing | Python unittest |

## How It Works

1. The user submits a daily reflection.
2. RoBERTa generates multi-label emotion predictions.
3. MiniLM converts the reflection into a semantic embedding.
4. Cosine similarity retrieves related historical reflections.
5. Retrieved experiences provide context to the local LLM.
6. Llama 3.2 generates evidence-grounded contextual insights.
7. A deterministic validator checks quoted evidence.
8. The reflection and embedding are persisted in SQLite.
9. The dashboard visualizes predictions and historical trends.

## Performance Optimization

Historical embeddings are computed once and persisted in SQLite,
eliminating redundant transformer inference during retrieval.

Additional optimizations include:

- Lazy model initialization
- In-memory model caching using LRU cache
- Reuse of current reflection embeddings
- Persistent historical embeddings

Initial local benchmark with 17 reflections:

| Component | Average Latency |
|---|---:|
| Emotion classification | 18.3 ms |
| Embedding generation | 5.5 ms |
| Baseline semantic retrieval | 120.5 ms |
| Optimized semantic retrieval | 9.3 ms |
| LLM generation | 5.56 s |
| End-to-end inference | 5.03 s |

The preliminary retrieval benchmark indicated approximately
12.9x speedup and 92.3% latency reduction.

These results are hardware-dependent and based on a small
local dataset. The baseline and optimized paths require
further input-normalization checks for a fair comparison.

## AI Evaluation and Reliability

ReflectAI was evaluated using 13 manually designed scenarios
covering:

- Explicit emotion recognition
- Emotion attribution
- Mixed emotions
- Emotional transitions
- Negation
- Hallucination prevention
- Prompt injection resistance
- Insufficient emotional evidence
- Historical grounding

The architecture separates classifier predictions from LLM
reasoning to reduce unsupported emotional interpretations.

### Automated Testing

All five evidence-validator unit tests passed.

The validator checks whether double-quoted evidence appears
in the supplied reflection or retrieved historical context.

Unsupported quotations trigger a fallback response.

## Project Structure

```text
ReflectAI/
├── app.py
├── emotion.py
├── embeddings.py
├── database.py
├── patterns.py
├── insights.py
├── llm.py
├── validator.py
├── seed_data.py
├── benchmark.py
├── evaluate.py
├── evaluate_unseen.py
├── test_validator.py
├── requirements.txt
├── .gitignore
├── README.md
└── .streamlit/
    └── config.toml
```

## Installation

### Prerequisites

- Python
- Ollama
- Git

### 1. Clone the repository

```bash
git clone https://github.com/tatinenijoshika424/ReflectAI.git
cd ReflectAI
```

### 2. Create a virtual environment

```bash
python3 -m venv venv
source venv/bin/activate
```

### 3. Install dependencies

```bash
python -m pip install -r requirements.txt
```

### 4. Download the local LLM

```bash
ollama pull llama3.2:3b
```

Ensure Ollama is running before launching the application.

### 5. Generate synthetic demonstration data

```bash
python seed_data.py
```

### 6. Launch the application

```bash
python -m streamlit run app.py
```

Open:

http://127.0.0.1:8502

## Running Tests

```bash
python -m unittest test_validator -v
```

## Running Evaluations

```bash
python evaluate.py
python evaluate_unseen.py
python benchmark.py
```

## Privacy

- Local LLM inference through Ollama
- Local SQLite database
- No external LLM API required
- Private reflection data excluded from version control
- Synthetic data provided for demonstration

Initial model downloads require internet access.

## Limitations

- Emotion predictions are not measurements of actual feelings.
- Semantic similarity does not establish identical emotional experiences.
- The LLM may miss emotional transitions or attribution.
- Quotation validation does not guarantee factual correctness.
- Prompt injection resistance is not guaranteed.
- Evaluation uses a small, manually designed test dataset.
- The prototype does not implement multi-user authentication.
- ReflectAI is not a clinical or psychological assessment tool.

## Future Improvements

- Structured LLM output with schema validation
- Stronger evidence attribution
- Larger evaluation datasets
- Vector indexing for scalable retrieval
- User authentication and encrypted storage
- Automated CI/CD testing
- Containerized deployment

## Author

**Joshika Tatineni**

MS in Computer Science  
University at Buffalo, SUNY

GitHub: https://github.com/tatinenijoshika424

LinkedIn: https://www.linkedin.com/in/joshika-t-18aa0b2b6/
