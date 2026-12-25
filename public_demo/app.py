"""Public, session-only ReflectAI demo using real ONNX versions of original models."""
import json
import threading
import numpy as np
import onnxruntime as ort
import streamlit as st
from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer

st.set_page_config(page_title="ReflectAI | Interactive demo", page_icon="🌱", layout="wide")

EMOTION_REPO = "SamLowe/roberta-base-go_emotions-onnx"
EMOTION_MODEL = "onnx/model_quantized.onnx"
EMBED_REPO = "sentence-transformers/all-MiniLM-L6-v2"
EMBED_MODEL = "onnx/model_quint8_avx2.onnx"
MEMORY = [
    ("Learning", "I finished a difficult coding assignment and felt proud of the progress I made."),
    ("Interviews", "I felt nervous before a practice interview, but I prepared with a friend and felt more confident."),
    ("Teamwork", "My teammates helped me debug a confusing issue. I appreciated their patience."),
    ("Change", "A project deadline changed suddenly. I was frustrated at first but adjusted my plan."),
    ("Rest", "I took a quiet walk after a long study session and felt relieved."),
    ("Setback", "My first solution failed the tests. I felt disappointed but decided to investigate the problem step by step."),
    ("Connection", "I enjoyed catching up with a friend and felt grateful for the conversation."),
    ("Challenge", "I worried about an upcoming presentation, then practiced and felt more prepared.")
]
EXAMPLES = {
    "Interview preparation": "I felt nervous about a practice interview, but I am proud that I kept studying algorithms.",
    "Debugging setback": "My program failed a test again. I was frustrated, then relieved when a friend helped me find the bug.",
    "Project milestone": "I finally finished my project and felt grateful for the support from my teammates.",
    "Adapting to change": "A deadline changed unexpectedly. I was worried at first, but I made a new plan and feel ready."
}

@st.cache_resource(show_spinner=False)
def load_assets(repo, model, max_length, pad_id):
    token_file = hf_hub_download(repo_id=repo, filename="tokenizer.json")
    tokenizer = Tokenizer.from_file(token_file)
    tokenizer.enable_truncation(max_length=max_length)
    tokenizer.enable_padding(pad_id=pad_id, pad_token="[PAD]" if pad_id == 0 else "<pad>")
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    opts.inter_op_num_threads = 1
    opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    model_path = hf_hub_download(repo_id=repo, filename=model)
    session = ort.InferenceSession(model_path, sess_options=opts, providers=["CPUExecutionProvider"])
    return tokenizer, session, threading.Lock()

def infer(texts, assets):
    tokenizer, session, lock = assets
    with lock:
        encoded = tokenizer.encode_batch(texts)
        ids = np.array([x.ids for x in encoded], dtype=np.int64)
        masks = np.array([x.attention_mask for x in encoded], dtype=np.int64)
        types = np.array([x.type_ids for x in encoded], dtype=np.int64)
        available = {"input_ids": ids, "attention_mask": masks, "token_type_ids": types}
        feeds = {inp.name: available[inp.name] for inp in session.get_inputs()}
        result = session.run(None, feeds)[0]
    return result, masks

@st.cache_resource(show_spinner=False)
def emotion_labels():
    with open(hf_hub_download(repo_id=EMOTION_REPO, filename="config.json"), encoding="utf-8") as f:
        return json.load(f)["id2label"]

def classify(text):
    logits, _ = infer([text], load_assets(EMOTION_REPO, EMOTION_MODEL, 256, 1))
    scores = 1 / (1 + np.exp(-np.clip(logits[0], -40, 40)))
    labels = emotion_labels()
    return sorted([(labels[str(i)], float(score)) for i, score in enumerate(scores)], key=lambda e: e[1], reverse=True)

def embed(texts):
    output, mask = infer(texts, load_assets(EMBED_REPO, EMBED_MODEL, 128, 0))
    if output.ndim == 3:
        pooled = (output * mask[..., None]).sum(axis=1) / np.maximum(mask.sum(axis=1, keepdims=True), 1)
    elif output.ndim == 2:
        pooled = output
    else:
        raise ValueError("Unexpected embedding output dimensions")
    return pooled / np.maximum(np.linalg.norm(pooled, axis=1, keepdims=True), 1e-12)

@st.cache_data(show_spinner=False)
def memory_vectors():
    return embed([item[1] for item in MEMORY])

def analyze(text):
    emotions = classify(text)
    similarity = memory_vectors() @ embed([text])[0]
    matches = [(int(i), float(similarity[i])) for i in np.argsort(-similarity)[:3]]
    return emotions, matches

with st.sidebar:
    st.markdown("### ReflectAI")
    st.caption("Public educational demo")
    st.markdown("**Model pipeline**")
    st.markdown("1. RoBERTa multi-label emotion scores\n2. MiniLM semantic embeddings\n3. Cosine similarity over synthetic memory\n4. Evidence-linked retrieval")
    st.divider()
    st.markdown("[Original project ↗](https://github.com/tatinenijoshika424/ReflectAI)")
    st.markdown("[Joshika's portfolio ↗](https://tatinenijoshika424.github.io/)")
    st.caption("The locally hosted original also includes SQLite and Llama 3.2. This demo intentionally omits shared journal storage and generative inference.")

st.title("ReflectAI Studio")
st.write("A public, interactive showcase of emotion classification and semantic memory.")
st.info("Use the fictional examples below. No personal journal entries are collected by this app. Models run on the hosting server; this is not a clinical assessment.")
left, right = st.columns([1, 1], gap="large")
with left:
    st.subheader("Daily reflection")
    example = st.selectbox("Choose a synthetic reflection", list(EXAMPLES))
    text = EXAMPLES[example]
    st.markdown("**Example reflection**")
    st.write(text)
    if st.button("Analyze reflection", type="primary", use_container_width=True):
        try:
            with st.spinner("Running the real RoBERTa and MiniLM models. The first run downloads model weights."):
                st.session_state["result"] = (example, analyze(text))
        except Exception as exc:
            st.error("Model inference could not complete. Please retry in a moment; the host may still be downloading models.")
            st.caption(f"Technical error type: {type(exc).__name__}")
    if "result" not in st.session_state:
        st.caption("Choose an example and click Analyze reflection.")
with right:
    st.subheader("Semantic memory")
    for title, entry in MEMORY[:4]:
        with st.container(border=True):
            st.markdown(f"**{title}**")
            st.write(entry)
    st.caption("Four of the eight fixed synthetic records. There is no shared user journal.")

if "result" in st.session_state:
    label, (emotions, matches) = st.session_state["result"]
    st.divider()
    st.subheader(f"Results · {label}")
    a, b = st.columns([1, 1], gap="large")
    with a:
        st.markdown("#### Emotion classification")
        st.caption("Actual model scores, not measurements of a person's feelings or probabilities that must add up to 100%.")
        for emotion, score in emotions[:5]:
            st.markdown(f"**{emotion.replace('_', ' ').title()}** — {score:.1%}")
            st.progress(float(np.clip(score, 0, 1)))
    with b:
        st.markdown("#### Related reflections")
        st.caption("Ranked by real MiniLM cosine similarity, not keyword overlap.")
        for index, score in matches:
            title, entry = MEMORY[index]
            with st.container(border=True):
                st.write(f"**{title}** · similarity {score:.3f}")
                st.write(entry)
        st.caption("Retrieved examples are the evidence shown. This hosted version does not generate an LLM interpretation.")
    if st.button("Clear demo results"):
        del st.session_state["result"]
        st.rerun()

st.divider()
st.markdown("Built around the original ReflectAI architecture by Joshika Tatineni · University at Buffalo · **Public model-inference demo**")
