

import streamlit as st
import pandas as pd
import plotly.express as px
import json
from embeddings import generate_embedding
from llm import generate_contextual_insights
from patterns import find_similar_reflections
from emotion import analyze_emotions
from embeddings import generate_embedding
from database import (
    initialize_database,
    save_reflection,
    get_reflections
)

st.set_page_config(
    page_title="ReflectAI",
    page_icon="🌱",
    layout="wide"
)

initialize_database()

st.title("🌱 ReflectAI")

st.caption(
    "AI-powered behavioral reflection "
    "and contextual insights"
)

st.sidebar.title("ReflectAI")


st.sidebar.caption("Understand. Reflect. Grow.")

page = st.sidebar.radio(
    "Workspace",
    [
        "Overview",
        "Daily Reflection",
        "Reflection History",
        "Emotion Trends"
    ]
)

st.sidebar.divider()

st.sidebar.markdown("### AI Engine")

st.sidebar.caption("RoBERTa • Emotion Classification")
st.sidebar.caption("MiniLM • Semantic Memory")
st.sidebar.caption("Llama 3.2 • Contextual Intelligence")

st.sidebar.divider()

st.sidebar.caption("Local AI | Experimental Prototype")



# ==========================================
# DAILY REFLECTION
# ==========================================


if page == "Overview":

    st.header("Reflection Overview")

    st.caption(
        "Explore your experiences, recurring themes "
        "and emotional patterns."
    )

    history = get_reflections()

    total = len(history)

    active_days = len({
        row[3][:10] for row in history
    })

    stored_embeddings = sum(
        row[4] is not None for row in history
    )

    col1, col2, col3 = st.columns(3)

    col1.metric("Total Reflections", total)

    col2.metric("Days Recorded", active_days)

    col3.metric(
        "Semantic Memory",
        f"{stored_embeddings}/{total}"
    )

    st.divider()

    st.subheader("Emotion Prediction Trends")

    records = []

    for row in history:

        emotions = json.loads(row[2])

        for emotion in emotions:

            if emotion["label"] in [
                "nervousness",
                "joy",
                "pride",
                "sadness"
            ]:

                records.append({
                    "Date": row[3],
                    "Emotion": emotion["label"].capitalize(),
                    "Score": emotion["score"] * 100
                })

    if records:

        df = pd.DataFrame(records)

        df["Date"] = pd.to_datetime(df["Date"])

        df = df.sort_values("Date")

        fig = px.line(
            df,
            x="Date",
            y="Score",
            color="Emotion",
            markers=True,
            color_discrete_map={
                "Nervousness": "#D69E45",
                "Joy": "#2D8A65",
                "Pride": "#527BC4",
                "Sadness": "#9675B5"
            },
            labels={
                "Score": "Model score (%)"
            }
        )

        fig.update_layout(
            height=380,
            legend_title_text="",
            hovermode="x unified"
        )

        fig.update_yaxes(range=[0, 100])

        st.plotly_chart(
            fig,
            width="stretch"
        )

        st.caption(
            "These scores represent AI predictions, "
            "not measurements of emotional intensity."
        )

    else:

        st.info("Add reflections to view trends.")

    st.divider()

    st.subheader("Recent Reflections")

    for row in history[:3]:

        emotions = json.loads(row[2])

        dominant = max(
            emotions,
            key=lambda x: x["score"]
        )

        with st.container(border=True):

            st.caption(
                f"Reflection #{row[0]} | {row[3]}"
            )

            st.write(row[1])

            st.caption(
                "Top predicted emotion: "
                + dominant["label"].capitalize()
            )

    st.divider()

    st.subheader("Powered by Artificial Intelligence")

    col1, col2, col3 = st.columns(3)

    with col1:

        st.markdown("**Emotion Intelligence**")

        st.write(
            "RoBERTa identifies emotional signals "
            "within written reflections."
        )

    with col2:

        st.markdown("**Semantic Memory**")

        st.write(
            "MiniLM retrieves related experiences "
            "using vector similarity."
        )

    with col3:

        st.markdown("**Contextual Insights**")

        st.write(
            "Llama generates personalized insights "
            "using historical context."
        )

    st.info(
        "This prototype contains synthetic demonstration "
        "data marked [DEMO]."
    )


elif page == "Daily Reflection":


    st.header("How was your day?")

    reflection = st.text_area(
        "Write your daily reflection",
        height=180,
        placeholder=(
            "Describe your experiences, "
            "thoughts and feelings..."
        )
    )

    if st.button(
        "Analyze & Save Reflection",
        type="primary"
    ):

        if not reflection.strip():

            st.warning("Please enter a reflection.")

        else:

            with st.spinner("Analyzing your reflection..."):

                # Step 1: Emotion classification

                emotions = analyze_emotions(reflection)

                # Step 2: Retrieve historical reflections

                               # Step 2: Retrieve historical reflections

                current_embedding = generate_embedding(reflection)

                matches = find_similar_reflections(
                    reflection,
                    current_embedding=current_embedding
                )

                # Step 3: Identify highest-scoring emotion

                dominant = max(
                    emotions,
                    key=lambda x: x["score"]
                )

                result = {
                    "emotion": dominant["label"],
                    "score": dominant["score"],
                    "related_reflections": matches
                }

                
                # Step 4: Generate LLM contextual insights

                try:
                    contextual_analysis = generate_contextual_insights(
                        reflection,
                        emotions,
                        matches
                    )

                except Exception as e:
                    contextual_analysis = (
                        "Contextual analysis is currently "
                        "unavailable. Please check whether "
                        "Ollama is running."
                    )

                    print("LLM error:", e)

                # Step 5: Save reflection to SQLite

                save_reflection(
                    reflection,
                    emotions,
                    current_embedding
                )

                # Step 6: Store results in session state

                st.session_state["contextual_analysis"] = (
                    contextual_analysis
                )

                st.session_state["emotions"] = emotions

                st.session_state["result"] = result

                st.session_state["analyzed_reflection"] = (
                    reflection
                )

            st.success("Reflection saved successfully!")


    # Display analysis results

    if "result" in st.session_state:

        result = st.session_state["result"]

        emotions = st.session_state["emotions"]

        st.subheader("Analyzed Reflection")

        st.write(
            st.session_state["analyzed_reflection"]
        )

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Top predicted emotion",
            result["emotion"].capitalize()
        )

        col2.metric(
            "Model score",
            f'{result["score"] * 100:.2f}%'
        )

        col3.metric(
            "Related reflections",
            len(result["related_reflections"])
        )

        # Emotion visualization

        st.subheader("Emotion Analysis")

        df = pd.DataFrame(emotions[:5])

        df["score"] = df["score"] * 100

        fig = px.bar(
            df,
            x="score",
            y="label",
            orientation="h",
            color="score",
            color_continuous_scale="Greens",
            labels={
                "score": "Model score (%)",
                "label": "Emotion"
            }
        )

        fig.update_layout(
            yaxis=dict(autorange="reversed"),
            xaxis=dict(range=[0, 100]),
            showlegend=False,
            coloraxis_showscale=False
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        st.caption(
            "Emotion scores are model predictions, "
            "not measurements of actual feelings."
        )

        # LLM contextual intelligence

        st.divider()

        st.subheader("🧠 AI Contextual Insights")

        st.markdown(
            st.session_state.get(
                "contextual_analysis",
                "No contextual analysis available."
            )
        )

        # Historical memory

        st.divider()

        st.subheader("Related Past Experiences")

        if result["related_reflections"]:

            for match in result["related_reflections"]:

                with st.expander(
                    f'Reflection #{match["id"]} | '
                    f'Similarity: {match["similarity"]:.2f}'
                ):

                    st.write(match["reflection"])

                    st.caption(match["date"])

        else:

            st.info(
                "No related past reflections found."
            )


# ==========================================
# REFLECTION HISTORY
# ==========================================

elif page == "Reflection History":

    st.header("Your Reflection History")

    history = get_reflections()

    st.metric(
        "Total reflections",
        len(history)
    )

    if not history:

        st.info("No reflections saved yet.")

    else:

        for row in history:

            with st.expander(
                f"Reflection #{row[0]} | {row[3]}"
            ):

                st.write(row[1])

                emotions = json.loads(row[2])

                for emotion in emotions[:5]:

                    st.write(
                        f'{emotion["label"].capitalize()}: '
                        f'{emotion["score"] * 100:.2f}%'
                    )


# ==========================================
# EMOTION TRENDS
# ==========================================

elif page == "Emotion Trends":

    st.header("Emotion Trends Over Time")

    history = get_reflections()

    records = []

    for row in history:

        emotions = json.loads(row[2])

        for emotion in emotions:

            records.append({
                "Date": row[3],
                "Emotion": emotion["label"],
                "Score": emotion["score"] * 100
            })

    if records:

        df = pd.DataFrame(records)

        df["Date"] = pd.to_datetime(df["Date"])

        df = df.sort_values("Date")

        selected = st.multiselect(
            "Select emotions to track",
            sorted(df["Emotion"].unique()),
            default=[
                e for e in ["joy", "nervousness", "fear"]
                if e in df["Emotion"].unique()
            ]
        )

        filtered = df[
            df["Emotion"].isin(selected)
        ]

        if not filtered.empty:

            fig = px.line(
                filtered,
                x="Date",
                y="Score",
                color="Emotion",
                markers=True,
                labels={
                    "Score": "Model score (%)"
                }
            )

            fig.update_yaxes(range=[0, 100])

            st.plotly_chart(
                fig,
                use_container_width=True
            )

        else:

            st.info(
                "Select at least one emotion."
            )

        st.caption(
            "Trends represent changes in model predictions "
            "across saved reflections, not clinical progress."
        )

    else:

        st.info(
            "Add reflections to view emotion trends."
        )


# ==========================================
# FOOTER
# ==========================================

st.divider()

st.caption(
    "ReflectAI is an experimental AI reflection tool. "
    "Model scores are not clinical assessments "
    "or measurements of emotional intensity. "
    "AI-generated insights may contain inaccuracies."
)
