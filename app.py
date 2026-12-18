
import streamlit as st
import pandas as pd
from processor import (
    extract_text,
    split_text,
    extract_events,
    store_chunks,
    answer_question
)

# ---------------- PAGE CONFIG ----------------

st.set_page_config(
    page_title="RECALL | AI Memory Engine",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ---------------- CUSTOM CSS ----------------

st.markdown("""
<style>
.stApp {
    background: #0b1020;
    color: #f1f5f9;
}

[data-testid="stSidebar"] {
    background: #111a30;
}

.main-title {
    font-size: 48px;
    font-weight: 800;
    color: #a78bfa;
    letter-spacing: 3px;
}

.subtitle {
    color: #94a3b8;
    font-size: 16px;
}

.section-title {
    color: #c4b5fd;
    font-size: 24px;
    font-weight: 700;
}

div[data-testid="stMetric"] {
    background: #151f38;
    border: 1px solid #293654;
    padding: 18px;
    border-radius: 14px;
}

.stButton button {
    background: #7c3aed;
    color: white;
    border: none;
    border-radius: 9px;
    font-weight: 600;
}

.stButton button:hover {
    background: #6d28d9;
    color: white;
}

div[data-testid="stFileUploader"] {
    background: #151f38;
    padding: 15px;
    border-radius: 12px;
}

hr {
    border-color: #293654;
}
</style>
""", unsafe_allow_html=True)

# ---------------- SESSION STATE ----------------

if "events" not in st.session_state:
    st.session_state.events = []

if "processed_files" not in st.session_state:
    st.session_state.processed_files = []

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

# ---------------- SIDEBAR ----------------

with st.sidebar:
    st.markdown("## 🧠 RECALL")
    st.caption("AI MEMORY RECONSTRUCTION ENGINE")

    st.divider()

    page = st.radio(
        "NAVIGATION",
        [
            "Dashboard",
            "Upload Memories",
            "Memory Timeline",
            "Ask Recall"
        ]
    )

    st.divider()

    st.markdown("### SYSTEM STATUS")
    st.success("Application Ready")

    st.caption("Powered by Gemini AI")
    st.caption("RAG + ChromaDB")

# ---------------- HEADER ----------------

st.markdown(
    '<div class="main-title">RECALL</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">Your scattered information, '
    'reconstructed into a story.</div>',
    unsafe_allow_html=True
)

st.divider()

# ---------------- DASHBOARD ----------------

if page == "Dashboard":

    st.markdown("## Overview")

    total_events = len(st.session_state.events)
    total_files = len(st.session_state.processed_files)

    col1, col2, col3 = st.columns(3)

    col1.metric("Documents Processed", total_files)
    col2.metric("Events Discovered", total_events)
    col3.metric(
        "Unknown Dates",
        sum(
            1 for e in st.session_state.events
            if e.get("date", "").lower() == "unknown"
        )
    )

    st.markdown("### Welcome to your Memory Space")

    st.write(
        "RECALL transforms scattered documents into "
        "organized memories using Artificial Intelligence."
    )

    a, b = st.columns(2)

    with a:
        st.info(
            "**Memory Reconstruction**\n\n"
            "Extract important events, dates, people "
            "and decisions from your documents."
        )

    with b:
        st.info(
            "**Intelligent Memory Search**\n\n"
            "Ask questions and retrieve information "
            "from your uploaded documents."
        )

    st.markdown("### Recent Memories")

    if st.session_state.events:
        for event in st.session_state.events[-5:][::-1]:
            with st.container(border=True):
                st.markdown(
                    f"**{event.get('date', 'Unknown')}**"
                )
                st.write(event.get("event", ""))
                st.caption(event.get("source", ""))
    else:
        st.info("No memories available. Upload your first document.")

# ---------------- UPLOAD MEMORIES ----------------

elif page == "Upload Memories":

    st.markdown("## Upload Your Memories")

    st.write(
        "Upload documents and let AI reconstruct "
        "their important events."
    )

    files = st.file_uploader(
        "Choose PDF or TXT files",
        type=["pdf", "txt"],
        accept_multiple_files=True
    )

    if st.button("✨ Reconstruct My Memories",
                 use_container_width=True):

        if not files:
            st.warning("Please upload at least one document.")

        else:
            progress = st.progress(0)

            for i, file in enumerate(files):

                if file.name in st.session_state.processed_files:
                    st.warning(f"{file.name} already processed.")
                    progress.progress((i + 1) / len(files))
                    continue

                try:
                    with st.spinner(
                        f"Analyzing {file.name}..."
                    ):

                        text = extract_text(file)

                        if not text.strip():
                            st.warning(
                                f"No readable text found in {file.name}"
                            )
                            continue

                        chunks = split_text(text)

                        store_chunks(chunks, file.name)

                        events = extract_events(
                            text,
                            file.name
                        )

                        st.session_state.events.extend(events)

                        st.session_state.processed_files.append(
                            file.name
                        )

                    st.success(
                        f"Successfully processed {file.name}"
                    )

                except Exception as e:
                    st.error(f"Processing failed: {e}")

                progress.progress((i + 1) / len(files))

            st.success("Memory reconstruction completed!")
            st.rerun()

    st.divider()

    st.markdown("### Uploaded Documents")

    if st.session_state.processed_files:
        for filename in st.session_state.processed_files:
            st.write("📄 " + filename)
    else:
        st.caption("No documents uploaded yet.")

# ---------------- MEMORY TIMELINE ----------------

elif page == "Memory Timeline":

    st.markdown("## Your Memory Timeline")

    events = st.session_state.events

    if not events:

        st.info(
            "No events discovered yet. "
            "Upload documents to create your timeline."
        )

    else:

        st.metric("Total Events", len(events))

        search = st.text_input(
            "Search your memories",
            placeholder="Search events, decisions or people..."
        )

        filtered_events = events.copy()

        if search:
            filtered_events = [
                e for e in events
                if search.lower() in str(e).lower()
            ]

        dated = [
            e for e in filtered_events
            if e.get("date", "").lower() != "unknown"
        ]

        unknown = [
            e for e in filtered_events
            if e.get("date", "").lower() == "unknown"
        ]

        dated.sort(key=lambda e: e.get("date", ""))

        for event in dated:

            with st.container(border=True):

                st.markdown(
                    f"### 📍 {event.get('date', 'Unknown')}"
                )

                st.write(event.get("event", ""))

                people = event.get("people", [])

                if people:
                    st.caption(
                        "People: " + ", ".join(people)
                    )

                st.caption(
                    f"Category: {event.get('category', 'Other')} | "
                    f"Source: {event.get('source', 'Unknown')}"
                )

        if unknown:

            st.markdown("### Events with Unknown Dates")

            for event in unknown:
                with st.container(border=True):
                    st.write(event.get("event", ""))
                    st.caption(
                        "Source: " + event.get("source", "Unknown")
                    )

# ---------------- ASK RECALL ----------------

elif page == "Ask Recall":

    st.markdown("## Ask Your Memories")

    st.write(
        "Ask questions about your uploaded documents. "
        "RECALL retrieves relevant information using RAG."
    )

    for message in st.session_state.chat_history:

        with st.chat_message(message["role"]):
            st.write(message["content"])

    question = st.chat_input(
        "What would you like to remember?"
    )

    if question:

        st.session_state.chat_history.append({
            "role": "user",
            "content": question
        })

        with st.chat_message("user"):
            st.write(question)

        with st.chat_message("assistant"):

            with st.spinner("Searching your memories..."):

                try:
                    answer = answer_question(question)
                    st.write(answer)

                except Exception as e:
                    answer = f"Error: {e}"
                    st.error(answer)

        st.session_state.chat_history.append({
            "role": "assistant",
            "content": answer
        })

# ---------------- FOOTER ----------------

st.divider()

st.markdown(
    "<center>RECALL | AI Memory Reconstruction Engine | SIP 2026"
    "</center>",
    unsafe_allow_html=True
)
