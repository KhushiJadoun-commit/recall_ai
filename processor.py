
import os
import json
import hashlib
from io import BytesIO

import chromadb
from dotenv import load_dotenv
from google import genai
from pypdf import PdfReader

load_dotenv()

API_KEY = os.getenv("GEMINI_API_KEY")

if not API_KEY:
    raise ValueError("Gemini API key missing. Check your .env file.")

client = genai.Client(api_key=API_KEY)

# Persistent vector database
db = chromadb.PersistentClient(path="chroma_db")

collection = db.get_or_create_collection(
    name="recall_memories",
    metadata={"hnsw:space": "cosine"}
)


def extract_text(file):
    """Read PDF or TXT files."""

    if file.name.lower().endswith(".pdf"):
        reader = PdfReader(BytesIO(file.getvalue()))
        return "\n".join(
            page.extract_text() or "" for page in reader.pages
        )

    return file.getvalue().decode("utf-8", errors="ignore")


def split_text(text, chunk_size=1000):
    """Split document into smaller chunks."""

    words = text.split()
    chunks = []

    for i in range(0, len(words), chunk_size):
        chunk = " ".join(words[i:i + chunk_size])
        if chunk.strip():
            chunks.append(chunk)

    return chunks


def get_embedding(text, task_type):
    """Generate vector embeddings using Gemini."""

    result = client.models.embed_content(
        model="gemini-embedding-001",
        contents=text,
        config={"task_type": task_type}
    )

    return result.embeddings[0].values


def extract_events(text, filename):
    """Extract important events from document."""

    prompt = f"""
    Analyze the following document and extract important events.

    Return ONLY valid JSON in this format:
    {{
      "events": [
        {{
          "date": "date or Unknown",
          "event": "description of event",
          "people": ["names"],
          "category": "Meeting/Decision/Deadline/Other"
        }}
      ]
    }}

    Rules:
    - Do not invent dates or events.
    - Preserve the original meaning.
    - Use Unknown when the date is unavailable.
    - Extract only meaningful events.

    DOCUMENT:
    {text[:20000]}
    """

    response = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=prompt,
        config={"response_mime_type": "application/json"}
    )

    data = json.loads(response.text)
    events = data.get("events", [])

    for event in events:
        event["source"] = filename

    return events


def store_chunks(chunks, filename):
    """Generate embeddings and save chunks in ChromaDB."""

    for index, chunk in enumerate(chunks):
        embedding = get_embedding(
            chunk, "RETRIEVAL_DOCUMENT"
        )

        unique_id = hashlib.sha256(
            f"{filename}_{index}_{chunk}".encode()
        ).hexdigest()

        collection.upsert(
            ids=[unique_id],
            documents=[chunk],
            embeddings=[embedding],
            metadatas=[{
                "source": filename,
                "chunk": index
            }]
        )


def search_memories(question, top_k=4):
    """Retrieve relevant memories using vector search."""

    if collection.count() == 0:
        return []

    query_embedding = get_embedding(
        question, "RETRIEVAL_QUERY"
    )

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=min(top_k, collection.count())
    )

    memories = []

    for doc, metadata in zip(
        results["documents"][0],
        results["metadatas"][0]
    ):
        memories.append({
            "text": doc,
            "source": metadata["source"]
        })

    return memories


def answer_question(question):
    """Generate answers using retrieved information."""

    memories = search_memories(question)

    if not memories:
        return "No relevant memories found. Upload documents first."

    context = "\n\n".join(
        f"Source: {m['source']}\n{m['text']}"
        for m in memories
    )

    prompt = f"""
    Answer the question using ONLY the provided memories.

    If the information is missing, clearly say so.
    Do not invent facts.

    MEMORIES:
    {context}

    QUESTION:
    {question}
    """

    response = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=prompt
    )

    return response.text
