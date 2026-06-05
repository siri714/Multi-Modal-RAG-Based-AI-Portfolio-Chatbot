import os
import base64
import numpy as np
import streamlit as st
from dotenv import load_dotenv
from openai import OpenAI
from sklearn.metrics.pairwise import cosine_similarity

# Load API key
load_dotenv(dotenv_path=".env")
api_key = os.getenv("OPENAI_API_KEY")

if not api_key:
    st.error("API key not found. Please check your .env file.")
    st.stop()

client = OpenAI(api_key=api_key)

# -----------------------------
# Helpers
# -----------------------------
def image_file_to_data_url(uploaded_file):
    image_bytes = uploaded_file.read()
    base64_image = base64.b64encode(image_bytes).decode("utf-8")
    mime_type = uploaded_file.type
    return f"data:{mime_type};base64,{base64_image}"

def load_knowledge():
    try:
        with open("knowledge.txt11.txt", "r", encoding="utf-8") as file:
            return file.read()
    except FileNotFoundError:
        return ""

knowledge_text = load_knowledge()

def chunk_knowledge(text):
    chunks = []
    current_chunk = ""

    for line in text.splitlines():
        if line.startswith("Chunk "):
            if current_chunk.strip():
                chunks.append(current_chunk.strip())
            current_chunk = line + "\n"
        else:
            current_chunk += line + "\n"

    if current_chunk.strip():
        chunks.append(current_chunk.strip())

    return chunks

knowledge_chunks = chunk_knowledge(knowledge_text)

def get_embedding(text):
    response = client.embeddings.create(
        model="text-embedding-3-small",
        input=text
    )
    return response.data[0].embedding

@st.cache_resource
def create_chunk_embeddings(chunks):
    embeddings = []

    for chunk in chunks:
        embeddings.append(get_embedding(chunk))

    return np.array(embeddings)

def retrieve_relevant_chunks(question, chunks, chunk_embeddings, top_k=3):
    question_embedding = np.array(get_embedding(question)).reshape(1, -1)

    similarities = cosine_similarity(question_embedding, chunk_embeddings)[0]

    top_indices = similarities.argsort()[-top_k:][::-1]

    retrieved_chunks = [chunks[i] for i in top_indices]

    return retrieved_chunks

chunk_embeddings = create_chunk_embeddings(knowledge_chunks)

STRICT_SYSTEM_PROMPT = """
You are Siri's AI Portfolio Assistant.

Rules:
1. Answer ONLY using the knowledge base provided.
2. Do NOT make up information.
3. If the answer is not clearly found in the knowledge base, say:
   "I don't have info on that "
4. Keep answers clear, recruiter-friendly, and professional.
"""

TEST_QUESTIONS = [
    "Give me an overview of this project",
    "What SQL skills were demonstrated in this project?",
    "What business insights were discovered?",
    "Explain the Power BI dashboard",
    "What did Siri use LAG() for?",
    "What KPIs were analyzed?",
    "What problem does this project solve?"
]

# -----------------------------
# UI
# -----------------------------
st.title("Siri's AI Portfolio Assistant")

# Chat history
if "messages" not in st.session_state:
    st.session_state.messages = []

# Show/hide test questions
if "show_test_questions" not in st.session_state:
    st.session_state.show_test_questions = False

# Quick buttons
st.subheader("Quick Actions")
col1, col2, col3, col4, col5 = st.columns(5)

if col1.button("Project Overview"):
    user_input = "Give me an overview of this project"
elif col2.button("SQL Skills"):
    user_input = "What SQL skills were demonstrated in this project?"
elif col3.button("Business Insights"):
    user_input = "What business insights were discovered?"
elif col4.button("Dashboard"):
    user_input = "Explain the Power BI dashboard"
elif col5.button("Test Questions"):
    st.session_state.show_test_questions = not st.session_state.show_test_questions
    user_input = None
else:
    user_input = None

if st.session_state.show_test_questions:
    st.markdown("**Click a test question:**")

    for i, question in enumerate(TEST_QUESTIONS):
        if st.button(question, key=f"test_q_{i}"):
            user_input = question

uploaded_image = st.file_uploader("Upload an image", type=["png", "jpg", "jpeg"])

if uploaded_image:
    st.image(uploaded_image, caption="Uploaded image")

typed_input = st.chat_input("Ask about Siri's projects...")

if typed_input:
    user_input = typed_input

# -----------------------------
# Main logic
# -----------------------------
if user_input or uploaded_image:
    try:
        # Case 1: text + image
        if user_input and uploaded_image:
            image_data_url = image_file_to_data_url(uploaded_image)

            retrieved_chunks = retrieve_relevant_chunks(
                user_input,
                knowledge_chunks,
                chunk_embeddings,
                top_k=3
            )

            relevant_context = "\n\n---\n\n".join(retrieved_chunks)

            response = client.responses.create(
                model="gpt-5.2",
                input=[
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "input_text",
                                "text": f"{STRICT_SYSTEM_PROMPT}\n\nRelevant Knowledge Chunks:\n{relevant_context}\n\nQuestion: {user_input}"
                            },
                            {
                                "type": "input_image",
                                "image_url": image_data_url
                            }
                        ]
                    }
                ]
            )
            answer = response.output_text

        # Case 2: image only
        elif uploaded_image:
            image_data_url = image_file_to_data_url(uploaded_image)

            response = client.responses.create(
                model="gpt-5.2",
                input=[
                    {
                        "role": "user",
                        "content": [
                            {"type": "input_text", "text": "Describe this image."},
                            {"type": "input_image", "image_url": image_data_url}
                        ]
                    }
                ]
            )
            answer = response.output_text

        # Case 3: text only
        else:
            retrieved_chunks = retrieve_relevant_chunks(
                user_input,
                knowledge_chunks,
                chunk_embeddings,
                top_k=3
            )

            relevant_context = "\n\n---\n\n".join(retrieved_chunks)

            response = client.responses.create(
                model="gpt-5.2",
                input=f"""{STRICT_SYSTEM_PROMPT}

Relevant Knowledge Chunks:
{relevant_context}

Question:
{user_input}
"""
            )
            answer = response.output_text

        # Save to chat history
        st.session_state.messages.append({"user": user_input, "bot": answer})

    except Exception as e:
        st.error(f"Error: {e}")

# -----------------------------
# Display chat history
# -----------------------------
st.subheader("Chat")

for msg in st.session_state.messages:
    st.markdown(
        f"<span style='color:red; font-weight:bold;'>You:</span> {msg['user']}",
        unsafe_allow_html=True
    )

    st.markdown(
        f"<span style='color:Green; font-weight:bold;'>Bot:</span> {msg['bot']}",
        unsafe_allow_html=True
    )