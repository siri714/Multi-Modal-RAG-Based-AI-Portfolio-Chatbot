import os
import json
import base64
import streamlit as st
from dotenv import load_dotenv
from openai import OpenAI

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
        with open("knowledge.txt", "r", encoding="utf-8") as file:
            return file.read()
    except FileNotFoundError:
        return ""

# Tool (Phase 4)
def get_college_contact_info():
    return {
        "phone": "99999",
        "email": "abccollege@gmail.com",
        "location": "Madhapur, Hyderabad"
    }

knowledge_text = load_knowledge()

# -----------------------------
# UI
# -----------------------------
st.title("Multimodal Chatbot with RAG")

# Chat history
if "messages" not in st.session_state:
    st.session_state.messages = []

# Quick buttons (Phase 5)
st.subheader("Quick Actions")
col1, col2, col3, col4 = st.columns(4)

if col1.button("Show Email"):
    user_input = "What is the email of ABC College?"
elif col2.button("Show Phone"):
    user_input = "What is the phone number?"
elif col3.button("Show Location"):
    user_input = "Where is the college located?"
elif col4.button("Show Timings"):
    user_input = "What are the office timings?"
else:
    user_input = st.text_input("Enter your message:")

uploaded_image = st.file_uploader("Upload an image", type=["png", "jpg", "jpeg"])

if uploaded_image:
    st.image(uploaded_image, caption="Uploaded image")

# -----------------------------
# Main logic
# -----------------------------
if user_input or uploaded_image:
    try:
        # Case 1: text + image
        if user_input and uploaded_image:
            image_data_url = image_file_to_data_url(uploaded_image)

            response = client.responses.create(
                model="gpt-5.2",
                input=[
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "input_text",
                                "text": f"Knowledge Base:\n{knowledge_text}\n\nQuestion: {user_input}"
                            },
                            {
                                "type": "input_image",
                                "image_url": image_data_url
                            }
                        ]
                    }
                ]
            )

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

        # Case 3: text only (RAG + Tool)
        else:
            if "email" in user_input.lower() or "phone" in user_input.lower() or "contact" in user_input.lower():
                tool_result = get_college_contact_info()
                answer = f"Phone: {tool_result['phone']}\nEmail: {tool_result['email']}\nLocation: {tool_result['location']}"
            else:
                response = client.responses.create(
                    model="gpt-5.2",
                    input=f"""Answer from this knowledge base:

{knowledge_text}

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
    st.markdown(f"**You:** {msg['user']}")
    st.markdown(f"**Bot:** {msg['bot']}")