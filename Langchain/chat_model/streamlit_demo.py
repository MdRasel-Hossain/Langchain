
import streamlit as st
from pathlib import Path
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI

# Load API key from .env
env_path = Path(__file__).resolve().parents[2] / ".env"
load_dotenv(env_path)

# Connect Gemini model
model = ChatGoogleGenerativeAI(
    model="gemini-flash-latest"
)

st.title("My Gemini AI Chatbot")

question = st.text_input("Ask Gemini anything:")

if st.button("Ask"):
    if question.strip():
        with st.spinner("Gemini is thinking..."):
            try:
                result = model.invoke(question)
                st.write(result.content)
            except Exception as e:
                st.error(f"Error: {e}")
    else:
        st.warning("Please enter a question.")
