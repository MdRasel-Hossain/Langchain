

from pathlib import Path
from dotenv import load_dotenv
from langchain_groq import ChatGroq
import streamlit as st

# Load API key
env_path = Path(__file__).resolve().parents[2] / ".env"
load_dotenv(env_path, override=True)

# Initialize Groq model
model = ChatGroq(model="openai/gpt-oss-20b")

# Streamlit interface
st.header("Research Tool")

user_input = st.text_input("Enter your prompt")

if st.button("Summarize"):
    if user_input.strip():
        try:
            with st.spinner("Generating response..."):
                result = model.invoke(user_input)
                st.write(result.content)
        except Exception as e:
            st.error(f"Error: {e}")
    else:
        st.warning("Please enter a prompt.")
