
import os
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

from langchain_groq import ChatGroq
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

# Step 1: Configure the page
st.set_page_config(
    page_title="Research Paper AI Assistant",
    page_icon="📚"
)

st.title("📚 Research Paper AI Assistant")
st.write("Ask questions about the research paper using RAG.")

# Step 2: Load API key
rag_dir = Path(__file__).resolve().parent
load_dotenv(rag_dir.parents[1] / ".env")

db_path = rag_dir / "chroma_db"

if not db_path.exists():
    st.error("Chroma database not found. Create it first.")
    st.stop()

if not os.getenv("GROQ_API_KEY"):
    st.error("GROQ_API_KEY is missing from .env")
    st.stop()

# Step 3: Load model and vector database
@st.cache_resource
def load_resources():
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    vector_store = Chroma(
        collection_name="research_paper",
        embedding_function=embeddings,
        persist_directory=str(db_path)
    )

    model = ChatGroq(model="openai/gpt-oss-20b")

    return vector_store, model


vector_store, model = load_resources()

# Step 4: Create retriever
retriever = vector_store.as_retriever(
    search_type="similarity",
    search_kwargs={"k": 3}
)

# Step 5: Create prompt
prompt = ChatPromptTemplate.from_template("""
You are a helpful research assistant.

Answer the question using only the provided context.
Do not invent information.
If the answer is not available in the context, say:
"I could not find this information in the document."

Context:
{context}

Question:
{question}

Answer:
""")

# Step 6: Create answer chain
answer_chain = prompt | model | StrOutputParser()

# Step 7: Initialize chat history
if "messages" not in st.session_state:
    st.session_state.messages = []

# Step 8: Display previous messages
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# Step 9: Take user input
user_input = st.chat_input(
    "Ask a question about the research paper..."
)

if user_input:

    # Save and display user message
    st.session_state.messages.append({
        "role": "user",
        "content": user_input
    })

    with st.chat_message("user"):
        st.markdown(user_input)

    # Generate AI response
    with st.chat_message("assistant"):
        with st.spinner("Searching the research paper..."):
            try:
                # Retrieve relevant chunks
                docs = retriever.invoke(user_input)

                # Prepare context
                context = "\n\n".join(
                    doc.page_content for doc in docs
                )

                # Generate answer
                if not docs:
                    answer = "No relevant documents were found."
                else:
                    answer = answer_chain.invoke({
                        "context": context,
                        "question": user_input
                    })

                st.markdown(answer)

                # Show source pages
                if docs:
                    with st.expander("View retrieved sources"):
                        for i, doc in enumerate(docs):
                            page = doc.metadata.get("page", 0) + 1
                            st.write(f"Source {i + 1} — Page {page}")
                            st.write(doc.page_content)

                # Save AI message
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": answer
                })

            except Exception:
                st.error(
                    "Could not generate an answer. "
                    "Check the terminal for details."
                )

# Step 10: Clear chat
with st.sidebar:
    st.header("Settings")
    st.write("Document: Research_Paper.pdf")

    if st.button("Clear Chat"):
        st.session_state.messages = []
        st.rerun()
