
from pathlib import Path
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough

# Step 1: Load API key
rag_dir = Path(__file__).resolve().parent
env_path = rag_dir.parents[1] / ".env"
load_dotenv(env_path)

# Step 2: Load embedding model
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# Step 3: Open existing Chroma database
db_path = rag_dir / "chroma_db"

if not db_path.exists():
    raise FileNotFoundError("Chroma database not found!")

vector_store = Chroma(
    collection_name="research_paper",
    embedding_function=embeddings,
    persist_directory=str(db_path)
)

# Step 4: Create retriever
retriever = vector_store.as_retriever(
    search_type="similarity",
    search_kwargs={"k": 3}
)

# Step 5: Initialize LLM
model = ChatGroq(
    model="openai/gpt-oss-20b"
)

# Step 6: Create prompt
prompt = ChatPromptTemplate.from_template("""
You are a helpful research assistant.

Answer the question using only the provided context.
If the answer is not in the context, say:
"I could not find this information in the document."

Context:
{context}

Question:
{question}

Answer:
""")

# Step 7: Format retrieved documents
def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)

# Step 8: Create complete RAG chain
rag_chain = (
    {
        "context": retriever | format_docs,
        "question": RunnablePassthrough()
    }
    | prompt
    | model
    | StrOutputParser()
)

# Step 9: Ask a question
question = "Which machine learning classifiers were used for spam detection?"

# Step 10: Execute chain
answer = rag_chain.invoke(question)

# Step 11: Print answer
print("\nQuestion:", question)
print("\nAI Answer:")
print(answer)
