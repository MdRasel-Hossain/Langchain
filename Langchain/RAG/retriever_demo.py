
from pathlib import Path
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings

# Step 1: Find existing Chroma database
db_path = Path(__file__).resolve().parent / "chroma_db"

if not db_path.exists():
    raise FileNotFoundError("Chroma database not found!")

# Step 2: Load the same embedding model
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# Step 3: Open existing database
vector_store = Chroma(
    collection_name="research_paper",
    embedding_function=embeddings,
    persist_directory=str(db_path)
)

# Step 4: Convert vector store into retriever
retriever = vector_store.as_retriever(
    search_type="similarity",
    search_kwargs={"k": 3}
)

# Step 5: Ask a question
query = "Which machine learning classifiers were used for spam detection?"

# Step 6: Retrieve relevant documents
results = retriever.invoke(query)

# Step 7: Print retrieved documents
print("Total retrieved documents:", len(results))

for i, doc in enumerate(results):
    print(f"\nResult {i + 1}")
    print("Page:", doc.metadata.get("page", 0) + 1)
    print("Content:")
    print(doc.page_content)
