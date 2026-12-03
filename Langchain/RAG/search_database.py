
from pathlib import Path
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings

# Step 1: Database path
db_path = Path(__file__).resolve().parent / "chroma_db"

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

# Step 4: Enter a question
query = "Which machine learning classifiers were used for spam detection?"

# Step 5: Retrieve relevant chunks
results = vector_store.similarity_search(query, k=3)

# Step 6: Print results
for i, doc in enumerate(results):
    print(f"\nResult {i + 1}")
    print("Page:", doc.metadata.get("page", 0) + 1)
    print("Content:")
    print(doc.page_content)
