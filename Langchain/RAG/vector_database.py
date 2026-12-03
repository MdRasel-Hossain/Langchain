
from pathlib import Path
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

# Step 1: File paths
rag_dir = Path(__file__).resolve().parent
pdf_path = rag_dir / "data" / "Research_Paper.pdf"
db_path = rag_dir / "chroma_db"

# Step 2: Load PDF
loader = PyPDFLoader(str(pdf_path))
docs = loader.load()

print("Total pages:", len(docs))

# Step 3: Split PDF into chunks
splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=100,
    length_function=len
)

chunks = splitter.split_documents(docs)
print("Total chunks:", len(chunks))

# Step 4: Load embedding model
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# Step 5: Create and save Chroma database
vector_store = Chroma.from_documents(
    documents=chunks,
    embedding=embeddings,
    collection_name="research_paper",
    persist_directory=str(db_path)
)

print("Stored documents:", vector_store._collection.count())
print("Vector database created successfully!")

# Step 6: Ask a question
query = "Which machine learning classifiers were used for spam detection?"

# Step 7: Search for relevant chunks
results = vector_store.similarity_search(
    query,
    k=3
)

# Step 8: Print retrieved chunks
for i, doc in enumerate(results):
    print(f"\nResult {i + 1}")
    print("Page:", doc.metadata.get("page", 0) + 1)
    print("Content:")
    print(doc.page_content)
