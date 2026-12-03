
from pathlib import Path
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings

# Step 1: Load PDF
pdf_path = Path(__file__).resolve().parent / "data" / "Research_Paper.pdf"

loader = PyPDFLoader(str(pdf_path))
docs = loader.load()

# Step 2: Split into chunks
splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=100,
    length_function=len
)

chunks = splitter.split_documents(docs)

print("Total chunks:", len(chunks))

# Step 3: Initialize embedding model
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# Step 4: Extract text from chunks
texts = [chunk.page_content for chunk in chunks]

# Step 5: Generate embeddings
vectors = embeddings.embed_documents(texts)

# Step 6: Print results
print("Total vectors:", len(vectors))
print("Vector dimension:", len(vectors[0]))
print("First 10 values:", vectors[0][:10])
