
from pathlib import Path
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

# Step 1: Find the PDF file
pdf_path = Path(__file__).resolve().parent / "data" / "Research_Paper.pdf"

# Step 2: Load the PDF
loader = PyPDFLoader(str(pdf_path))
docs = loader.load()

print("Total pages:", len(docs))

# Step 3: Create a text splitter
splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=100,
    length_function=len
)

# Step 4: Split documents into chunks
chunks = splitter.split_documents(docs)

print("Total chunks:", len(chunks))

# Step 5: Print the first chunk
print("\nFirst Chunk:")
print(chunks[0].page_content)

# Step 6: Print chunk metadata
print("\nMetadata:")
print(chunks[0].metadata)

# Step 7: Check chunk sizes
for i, chunk in enumerate(chunks):
    print(f"Chunk {i + 1}: {len(chunk.page_content)} characters")
