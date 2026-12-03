
from pathlib import Path
from langchain_community.document_loaders import PyPDFLoader

# Step 1: Find the PDF file
pdf_path = Path(__file__).resolve().parent / "data" / "Research_Paper.pdf"

# Step 2: Create PDF loader
loader = PyPDFLoader(str(pdf_path))

# Step 3: Load PDF
docs = loader.load()

# Step 4: Total pages
print("Total pages:", len(docs))

# Step 5: First page text
print("\nFirst page content:")
print(docs[0].page_content[:500])

# Step 6: Metadata
print("\nMetadata:")
print(docs[0].metadata)


# Check the charecter length
for i, doc in enumerate(docs):
    print(f"\nPage {i + 1}")
    print("Characters:", len(doc.page_content))