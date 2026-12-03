
from langchain_huggingface import HuggingFaceEmbeddings

# Step 1: Load embedding model
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# Step 2: Text to embed
text = "Machine learning helps computers learn from data."

# Step 3: Generate embedding
vector = embeddings.embed_query(text)

# Step 4: Print results
print("Vector dimension:", len(vector))
print("First 10 values:", vector[:10])
