from sentence_transformers import SentenceTransformer
import pickle

# Load local embedding model
model = SentenceTransformer("all-MiniLM-L6-v2")

# Load chunks created in Step 3
with open("chunks.pkl", "rb") as f:
    all_chunks = pickle.load(f)

# Extract text from chunks
texts = [chunk["text"] for chunk in all_chunks]

print("Generating embeddings...")
print("Total chunks:", len(texts))

# Generate embeddings
embeddings = model.encode(
    texts,
    show_progress_bar=True
)

print("\nEmbedding generation completed!")
print("Number of embeddings:", len(embeddings))
print("Embedding dimension:", len(embeddings[0]))

# Save embeddings
with open("embeddings.pkl", "wb") as f:
    pickle.dump(embeddings, f)

print("Embeddings saved to embeddings.pkl")