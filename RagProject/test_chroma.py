import chromadb

# Load existing ChromaDB
client = chromadb.PersistentClient(
    path="vectorstores/chroma_db"
)

# Get existing collection
collection = client.get_collection(
    name="expenditure_budget"
)

# Test question
query = "What is the total expenditure?"

# Search similar chunks
results = collection.query(
    query_texts=[query],
    n_results=3
)

print("\n===== SEARCH RESULTS =====\n")

for i in range(3):
    print("Result", i + 1)
    print("Paper:", results["metadatas"][0][i]["paper"])
    print("Page:", results["metadatas"][0][i]["page"])
    print("Chunk ID:", results["metadatas"][0][i]["chunk_id"])
    print("Text:")
    print(results["documents"][0][i])
    print("-" * 70)