import chromadb
import pickle


# -----------------------------
# Load chunks
# -----------------------------

with open("chunks.pkl", "rb") as f:
    all_chunks = pickle.load(f)


# -----------------------------
# Load embeddings
# -----------------------------

with open("embeddings.pkl", "rb") as f:
    all_embeddings = pickle.load(f)


# -----------------------------
# Create local ChromaDB
# -----------------------------

client = chromadb.PersistentClient(
    path="vectorstores/chroma_db"
)


# Create collection
collection = client.get_or_create_collection(
    name="expenditure_budget"
)


# -----------------------------
# Select only Expenditure chunks
# -----------------------------

expenditure_chunks = []

for i, chunk in enumerate(all_chunks):

    if chunk["paper"] == "Expenditure Budget India":

        expenditure_chunks.append({
            "chunk": chunk,
            "embedding": all_embeddings[i]
        })


print("Expenditure chunks:", len(expenditure_chunks))


# -----------------------------
# Add chunks to ChromaDB
# -----------------------------

ids = []
documents = []
embeddings = []
metadatas = []


for item in expenditure_chunks:

    chunk = item["chunk"]

    ids.append(str(chunk["chunk_id"]))

    documents.append(chunk["text"])

    embeddings.append(item["embedding"].tolist())

    metadatas.append({
        "paper": chunk["paper"],
        "page": chunk["page"],
        "chunk_id": chunk["chunk_id"]
    })


collection.add(
    ids=ids,
    documents=documents,
    embeddings=embeddings,
    metadatas=metadatas
)


print("Expenditure Budget stored in ChromaDB!")
print("Total vectors:", collection.count())