from sentence_transformers import SentenceTransformer


model = SentenceTransformer("all-MiniLM-L6-v2")

text = "What is the total expenditure?"

embedding = model.encode(text)

print("Embedding created!")
print("Vector dimension:", len(embedding))
print("First 10 values:")
print(embedding[:10])