from sentence_transformers import SentenceTransformer

model = SentenceTransformer("intfloat/multilingual-e5-base")

sentences = [
    "query: What i want to eat today ?",
    "query: I'm thinking about buying a new laptop",
    "query: I'm on my way to buy my food",
]

vectors = model.encode(sentences, normalize_embeddings=True)

print("\n# --- COPY BELOW INTO compare_neuralese_vectors.py ---\n")
print("vectors = [")
for vec in vectors:
    print(f"    {vec.tolist()},")
print("]")
