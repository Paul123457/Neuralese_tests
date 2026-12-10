from sentence_transformers import SentenceTransformer

model = SentenceTransformer("intfloat/multilingual-e5-base")

sentences = [
    "query: j'ai fait caca et ça a fait plouf dans l'eau",
    "query: mes fesses ont prout",
    "query: j'ai vomis dans la rue",
]

vectors = model.encode(sentences, normalize_embeddings=True)

print("\n# --- COPY BELOW INTO compare_neuralese_vectors.py ---\n")
print("vectors = [")
for vec in vectors:
    print(f"    {vec.tolist()},")
print("]")
