from sentence_transformers import SentenceTransformer

model = SentenceTransformer("intfloat/multilingual-e5-base")

text = "query: Bonjour je m'appelle Paul"
vector = model.encode(text, normalize_embeddings=True)

print(f"Shape: {vector.shape}")
print(vector)  # Prints all 768 32-bit floats
