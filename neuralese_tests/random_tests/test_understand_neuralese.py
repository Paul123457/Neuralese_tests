from sentence_transformers import SentenceTransformer

model = SentenceTransformer("intfloat/multilingual-e5-base")

sentences = [
    "query: I have diner soon",
    "query: What i ate yesterday",
    "query: I want you to give me the 10th first prime number",
    "query: I want you to give me the result of two plus two",
]

# Encode all 4 sentences at once into a (4, 768) normalized matrix
embeddings = model.encode(sentences, normalize_embeddings=True)

# Compute the full 4x4 pairwise cosine similarity matrix in one step
similarity_matrix = embeddings @ embeddings.T

for i, s1 in enumerate(sentences):
    print(f"\nBase [{i}]: {s1}")
    for j, s2 in enumerate(sentences):
        if i != j:
            print(f"  {similarity_matrix[i, j]:.4f} -> [{j}] {s2}")
