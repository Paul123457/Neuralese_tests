from sentence_transformers import SentenceTransformer

print("Loading multilingual-e5-base model...")
model = SentenceTransformer("intfloat/multilingual-e5-base")

phrases = []
print("\nEnter your phrases one by one. Type 'stop' when you are done.\n")

while True:
    text = input(f"Phrase [{len(phrases)}]: ").strip()
    if text.lower() == "stop":
        if len(phrases) < 2:
            print("Please enter at least 2 phrases before typing 'stop'.\n")
            continue
        break
    if not text:
        continue
    phrases.append(text)

# Encode raw phrases directly without any prefix
vectors = model.encode(phrases, normalize_embeddings=True)

show_vectors = input("\nDo you want to print the neuralese vectors? (y/n): ").strip().lower()
if show_vectors in ("y", "yes", "o", "oui"):
    print("\n--- Neuralese Vectors (768D) ---")
    for i, (phrase, vec) in enumerate(zip(phrases, vectors)):
        print(f"\n[{i}] {phrase}\n{vec.tolist()}")

# Pairwise cosine similarity matrix
similarity_matrix = vectors @ vectors.T

print("\n--- Ranked Semantic Comparison ---")
for i, base_phrase in enumerate(phrases):
    print(f"\nBase [{i}]: {base_phrase}")
    ranked = sorted(
        [(j, similarity_matrix[i, j], phrases[j]) for j in range(len(phrases)) if i != j],
        key=lambda x: -x[1],
    )
    for rank, (j, score, other_phrase) in enumerate(ranked, start=1):
        print(f"  #{rank} | {score:.4f} -> [{j}] {other_phrase}")