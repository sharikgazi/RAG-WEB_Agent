from ingest import create_embeddings

chunks = ["This is test chunk"]

vectors = create_embeddings(chunks)

print("Vectors:", len(vectors))
print("Dim:", len(vectors[0]))
print(vectors[0][:5])