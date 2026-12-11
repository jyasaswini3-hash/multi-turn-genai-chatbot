from sentence_transformers import SentenceTransformer, util

docs = [
"The cat sleeps on the sofa", "Dogs love to play fetch",
"Elephants have great memory", "Parrots can mimic speech",
"Hyderabad is famous for biryani", "I cooked pasta for dinner",
"Mangoes are sweet in summer"
, "Green tea is refreshing",
"Python is great for AI", "Our server crashed last night",
"Use Git to track code changes", "The API returned a 404 error",
"India won the cricket match", "She runs five km every morning",
"The football final went to penalties", "Chess improves concentration",
"The train to Delhi is late", "Book your flight tickets early",
"Goa has beautiful beaches", "Heavy rain flooded the roads"]
model = SentenceTransformer("all-MiniLM-L6-v2")
doc_emb = model.encode(docs, normalize_embeddings=True) # once

def search(query, k=1):
    q = model.encode (query, normalize_embeddings=True)
    for hit in util.semantic_search(q, doc_emb, top_k=k)[0]:
        print (f" {hit['score']:.3f} {docs [hit['corpus_id']]}")

search("Who won the cricket match")