from sentence_transformers import SentenceTransformer
from data import candidates
import chromadb

#Loadin pre-trained model that converts text to numbers
model = SentenceTransformer('all-MiniLM-L6-v2')

#Initialize ChromaDB
client = chromadb.Client()
collection = client.get_or_create_collection(
    name="candidates",
    metadata={"hnsw:space": "cosine"})

#Load candidates into ChromaDB once at startup
def load_candidates():
    #Check if already loaded

    profiles = [c["profile"] for c in candidates]
    embeddings = model.encode(profiles).tolist()

    collection.add(
        ids=[c["id"] for c in candidates],
        embeddings = embeddings,
        metadatas = [{"name": c["name"], "profile": c["profile"]} for c in candidates]
    )
    print(f"Loaded {len(candidates)} candidates successfully")

#Run at startup
load_candidates()

def match_candidates(job_description: str, top_k: int = 3):
    job_embedding = model.encode([job_description]).tolist()[0]

    #Query ChromaDB for most similar candidates
    results = collection.query(
        query_embeddings=[job_embedding],
        n_results=top_k
    )

    matches = []

    for i, metadata in enumerate(results["metadatas"][0]):
        matches.append({
            "name": metadata["name"],
            "score": round(1-results["distances"][0][i], 2)
        })
    
    return matches