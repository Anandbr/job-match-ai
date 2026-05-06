from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from data import candidates

#Loadin pre-trained model that converts text to numbers
model = SentenceTransformer('all-MiniLM-L6-v2')

#Embed all candidate profiles
candidate_embeddings = model.encode([candidate["profile"] for candidate in candidates])

def match_candidates(job_description: str):
    job_embeddings = model.encode([job_description])
    scores = cosine_similarity(job_embeddings, candidate_embeddings)[0]
     #Pair each candidate with their score and sort
    ranked = sorted(zip(candidates, scores), key=lambda x: x[1], reverse=True)

    return [
        {
            "name": candidate["name"],
            "score": round(float(score), 2)
        }
        for candidate, score in ranked
    ]
