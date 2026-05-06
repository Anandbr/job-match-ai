from fastapi import FastAPI
from pydantic import BaseModel
from matcher import match_candidates

app = FastAPI()

class JobRequest(BaseModel):
    job_description: str

@app.post("/match")
def match(request: JobRequest):
    results = match_candidates(request.job_description)
    return {"matches": results}