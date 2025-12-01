# app/api.py
import os
from fastapi import FastAPI
from pydantic import BaseModel

from app.rag_pipeline import run_rag_pipeline
from app.agents import create_simple_agent

app = FastAPI()

class ChatRequest(BaseModel):
    question: str

class ChatResponse(BaseModel):
    answer: str

@app.on_event("startup")
def startup_event():
    dataset_path = os.getenv("DATASET_PATH", "data/raw/crops_uttarakhand.json")
    ingest_result = run_rag_pipeline(dataset_path, collection_name="crop_dataset")

    qdrant_client = ingest_result["qdrant_client"]
    collection_name = ingest_result["collection_name"]

    app.state.agent = create_simple_agent(qdrant_client, collection_name)

@app.post("/chat", response_model=ChatResponse)
async def chat(req: ChatRequest):
    agent = app.state.agent
    result = agent.invoke({"input": req.question})
    return ChatResponse(answer=result["output"])
