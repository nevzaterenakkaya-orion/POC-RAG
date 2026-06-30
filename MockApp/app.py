from fastapi import FastAPI
from pydantic import BaseModel

from rag import ask

app = FastAPI()


class QueryRequest(BaseModel):
    prompt: str


@app.post("/generate")
def generate(req: QueryRequest):

    result = ask(req.prompt)

    return {
        "query": req.prompt,

        "response": {
            "choices": [
                {
                    "message": {
                        "content": result["answer"]
                    }
                }
            ]
        },

        "context": result["context"]
    }


@app.get("/health")
def health():

    return {
        "status": "ok"
    }