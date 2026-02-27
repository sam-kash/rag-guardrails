from fastapi import FastAPI
from vector_store import VectorStore
from llm import call_llm
from guardrails import apply_guardrails

app = FastAPI()

# Load docs
with open("data/docs.txt", "r") as f:
    docs = [line.strip() for line in f.readlines()]

vector_store = VectorStore(docs)

@app.get("/ask")
def ask(query: str):
    score, context = vector_store.search(query)

    llm_response = call_llm(context, query)

    final_output = apply_guardrails(score, llm_response)

    return final_output