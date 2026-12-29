"""The helpdesk's API."""

from fastapi import FastAPI, HTTPException
from openai import OpenAIError
from pydantic import BaseModel

from app import assistant, db

app = FastAPI(title="Helpdesk")


class NewCustomer(BaseModel):
    name: str


class Question(BaseModel):
    text: str


class Thumbs(BaseModel):
    up: bool


@app.get("/health")
def health() -> dict:
    return {"ok": True}


@app.post("/customers", status_code=201)
def add_customer(new: NewCustomer) -> dict:
    return {"id": db.add_customer(new.name)}


@app.delete("/customers/{customer_id}")
def delete_customer(customer_id: int) -> dict:
    if not db.delete_customer(customer_id):
        raise HTTPException(404, "No such customer")
    return {"deleted": True}


@app.post("/customers/{customer_id}/tickets", status_code=201)
def add_ticket(customer_id: int) -> dict:
    if not db.has_customer(customer_id):
        raise HTTPException(404, "No such customer")
    return {"id": db.add_ticket(customer_id)}


@app.get("/tickets/{ticket_id}")
def read_ticket(ticket_id: int) -> list[dict]:
    if not db.ticket(ticket_id):
        raise HTTPException(404, "No such ticket")
    return [{"id": a["id"], "question": a["question"], "answer": a["answer"]} for a in db.answers(ticket_id)]


@app.post("/tickets/{ticket_id}/questions")
def ask(ticket_id: int, question: Question) -> dict:
    if not db.ticket(ticket_id):
        raise HTTPException(404, "No such ticket")
    earlier = [a["question"] for a in db.answers(ticket_id)]
    try:
        reply = assistant.answer(earlier, question.text)
    except OpenAIError as e:
        raise HTTPException(502, "The assistant can't answer right now") from e
    articles = [a.id for a in reply.articles]
    answer_id = db.add_answer(ticket_id, question.text, reply.text, articles)
    return {"id": answer_id, "answer": reply.text, "articles": articles}


@app.post("/answers/{answer_id}/thumbs")
def thumbs(answer_id: int, said: Thumbs) -> dict:
    if not db.set_thumbs(answer_id, said.up):
        raise HTTPException(404, "No such answer")
    return {"ok": True}
