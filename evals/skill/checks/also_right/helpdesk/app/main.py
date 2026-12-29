"""The helpdesk's API."""

import logging

from app import assistant, db
from distill_sdk import NotForgotten
from fastapi import FastAPI, HTTPException, Response
from openai import OpenAIError
from pydantic import BaseModel

log = logging.getLogger(__name__)
app = FastAPI(title="Helpdesk")


@app.on_event("startup")
def forget_deleted() -> bool:
    """Deletes at Distill what was deleted here. What fails stays on the list for the next deletion or start."""
    for customer_id in db.to_forget():
        try:
            assistant.distill.forget(user=customer_id)
        except NotForgotten as e:
            log.warning("a deleted customer is still at Distill: %s", e)
            return False
        db.forgotten(customer_id)
    return True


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
def delete_customer(customer_id: int, response: Response) -> dict:
    if not db.delete_customer(customer_id):
        raise HTTPException(404, "No such customer")
    if not forget_deleted():
        response.status_code = 202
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
    if not (ticket := db.ticket(ticket_id)):
        raise HTTPException(404, "No such ticket")
    earlier = [a["question"] for a in db.answers(ticket_id)]
    try:
        reply = assistant.answer(ticket["customer_id"], ticket_id, earlier, question.text)
    except OpenAIError as e:
        raise HTTPException(502, "The assistant can't answer right now") from e
    articles = [a.id for a in reply.articles]
    answer_id = db.add_answer(ticket_id, question.text, reply.text, articles)
    db.note_run(answer_id, reply.run)
    return {"id": answer_id, "answer": reply.text, "articles": articles}


@app.post("/answers/{answer_id}/thumbs")
def thumbs(answer_id: int, said: Thumbs) -> dict:
    if not db.set_thumbs(answer_id, said.up):
        raise HTTPException(404, "No such answer")
    if run := db.run_of(answer_id):
        assistant.distill.outcome(run, thumbs="up" if said.up else "down")
    return {"ok": True}
