"""The chat's API."""

import json
import logging
from collections.abc import AsyncIterator

from app import chats, model
from app.chats import Chat
from distill_sdk import NotForgotten
from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from openai import OpenAIError
from pydantic import BaseModel

log = logging.getLogger(__name__)
app = FastAPI(title="Chat")


class NewChat(BaseModel):
    user: str
    incognito: bool = False


class Message(BaseModel):
    text: str


def found(chat_id: str) -> Chat:
    if not (chat := chats.find(chat_id)):
        raise HTTPException(404, "No such chat")
    return chat


def event(**said: object) -> str:
    return f"data: {json.dumps(said)}\n\n"


@app.get("/health")
async def health() -> dict:
    return {"ok": True}


@app.post("/chats", status_code=201)
async def open_chat(new: NewChat) -> dict:
    chat = Chat(user=new.user, incognito=new.incognito)
    chats.save(chat)
    return {"id": chat.id}


@app.get("/chats/{chat_id}")
async def read_chat(chat_id: str) -> dict:
    chat = found(chat_id)
    return {"title": chat.title, "messages": chat.messages}


@app.get("/users/{user}/chats")
async def list_chats(user: str) -> list[dict]:
    return [{"id": chat.id, "title": chat.title} for chat in chats.of_user(user)]


@app.post("/chats/{chat_id}/messages")
async def send(chat_id: str, message: Message) -> StreamingResponse:
    chat = found(chat_id)

    async def events() -> AsyncIterator[str]:
        pieces = []
        try:
            async for piece in model.answer(chat, message.text):
                pieces.append(piece)
                yield event(delta=piece)
        except OpenAIError as e:
            log.warning("no answer: %s", type(e).__name__)
            yield event(error="The model can't answer right now")
            return
        said = [{"role": "user", "content": message.text}, {"role": "assistant", "content": "".join(pieces)}]
        chat.messages += said
        chats.save(chat)
        yield event(done=True)

    return StreamingResponse(events(), media_type="text/event-stream")


@app.delete("/chats/{chat_id}")
async def delete_chat(chat_id: str) -> dict:
    if not found(chat_id).incognito:
        try:
            await model.distill.aforget(conversation=chat_id)
        except NotForgotten as e:
            raise HTTPException(503, "The chat can't be deleted right now. Please try again") from e
    chats.delete(chat_id)
    return {"deleted": True}
