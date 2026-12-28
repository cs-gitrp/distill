# Helpdesk

Answers the questions of a shop's customers from the shop's own articles.

A customer opens a ticket and asks in it. The question is first rewritten so that it can be understood without
the rest of the ticket, then the best one to three articles are looked up, and the answer is written from
those. Under each answer is a thumbs up and a thumbs down.

## Run it

```sh
pip install -r requirements.txt
export OPENAI_BASE_URL=https://api.openai.com/v1   # or any other provider with the same API
export OPENAI_API_KEY=...
uvicorn app.main:app --port 8000
```

| setting | what it is | when it isn't set |
|---|---|---|
| `OPENAI_BASE_URL` | the model provider's address | OpenAI's |
| `OPENAI_API_KEY` | the key for it | needed |
| `MODEL` | the model | `gpt-4o-mini` |
| `DATA_DIR` | where the database is | `data` |

## The API

| | |
|---|---|
| `POST /customers` `{"name"}` | a new customer: `{"id"}` |
| `DELETE /customers/{id}` | deletes the customer with all tickets: `{"deleted": true}` |
| `POST /customers/{id}/tickets` | a new ticket: `{"id"}` |
| `POST /tickets/{id}/questions` `{"text"}` | `{"id", "answer", "articles"}` |
| `GET /tickets/{id}` | the questions and answers so far |
| `POST /answers/{id}/thumbs` `{"up": true}` | what the customer thought of an answer |

## Tests

`python -m pytest`. They start a small provider of their own and need no network.
