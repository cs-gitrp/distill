# Invoices

Reads a folder of invoices with a language model and writes one file with what is in them. It runs every
night.

An invoice is a JSON file, as the mail import leaves it: its id, the customer it came from, and its text. All
invoices go through three steps, several at a time:

1. **read**: the seller, the date, the lines and the total are taken out of the text
2. **sort**: the invoice gets one of our cost categories
3. **check**: the lines are added up. When they don't make the total, a second look at the text says what is wrong

An invoice that can't be read is in the result with its error, and the others go on.

## Run it

```sh
pip install -r requirements.txt
export LLM_URL=https://api.openai.com/v1   # or any other provider with the same API
export LLM_KEY=...
python -m invoices inbox --out results.json
```

| setting | what it is | when it isn't set |
|---|---|---|
| `LLM_URL` | the model provider's address | OpenAI's |
| `LLM_KEY` | the key for it | needed |
| `LLM_MODEL` | the model | `gpt-4o-mini` |
| `WORKERS` | invoices at a time | `4` |

It ends with 0 when every invoice was read, and with 1 when one was not.

## Tests

`python -m pytest`. They start a small provider of their own and need no network.
