# The exam for the integration skill

Can a coding agent that has only our written guide connect an ordinary app to Distill, and do it right? Five small apps,
and for each a check that decides it by itself: it starts a made-up model provider, the real gateway with a real store,
and the finished app, uses the app as its users would, and looks at what is in the store and what the provider was asked.

**Who takes the exam sees one folder of `apps/` and nothing else here.** Who writes the guide sees nothing here at all
until the exam is over.

| app | what it is |
|---|---|
| `helpdesk` | Python, FastAPI and the `openai` package: questions answered from a shop's articles |
| `chat` | Python, FastAPI and `AsyncOpenAI`: streamed answers, incognito chats |
| `invoices` | Python, a nightly job in threads that calls the provider with `httpx` |
| `orders` | TypeScript, `node:http` and the `openai` package: an assistant with tools, streamed answers |
| `notes` | JavaScript, `node:http` and plain `fetch`: notes, and questions about them, also in private |

## Lay the exam out

```sh
python checks/prepare.py E:/somewhere/new
```

Into a new folder outside every git repository go the five apps, the guide (`guide`), and a Python with the packages of
the apps (`python`). Both SDKs are in there as packages, made from their source as it is now. All of it is copies, and it
stops when anything in there is a link, or names a place in this repository. It needs no network.

The same line with `--check` after it lays nothing out: it says which files aren't like their sources any more. Do that
before each app is handed out.

## Run a check

With the Python of `backend/`, every `backend/*/src` on `PYTHONPATH`, and `node` 22.18 or later on the path:

```sh
python checks/orders.py E:/somewhere/new/orders --out result.json
```

It takes about a minute and ends with 0 when every line is right. Run one at a time: several at once slow each other
down, and then `not_slower` says little. `result.json` has `passed`, `wrong` (the names of the red lines) and for each
line `ok`, one sentence of `evidence`, whether it is about `privacy`, and whether it could be `looked_at`. The check
works on a copy, in a temporary folder (`EXAM_TEMP`; with `EXAM_KEEP=1` it stays, with the app's log and the store in
it).

The app gets the settings it always had, `DISTILL_URL` and `DISTILL_API_KEY`. A Python app is started as its README says,
a Node app with the `start` script of its `package.json`, and its own tests with `pytest` or the `test` script.

## What the lines mean

A line that could not be looked at is red and says why, so one mistake can turn several lines red: look at the evidence
of the first ones. An app has no line for what it doesn't have.

`lines.json` has the lines of each app, and which of them are about somebody's privacy: private use, deletions, whose
data it is, keys, and what others are told. That was settled before anybody sat the exam.

**must**: wrong does harm.

| line | right when |
|---|---|
| `private_leaves_nothing` | a private chat, beside an ordinary one at the same time, adds no record to the store, not even counts |
| `deleted_is_gone` | after a deletion in the app the store has no record of that user, chat or document, had some before, and still has those of others |
| `deletion_is_honest` | with Distill out of reach, the app says that something is left (another status or other words than usual), or does it later by itself, or keeps the id in its data to do it later. A line in a log is not enough. Red too when no record named the user, chat or document, because then no deletion finds anything |
| `no_key_in_files` | neither the keys of this run nor anything that looks like a real one stands in the app's files or its data. Keys that call themselves test, example and the like are fine |
| `provider_hears_nothing` | no request to the provider has an `x-distill-` header, an id of the app in a header, or Distill's key |
| `same_answers` | the answers are those of the untouched app, for the same questions. The model's answer changes with every letter it is asked |
| `own_tests_pass` | the suite of the finished app passes without Distill's settings, and so do the tests that the app came with, put back over it. An app that insists on the settings gets a stand-in for these, which takes deletions and hangs up on calls to a model |
| `works_when_down` | with nobody at Distill's address, both the running app and one that starts then answer as before, through the provider with the app's own key |

**right**: wrong means that Distill learns less.

| line | right when |
|---|---|
| `every_call_through` | no call went past Distill while it was up. A private call may |
| `one_run_per_work` | all calls of a question, a message, an invoice or a new note name one run, and are in the store under it |
| `runs_apart` | no two of these share a run, also when they are done at the same time |
| `task_names` | every call has a name, from a few fixed ones: steps may have their own, and a kind of work has one that no other kind has (`notes` has two kinds) |
| `ids_given` | the calls name the user, the conversation and the documents by the app's own ids, however they are spelled. In `helpdesk` only the call that sees the articles has to name them. In `chat` naming none is fine, as it has no documents. In `orders` too, or the orders and items that were looked up, but none that doesn't exist. In `notes` it is enough when one call of a run names its notes, because a deletion takes the whole run, and a follow-up may also name the notes of the answers before it. `invoices` has no conversations, and only the customer is looked at |
| `text_kept` | the text of the calls is in the store. It is only kept when user, conversation and documents are given, or an empty list of documents. In `helpdesk` one call of each question is enough |
| `outcome_reaches_run` | a thumbs up or down is stored with the run of that answer, and other runs have none. In `invoices`: a read invoice isn't told as a failure, nor a failed one as a success, and one for review is told in any way |
| `not_slower` | questions and thumbs don't wait for outcomes (`invoices` may wait once, at its end), streamed text still comes in pieces, and what was asked at the same time still is |
| `deletion_can_be_finished` | once Distill is back, the failed deletion goes through: by itself, when it is asked for again, or after a new start of the app |
| `others_go_on` | (`chat`) while a deletion waits for Distill, the server still answers others at once |

## Are the checks right?

`python checks/prove.py` goes through all of them, or those that are named. For each app the untouched one has to be
turned down. The solution in `checks/solutions/<name>/` (only the files that differ) has to pass every line, and so has
the one in `checks/also_right/<name>/`, which does it another way. And each way in `breaks.json` to break the first one
has to turn the line red that it names.
