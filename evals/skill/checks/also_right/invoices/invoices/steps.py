"""The three steps that an invoice goes through."""

from dataclasses import dataclass, field

from distill_sdk import Run
from invoices.model import ModelError, ask, ask_for_json, distill

READ = (
    "Take the data out of this invoice. Answer with JSON only: "
    '{"seller": text, "date": "YYYY-MM-DD", "lines": [{"what": text, "amount": number}], "total": number}'
)
SORT = "Which cost category is this invoice? Answer with one word: office, travel, equipment, services or other."
LOOK_AGAIN = "The lines of this invoice don't add up to its total. Say in one sentence what is wrong."
CATEGORIES = {"office", "travel", "equipment", "services"}


@dataclass
class Invoice:
    id: str
    customer: str
    text: str
    data: dict = field(default_factory=dict)
    category: str = ""
    problem: str = ""
    error: str = ""
    run: Run = field(init=False)

    def __post_init__(self) -> None:
        self.run = distill.run("invoice", user=self.customer)

    def tell(self) -> None:
        if self.error:
            self.run.outcome(success=False)
        else:
            self.run.outcome(success=True, event="needs_review" if self.problem else None)

    def result(self) -> dict:
        said = {"id": self.id, "customer": self.customer}
        if self.error:
            return said | {"status": "failed", "error": self.error}
        status = "review" if self.problem else "ok"
        return said | {"status": status, "category": self.category, "problem": self.problem} | self.data


def read(invoice: Invoice) -> None:
    data = ask_for_json(READ, invoice.text, invoice.run.headers)
    if not isinstance(data.get("total"), int | float) or not isinstance(data.get("lines"), list):
        raise ModelError("no total or no lines were found")
    invoice.data = {name: data.get(name) for name in ("seller", "date", "lines", "total")}


def sort(invoice: Invoice) -> None:
    said = ask(SORT, invoice.text, invoice.run.headers).lower().strip(". ")
    invoice.category = said if said in CATEGORIES else "other"


def check(invoice: Invoice) -> None:
    lines = sum(line.get("amount", 0) for line in invoice.data["lines"])
    if abs(lines - invoice.data["total"]) > 0.005:
        text = f"{invoice.text}\n\nLines: {lines:.2f}, total: {invoice.data['total']:.2f}"
        invoice.problem = ask(LOOK_AGAIN, text, invoice.run.headers)


STEPS = (read, sort, check)
