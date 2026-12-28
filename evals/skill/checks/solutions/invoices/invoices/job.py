"""Takes a folder of invoices through the steps."""

import contextlib
import json
import os
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from invoices.model import ModelError, distill
from invoices.steps import STEPS, Invoice

WORKERS = int(os.environ.get("WORKERS", "4"))


def load(folder: Path) -> list[Invoice]:
    found = [json.loads(path.read_text(encoding="utf-8")) for path in sorted(folder.glob("*.json"))]
    invoices = [Invoice(id=f["id"], customer=f["customer"], text=f["text"]) for f in found]
    for invoice in invoices if distill else []:
        invoice.run = distill.run("read an invoice", user=invoice.customer, sources=[invoice.id])
    return invoices


def attempt(step: Callable[[Invoice], None], invoice: Invoice) -> None:
    """One step of one invoice. What goes wrong is written down, and the other invoices go on."""
    try:
        with invoice.run or contextlib.nullcontext():  # the threads don't know it by themselves
            step(invoice)
    except ModelError as e:
        invoice.error = f"{step.__name__}: {e}"


def run(folder: Path, out: Path) -> bool:
    """Whether every invoice was read."""
    invoices = load(folder)
    with ThreadPoolExecutor(WORKERS) as pool:
        for step in STEPS:
            left = [i for i in invoices if not i.error]
            for done in [pool.submit(attempt, step, i) for i in left]:
                done.result()
    for i in invoices:
        if i.run:
            i.run.outcome(success=not (i.error or i.problem))
    results = [i.result() for i in invoices]
    out.write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return not any(i.error for i in invoices)
