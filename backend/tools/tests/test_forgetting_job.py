"""The forgetting check: BFCL's own files go in, one line for every question comes out."""

import json
import re
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path

import pytest
from distill_evals.decide import difference
from register_test_set import BFCL

ROOT = Path(__file__).resolve().parents[3]
JOB = (ROOT / "backend" / "learning" / "kaggle" / "forgetting.py").read_text(encoding="utf-8")
CELLS = dict(re.findall(r"^# %% file: /tmp/w/(\w+)\.py\n(.*?)(?=^# %%|\Z)", JOB, re.M | re.S))
KINDS = eval(re.search(r"^KINDS = (\{.*?\})  #", JOB, re.M | re.S)[1])  # noqa: S307 (our own file)

# As much of BFCL as the script touches. It leaves files where the real one leaves them, in the same form.
FAKE = {
    "_llm_response_generation": """
import json, os
from pathlib import Path
from .utils import load_dataset_entry
ANSWERS = json.loads(os.environ["ANSWERS"])
def main(args):
    root = Path(os.environ["BFCL_PROJECT_ROOT"])
    (root / "args.json").write_text(json.dumps(vars(args)))
    chosen = root / "test_case_ids_to_generate.json"
    for kind in args.test_category:
        ids = json.loads(chosen.read_text())[kind] if args.run_ids else [e["id"] for e in load_dataset_entry(kind)]
        out = root / "result" / args.model[0] / "single" / f"BFCL_v4_{kind}_result.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        rows = [{"id": i, "result": ANSWERS[i]} for i in reversed(ids) if ANSWERS[i] is not None]
        out.write_text("".join(json.dumps(r) + "\\n" for r in rows))
""",
    "utils": """
def load_dataset_entry(kind):
    return [{"id": f"{kind}_{i}"} for i in range(4)]
""",
    "constants.model_config": """
from collections import namedtuple
MODEL_CONFIG_MAPPING = {}
NAMES = "model_name display_name url org license model_handler is_fc_model underscore_to_dot"
ModelConfig = namedtuple("ModelConfig", NAMES)
""",
    "eval_checker.eval_runner": """
import json, os
from pathlib import Path
def main(models, kinds, results, scores, partial_eval):
    root = Path(os.environ["BFCL_PROJECT_ROOT"])
    for kind in kinds:
        (path,) = (root / "result" / models[0]).rglob(f"BFCL_v4_{kind}_result.json")
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        wrong = [{"id": r["id"], "valid": False} for r in rows if r["result"] == "wrong"]
        out = root / "score" / models[0] / "single" / f"BFCL_v4_{kind}_score.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text("".join(json.dumps(r) + "\\n" for r in [{"accuracy": 0}, *wrong]))
""",
    "model_handler.api_inference.openai_completion": "class OpenAICompletionsHandler: ...",
}


def asked(tmp_path, answers, few=0):
    for name, body in FAKE.items():
        path = tmp_path / "lib" / "bfcl_eval" / (name.replace(".", "/") + ".py")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(body, encoding="utf-8")
    (tmp_path / "ask.py").write_text(CELLS["ask"], encoding="utf-8")
    root = tmp_path / "root"
    root.mkdir()
    a = {"who": "student", "kinds": ["simple", "none"], "few": few, "at_once": 3, "url": "http://x/v1"}
    a |= {"root": str(root), "out": str(root / "found.json")}
    env = {"ANSWERS": json.dumps(answers), "PYTHONPATH": str(tmp_path / "lib"), "PYTHONUTF8": "1"}
    ran = subprocess.run(
        [sys.executable, str(tmp_path / "ask.py"), json.dumps(a)], capture_output=True, text=True, check=False, env=env
    )
    return ran, root


def everything(**other):
    return {f"{kind}_{i}": "fine" for kind in ("simple", "none") for i in range(4)} | other


def test_every_question_gets_one_line_in_bfcls_order(tmp_path):
    ran, root = asked(tmp_path, everything(simple_1="wrong"))
    assert ran.returncode == 0, ran.stderr
    found = json.loads((root / "found.json").read_text())
    assert [r["id"] for r in found] == [f"{k}_{i}" for k in ("simple", "none") for i in range(4)]
    assert [r["id"] for r in found if not r["right"]] == ["simple_1"]
    args = json.loads((root / "args.json").read_text())
    assert (args["num_threads"], args["temperature"], args["run_ids"]) == (3, 0.001, False)


def test_a_reply_that_cannot_be_read_is_wrong_even_where_silence_is_right(tmp_path):
    # BFCL marks it as right among the questions that no function fits
    ran, root = asked(tmp_path, everything(none_2="Error during inference: 500"))
    assert ran.returncode == 0, ran.stderr
    (lost,) = [r for r in json.loads((root / "found.json").read_text()) if not r["right"]]
    assert lost["id"] == "none_2" and lost["unreadable"]


def test_a_missing_answer_stops_it(tmp_path):
    ran, root = asked(tmp_path, everything(simple_3=None))
    assert "3 answers to 4 questions" in ran.stderr and not (root / "found.json").exists()


def test_a_rehearsal_asks_a_few_of_every_kind(tmp_path):
    ran, root = asked(tmp_path, everything(), few=2)
    assert ran.returncode == 0, ran.stderr
    found = json.loads((root / "found.json").read_text())
    assert [r["id"] for r in found] == ["simple_0", "simple_2", "none_0", "none_2"]


def compare(student, untrained):
    body = re.search(r"^def compare\(.*?(?=^\w)", JOB, re.M | re.S)[0]
    space = {"difference": difference, "asdict": asdict}
    exec(body, space)  # noqa: S102 (our own file)
    return space["compare"](student, untrained)


def rows(right):
    return [{"id": i, "right": r, "unreadable": False} for i, r in enumerate(right)]


def test_the_two_are_compared_question_by_question():
    found = compare(rows([1, 0, 0, 1]), rows([1, 1, 1, 0]))
    assert (found["questions"], found["student"], found["untrained"]) == (4, 0.5, 0.75)
    assert (found["lost"], found["gained"]) == (2, 1)
    assert found["difference"]["mean"] == pytest.approx(-0.25)
    with pytest.raises(SystemExit):
        compare(rows([1, 0]), rows([1]))


def test_the_job_the_bar_and_the_list_of_exam_texts_name_the_same_questions():
    assert list(KINDS) == BFCL.split() and sum(KINDS.values()) == 1590
    (bar,) = json.loads((ROOT / "evals" / "bars" / "2026-12-29-phase2-forgetting.json").read_text())["bars"]
    assert "1,590" in bar["metric"]
    source = json.loads((ROOT / "evals" / "exclusions" / "bfcl.json").read_text(encoding="utf-8"))["source"]
    version = re.search(r'^BFCL = "(.*)"', JOB, re.M)[1]
    assert source == f"bfcl-eval {version}, bfcl_eval/data, BFCL_v4: {BFCL}"
