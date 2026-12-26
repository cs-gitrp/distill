"""The real GRPOTrainer with a tiny model. Runs where TRL is installed: `.github/workflows/envs.yml`."""

import json
from pathlib import Path

import pytest

pytest.importorskip("trl")

from distill_envs import for_trl, made_up
from distill_envs.episodes import load
from distill_envs.fidelity import read_bars
from distill_envs.practice import ready
from distill_envs.replay import Pool
from distill_envs.rewards import Recipe, Rewards
from distill_envs.session import Tools
from distill_evals.contamination import Guard, Registered
from distill_evals.teachers import Teachers, Terms
from grpo_sketch import keep_training_part, slice_of, train
from trl import GRPOTrainer

ROOT = Path(__file__).resolve().parents[3]
# The model TRL tests its own environments with, at a fixed commit: TRL only reads tool calls of chat templates it knows
# to the letter, and a newer upload may carry a template this TRL hasn't seen.
MODEL = "trl-internal-testing/tiny-Qwen3MoeForCausalLM"
REVISION = {"revision": "c3314bf03b67c8e547516e9c5fda87c08a88d480"}
EPISODES = made_up.unscrubbed(made_up.runs(7)).episodes[1:3]  # a refund, and a question about shipping
PRACTICE = ready(EPISODES, Tools(made_up.KINDS, Pool(EPISODES, made_up.KINDS)), Rewards(Recipe()))


class Scripted(GRPOTrainer):
    """A tiny model writes nonsense. So what it writes is put in its mouth: the first try of a group does what the
    teacher did, the others say "Done." at once. All else is TRL: prompts, reading the calls, tools, rewards, the
    step."""

    seen: list = []  # noqa: RUF012
    prompts: list = []  # noqa: RUF012

    def _generate_single_turn(self, prompt_ids, images, multimodal_fields, num_generations, has_tool_images=False):
        texts = [self._tokenizer.decode(ids) for ids in prompt_ids]
        self.prompts.extend(texts)
        said = []
        for n, text in enumerate(texts):
            e = next(e for e in EPISODES if e.opening[-1]["content"] in text)
            done = text.count("<tool_response>")
            first = "<tool_response>" in text or n == 0 or texts[n - 1] != text
            said.append(self._turn(e, done) if first else "Done.<|im_end|>")
        ids = [self._tokenizer.encode(s, add_special_tokens=False) for s in said]
        return ids, None, None

    def _turn(self, e, done):
        if done == len(e.steps):
            return f"{e.answer}<|im_end|>"
        calls = [{"name": c.name, "arguments": json.loads(c.arguments)} for c in e.steps[done].calls]
        return "\n".join(f"<tool_call>\n{json.dumps(c)}\n</tool_call>" for c in calls) + "<|im_end|>"

    def _calculate_rewards(self, inputs, prompts, completions, completion_ids_list):
        rewards = super()._calculate_rewards(inputs, prompts, completions, completion_ids_list)
        self.seen.extend(zip([x["episode"] for x in inputs], rewards[:, 0].tolist(), completions, strict=True))
        return rewards


def test_a_step_of_the_real_trainer(tmp_path):
    Scripted.seen.clear()
    train(
        PRACTICE, MODEL, tmp_path, Scripted, num_generations=2, per_device_train_batch_size=2, max_steps=2,
        max_completion_length=2048, model_init_kwargs=REVISION, report_to=[], use_cpu=True, bf16=False, fp16=False,
        logging_steps=1,
    )  # fmt: skip
    assert {e for e, _, _ in Scripted.seen} == {e.id for e in PRACTICE.episodes}
    by_answer = {c[-1]["content"].strip(): r for _, r, c in Scripted.seen}
    assert by_answer.pop("Done.") == 0.0
    assert set(by_answer.values()) == {1.0}
    # the model was shown each tool exactly as the app declares it
    for tool in made_up.TOOLS:
        assert json.dumps(tool, ensure_ascii=False) in Scripted.prompts[0]
    log = json.loads((tmp_path / "checkpoint-2" / "trainer_state.json").read_text())["log_history"][0]
    assert log["part/tool_name"] == 0.5
    assert log["level/F1/mean"] == 1.0


def test_the_dataset_adds_no_fields_to_a_message():
    rows = list(for_trl.dataset(PRACTICE))
    assert rows == for_trl.rows(PRACTICE)


def test_from_recorded_runs_to_a_practice(tmp_path):
    episodes = made_up.unscrubbed(made_up.runs(210)).episodes
    ours = Teachers((Terms("ours", ("rules",), "our own code", "yes", "", "", "", "2026-12-26"),), "made-up", "ours")
    asked = episodes[3].opening[-1]["content"]  # let this one be in a public test set
    guard = Guard([Registered.of("exam", "made up", [asked])])
    report = keep_training_part(episodes, guard, ours, tmp_path / "train.jsonl")
    kept = load(tmp_path / "train.jsonl")
    assert len(kept) == report["rows"]["train"] > 30
    assert not any(asked in e.opening[-1]["content"] for e in kept)

    bars = read_bars(json.loads((ROOT / "evals/bars/2026-12-26-phase3-env-fidelity.json").read_text("utf-8")))
    deleted = kept[0]
    practice = slice_of(tmp_path / "train.jsonl", made_up.KINDS, bars, {}, lambda ids: {deleted.request_ids[0]})
    assert {e.id for e in practice.episodes} == {e.id for e in kept} - {deleted.id}
    assert not practice.left_out
