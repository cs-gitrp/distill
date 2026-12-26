"""How reliably a model solves its tasks, and whether it takes the right steps (P2, EVALS §4.2).

- **pass^k:** the chance that one task is solved in k tries out of k, over tasks. A model that solves each task nine
  times in ten solves it four times running in only two of three. The estimate is tau-bench's
  (https://arxiv.org/abs/2406.12045): of the n tries that were made, the share of ways to pick k that are all solved.
- **Steps:** each call of a run against the original model's: the right tool, the right arguments, needed or not. It is
  counted by `distill_envs.rewards`, so a student is examined by the rules it practised with.

Tasks, or runs, are what is drawn; tries of one task are no new evidence about other tasks.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from math import comb

from distill_envs.episodes import Call, Episode
from distill_envs.rewards import Graded, graded, tool_args, tool_name, unneeded_call
from distill_envs.session import Attempt

from distill_evals.corrected import Estimate, mean_95

Tries = Mapping[str, Sequence[bool | None]]  # task -> whether each try solved it; None: nobody could tell


@dataclass(frozen=True, slots=True)
class PassK:
    k: int
    share: Estimate | None  # None: too few tasks could be graded to say how sure it is
    left_out: int  # tasks with fewer than k tries that could be graded
    ungraded: int  # tries. Many of them make the share a statement about the other tries only


def all_of(solved: Sequence[bool | None], k: int) -> float | None:
    """The chance that k tries all solve this task, without bias, from n >= k of them."""
    told = [s for s in solved if s is not None]
    return comb(sum(told), k) / comb(len(told), k) if 0 < k <= len(told) else None


def pass_k(tries: Tries, k: int, conversations: Mapping[str, str] | None = None) -> PassK:
    found = {task: v for task, solved in tries.items() if (v := all_of(solved, k)) is not None}
    talks = [conversations[task] if conversations else task for task in found]
    ungraded = sum(s is None for solved in tries.values() for s in solved)
    return PassK(k, mean_95(list(found.values()), talks), len(tries) - len(found), ungraded)


def paired(student: Tries, teacher: Tries, k: int) -> tuple[list[float], list[float], int]:
    """Both models on the same tasks, for `decide.Measured`, and how many tasks one of them has too few tries of."""
    if student.keys() != teacher.keys():
        raise ValueError("both models have to try the same tasks")
    both = [(all_of(student[task], k), all_of(teacher[task], k)) for task in sorted(student)]
    told = [(s, t) for s, t in both if s is not None and t is not None]
    return [s for s, _ in told], [t for _, t in told], len(both) - len(told)


@dataclass(frozen=True, slots=True)
class Steps:
    """One run, call by call."""

    calls: tuple[Graded, ...]
    missed: tuple[Call, ...]  # the original model needed it and it was never called
    tool: float | None  # None: the original model called nothing
    arguments: float | None
    needed: float


def steps(e: Episode, a: Attempt) -> Steps:
    calls, missed = graded(e, a)
    return Steps(tuple(calls), tuple(missed), tool_name(e, a), tool_args(e, a), unneeded_call(e, a) or 0.0)


@dataclass(frozen=True, slots=True)
class StepAgreement:
    """Every run counts the same, however many calls it has. None: too few conversations to say how sure it is."""

    runs: int
    tool: Estimate | None  # the right tools, in an order the original's allows
    arguments: Estimate | None
    needed: Estimate | None  # share of the calls made that were needed
    exact: Estimate | None  # runs with every tool and argument right and no call too many
    without_calls: int  # runs in which the original model called nothing. There only `needed` says something


def step_agreement(runs: Sequence[tuple[Episode, Attempt]]) -> StepAgreement:
    found = [(e.conversation or e.run_id, steps(e, a)) for e, a in runs]
    with_calls = [(talk, s) for talk, s in found if s.tool is not None]

    def over(values: Sequence[tuple[str, float]]) -> Estimate | None:
        return mean_95([v for _, v in values], [talk for talk, _ in values])

    return StepAgreement(
        len(found),
        over([(talk, s.tool or 0.0) for talk, s in with_calls]),
        over([(talk, s.arguments or 0.0) for talk, s in with_calls]),
        over([(talk, s.needed) for talk, s in found]),
        over([(talk, float((s.tool, s.arguments, s.needed) == (1, 1, 1))) for talk, s in with_calls]),
        len(found) - len(with_calls),
    )
