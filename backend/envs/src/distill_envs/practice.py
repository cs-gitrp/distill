"""One slice ready to be practised: its episodes, how their tools are answered, and what a try is worth. The adapters to
trainers (`for_trl`, `for_verifiers`) take nothing else."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field, replace

from distill_envs.arguments import read_arguments
from distill_envs.episodes import Call, Episode
from distill_envs.fidelity import compare
from distill_envs.play import play, teacher
from distill_envs.replay import Kind
from distill_envs.rewards import COST, GATES, Rewards, Score
from distill_envs.session import FAITHFUL, Answered, Attempt, Level, Session, Tools

AGAINST_THE_TEACHER = ("tool_name", "tool_args", "final_state", "answer_facts", *COST, *GATES)


@dataclass(slots=True)
class Practice:
    episodes: Sequence[Episode]
    tools: Tools
    rewards: Rewards
    seed: int = 0  # another one gives other simulated answers
    left_out: Counter[str] = field(default_factory=Counter)

    def session(self, episode_id: str) -> Session:
        return Session(self.episode(episode_id), self.tools, self.seed)

    def episode(self, episode_id: str) -> Episode:
        found = next((e for e in self.episodes if e.id == episode_id), None)
        if found is None:
            raise KeyError(f"no episode {episode_id!r} in this practice")
        return found


def ready(episodes: Iterable[Episode], tools: Tools, rewards: Rewards, seed: int = 0) -> Practice:
    """Has the teacher go through its own episodes first.

    Where its calls are answered otherwise than in the recording, the environment is wrong about that episode, however
    good the marks are: a private world is only ever compared with itself. Where the teacher doesn't get full marks, the
    environment or a reward is wrong. Where nothing can read its answer, any answer would be paid. In all three a
    student would be taught the mistake, so the episode is left out and counted. How a run went for the person, and what
    a judge thinks, may be less than full; they aren't measured against the teacher."""
    kept, left_out = [], Counter[str]()
    for e in episodes:
        seen = play(e, tools, teacher(e), seed)
        score = rewards(e, seen)
        less = [n for n in AGAINST_THE_TEACHER if score.parts.get(n) not in (None, 1.0)]
        if other := _answered_otherwise(e, seen):
            left_out[f"not what the recording says: {', '.join(other)}"] += 1
        elif score.broken or less:
            left_out[f"the teacher itself fails: {', '.join([*score.broken, *less])}"] += 1
        elif not score.usable:
            left_out[score.why] += 1
        else:
            kept.append(e)
    return Practice(kept, tools, rewards, seed, left_out)


def _answered_otherwise(e: Episode, seen: Attempt) -> list[str]:
    """The tools that told the teacher something else this time, though they claim to say what the real one does."""
    recorded = [r for s in e.steps for r in s.results]
    pairs = zip(seen.made, recorded, strict=False)  # shorter when the teacher needs more turns than there are
    return sorted({x.call.name for x, r in pairs if x.level in FAITHFUL and not compare(r, x.result).whole})


def graded(p: Practice, e: Episode, seen: Attempt, turns: Sequence[tuple[str, Sequence[Call]]]) -> Score:
    """Grades a conversation another program has carried on: per turn of the model, what it said and what it called.

    `seen` is what the session knows: what was answered, and how things stand. In which turn that was, only the
    conversation knows, and it alone has the calls that never came through, such as one for a tool there isn't."""
    answered, made = list(seen.made), list[Answered]()
    for turn, (_, calls) in enumerate(turns):
        for call in calls:
            found = next((x for x in answered if _same(x.call, call)), None)
            if found:
                answered.remove(found)
                made.append(replace(found, turn=turn))
            else:
                kind = p.tools.kinds.get(call.name, Kind.WRITE)
                made.append(Answered(call, "", Level.WRONG, turn, kind, "it never came to a tool"))
    # and what was answered but is missing in the conversation: it was too long, and the trainer cut it off
    made += [replace(x, turn=len(turns)) for x in answered]
    answer = turns[-1][0].strip() if turns and not turns[-1][1] else ""
    letters = sum(len(said) + sum(len(c.arguments) for c in calls) for said, calls in turns)
    return p.rewards(e, Attempt(tuple(made), answer, letters, seen.standing))


def _same(a: Call, b: Call) -> bool:
    return a.name == b.name and read_arguments(a.arguments) == read_arguments(b.arguments)
