"""A slice for `test_verifiers.py`, the way a taskset of `verifiers` is packed. Its tool server imports it too."""

from distill_envs import made_up
from distill_envs.practice import Practice, ready
from distill_envs.replay import Pool
from distill_envs.rewards import Recipe, Rewards
from distill_envs.session import Tools

try:
    from distill_envs.for_verifiers import RecordedTaskset
except ImportError:  # pytest looks into every file here, also where `verifiers` isn't installed
    RecordedTaskset = None

__all__ = ["RecordedTaskset"]


def practice() -> Practice:
    episodes = made_up.unscrubbed(made_up.runs(7)).episodes
    return ready(episodes, Tools(made_up.KINDS, Pool(episodes, made_up.KINDS)), Rewards(Recipe()))
