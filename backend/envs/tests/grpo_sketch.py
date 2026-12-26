"""How a GRPO job uses a slice. `test_trl.py` trains a tiny model with it, and GitHub Actions checks its types against
TRL's own."""

# TRL's documentation imports from `trl`, which its own type marker doesn't call public
# pyright: reportPrivateImportUsage=false

from collections.abc import Callable, Iterable, Mapping
from pathlib import Path
from typing import Any

from distill_envs import for_trl
from distill_envs.episodes import load, still_allowed
from distill_envs.fidelity import Bar, allowed, measure
from distill_envs.practice import Practice, ready
from distill_envs.replay import Kind, Pool
from distill_envs.rewards import Recipe, Rewards
from distill_envs.session import Level, Tools
from trl import GRPOConfig, GRPOTrainer


def slice_of(
    file: Path,  # episodes of the training split, never goldens
    kinds: Mapping[str, Kind],  # as the owner of the app declares its tools
    bars: Mapping[Level, Bar],
    recipe: Mapping[str, Any],
    gone: Callable[[Iterable[str]], set[str]],  # `TraceStore.gone` of this tenant
) -> Practice:
    episodes = still_allowed(load(file), gone)
    tools = Tools(kinds, Pool(episodes, kinds), allowed(measure(episodes, kinds), bars))
    return ready(episodes, tools, Rewards(Recipe.read(recipe)))


def train(practice: Practice, adapter: str, out: Path, make: type[GRPOTrainer] = GRPOTrainer, **settings: Any) -> None:
    environments = for_trl.environments(practice)
    trainer = make(
        model=adapter,
        args=GRPOConfig(output_dir=str(out), max_tool_calling_iterations=12, **settings),
        train_dataset=for_trl.dataset(practice),
        environment_factory=environments,
        reward_funcs=for_trl.reward(practice),
    )
    try:
        trainer.train()
        trainer.save_model()
    finally:
        environments.close()
