"""Freesolo environment: noisy viseme sequence -> spoken sentence (replaces the Cerebras reconstruct call).

Rebuild the data with `python build_dataset.py`, publish with `flash env push --name mute-caveman .`.
"""

from __future__ import annotations

import json
from pathlib import Path

from freesolo.datasets.types import TaskExample
from freesolo.environments import EnvironmentSingleTurn, RewardResult


DEFAULT_DATASET_PATH = Path(__file__).parent / "dataset" / "train.jsonl"


def load_jsonl(path: str | Path):
    rows = []
    with Path(path).open() as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def wer_reward(example: TaskExample, response_text: str) -> RewardResult:
    """1 - word error rate (clipped to [0, 1]); used by evals and any later GRPO run, SFT ignores it."""
    ref = str(example.output or "").split()
    hyp = response_text.strip().lower().split()
    prev = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, 1):
        cur = [i]
        for j, h in enumerate(hyp, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (r != h)))
        prev = cur
    wer = prev[-1] / max(len(ref), 1)
    return RewardResult(score=max(0.0, 1.0 - wer), threshold=0.8)


class VisemeEnv(EnvironmentSingleTurn):
    dataset = load_jsonl(DEFAULT_DATASET_PATH)

    def build_prompt_messages(self, example: TaskExample, prompt_text: str):
        return [{"role": "user", "content": example.input}]

    def score_response(self, example: TaskExample, response_text: str) -> RewardResult:
        return wer_reward(example, response_text)


def load_environment(dataset_path: str | None = None, **kwargs) -> VisemeEnv:
    env = VisemeEnv()
    if dataset_path:
        env.dataset = load_jsonl(dataset_path)
    return env
