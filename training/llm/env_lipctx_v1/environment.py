"""env_lipctx_v1: reconstruct a spoken sentence from noisy lip-reading phonemes, optionally using text visible on the speaker's screen.

Row: {"input": <prompt>, "output": <sentence>, "metadata": {"ctx", "sev", "src"}}.
  input   [screen] before/after the cursor and/or other visible words (optional), then [lips] the phonemes, then [sentence]
  output  the sentence, lower case, no punctuation (this is also the SFT target)
Reward: 1 - word error rate (clipped to [0, 1]); the metrics SFT logs are loss only, the reward is used by evals and any later GRPO run.
Self-contained on purpose: no imports from the repository, no data outside dataset/train.jsonl.
"""

from __future__ import annotations

import json
import re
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


def words(text: str) -> list[str]:
    return re.sub(r"[^a-z' ]", " ", text.lower()).split()


def word_error_rate(ref: list[str], hyp: list[str]) -> float:
    prev = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, 1):
        cur = [i]
        for j, h in enumerate(hyp, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (r != h)))
        prev = cur
    return prev[-1] / max(len(ref), 1)


class LipContextEnv(EnvironmentSingleTurn):
    dataset = load_jsonl(DEFAULT_DATASET_PATH)

    def build_prompt_messages(self, example: TaskExample, prompt_text: str):
        return [{"role": "user", "content": example.input}]

    def score_response(self, example: TaskExample, response_text: str) -> RewardResult:
        wer = word_error_rate(words(str(example.output or "")), words(response_text))
        return RewardResult(score=max(0.0, 1.0 - wer), threshold=0.8)


def load_environment(dataset_path: str | None = None, **kwargs) -> LipContextEnv:
    env = LipContextEnv()
    if dataset_path:
        env.dataset = load_jsonl(dataset_path)
    return env
