"""Materialise one Freesolo project folder per input variant: freesolo/<V>/{environment.py,dataset/train.jsonl,configs/sft.toml}."""
import shutil, sys
from pathlib import Path
HERE = Path(__file__).parent; DATA = HERE.parents[2] / "data/interim/llm2"
SRC_ENV = HERE.parents[1] / "freesolo/environment.py"
PROJECT = "b01312fd-b0bf-46d6-88d8-e4fe67226a24"
MODEL = "Qwen/Qwen3.5-4B"

def cfg(v, max_examples, epochs, env_id):
    return f'''# LoRA SFT of {MODEL} on synthetic noisy sequence -> sentence rows, input variant {v}.
model = "{MODEL}"
algorithm = "sft"
project = "{PROJECT}"

[environment]
id = "{env_id}"

[train]
epochs = {epochs}
max_examples = {max_examples}
lora_rank = 32
lora_alpha = 64
max_context_tokens = 256
'''

def main():
    for v in sys.argv[1:] or "ABCD":
        d = HERE / "freesolo" / v
        (d / "dataset").mkdir(parents=True, exist_ok=True); (d / "configs").mkdir(exist_ok=True)
        shutil.copy(SRC_ENV, d / "environment.py")
        shutil.copy(DATA / f"train_{v}.jsonl", d / "dataset/train.jsonl")
        (d / "configs/smoke.toml").write_text(cfg(v, 300, 1, f"REPLACE-{v}"))
        (d / "configs/full.toml").write_text(cfg(v, 28000, 1, f"REPLACE-{v}"))
main()
