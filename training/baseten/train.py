"""Baseten Loops smoke test: LoRA SFT of a small LLM on viseme sequence -> spoken sentence.

Docs: https://docs.baseten.co/loops/quickstart and /loops/train-on-your-data.
Needs BASETEN_API_KEY (read from the repo-root .env if not already exported) and Loops early access.
Run from anywhere: `python training/baseten/train.py`.
"""
import argparse
import json
import os
import tomllib
import urllib.request
from pathlib import Path

from baseten.loops import AdamParams, Datum, ModelInput, SamplingParams, ServiceClient, TensorData

HERE = Path(__file__).parent
ROOT = HERE.parents[1]
TIMEOUT = 600.0


def load_env():
    env = ROOT / ".env"
    if env.exists():
        for line in env.read_text().splitlines():
            key, sep, val = line.partition("=")
            if sep and not key.startswith("#"):
                os.environ.setdefault(key.strip(), val.strip())


def deactivate(run_id):
    """Trainer/sampler GPUs bill until the run is deactivated; saved checkpoints stay available."""
    req = urllib.request.Request(
        f"https://api.baseten.co/v1/loops/runs/{run_id}/deactivate",
        data=b"{}",
        headers={"Authorization": f"Bearer {os.environ['BASETEN_API_KEY']}", "Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        print(f"deactivated run {run_id} (HTTP {resp.status})")


def prompt_ids(tokenizer, text):
    prompt = tokenizer.apply_chat_template(
        [{"role": "user", "content": text}], tokenize=False, add_generation_prompt=True, enable_thinking=False
    )
    return tokenizer.encode(prompt, add_special_tokens=False)


def to_datum(tokenizer, row):
    p = prompt_ids(tokenizer, row["input"])
    a = tokenizer.encode(row["output"] + "<|im_end|>", add_special_tokens=False)
    full = p + a
    targets = [-100] * (len(p) - 1) + a  # mask the prompt, supervise the answer
    return Datum(
        model_input=ModelInput.from_ints(full[:-1]),
        loss_fn_inputs={"target_tokens": TensorData(data=targets, dtype="int64", shape=[len(targets)])},
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(HERE / "configs" / "sft.toml"))
    args = ap.parse_args()
    cfg_path = Path(args.config).resolve()
    cfg = tomllib.loads(cfg_path.read_text())
    tc = cfg["train"]

    load_env()
    rows = [json.loads(line) for line in (cfg_path.parent / cfg["dataset"]).resolve().read_text().splitlines() if line.strip()]
    rows = rows[: tc["max_examples"]]

    service_client = ServiceClient()
    training_client = service_client.create_lora_training_client(base_model=cfg["model"], rank=tc["lora_rank"])
    print(f"session_id={service_client.session_id} run_id={training_client.run_id}")
    try:
        tokenizer = training_client.get_tokenizer()
        data = [to_datum(tokenizer, r) for r in rows]

        step = 0
        for epoch in range(tc["epochs"]):
            for start in range(0, len(data), tc["batch_size"]):
                fb = training_client.forward_backward(data=data[start : start + tc["batch_size"]]).result(timeout=TIMEOUT)
                training_client.optim_step(AdamParams(learning_rate=tc["learning_rate"])).result(timeout=TIMEOUT)
                step += 1
                print(f"epoch {epoch + 1} step {step} loss={fb.loss:.4f}")

        saved = training_client.save_weights_for_sampler(name=f"step-{step}").result(timeout=TIMEOUT)
        print(f"sampler weights at {saved.path}")

        # Eyeball one row from the tuned weights (train-set row: this only checks the plumbing, not generalization).
        sampler = training_client.create_sampling_client(model_path=saved.path)
        sample = sampler.sample(
            prompt=ModelInput.from_ints(prompt_ids(tokenizer, rows[0]["input"])),
            num_samples=1,
            sampling_params=SamplingParams(max_tokens=32),
        )
        print(f"expected  : {rows[0]['output']!r}")
        print(f"completion: {tokenizer.decode(sample.sequences[0].tokens)!r}")
    finally:
        deactivate(training_client.run_id)


if __name__ == "__main__":
    main()
