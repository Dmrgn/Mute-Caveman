"""As eval_flash.py but for the caveman set: data/interim/llm2/cm/eval_<V>.jsonl -> cm/out_<V>.jsonl. Usage: eval_cm.py <run_id> <A|C> [--undeploy]

    python eval_flash.py <run_id> <variant A-D> [--undeploy]
Writes data/interim/llm2/out_<V>.jsonl (one row per eval prompt with the model output).
"""
import json, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from flash.client.http import client_from_config

ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / "data/interim/llm2"
BUSY = {"queued", "provisioning", "deploying", "verifying", "pending", "building", "starting"}


def load_env():
    import os
    for l in (ROOT / ".env").read_text().splitlines():
        k, s, v = l.partition("=")
        if s and not k.startswith("#"): os.environ.setdefault(k.strip(), v.strip())


def main():
    load_env()
    run_id, v = sys.argv[1], sys.argv[2]
    c = client_from_config()
    dep = c.deploy(run_id)
    print("deploy:", {k: dep.get(k) for k in ("state", "error")}, flush=True)
    t0 = time.time()
    while time.time() - t0 < 1800:
        d = c.deployment_for(run_id) or {}
        st = str(d.get("state"))
        if st in ("ready", "deployed"): break
        if st in ("failed", "revocation_failed"): sys.exit(f"deploy failed: {d}")
        print("  state", st, int(time.time() - t0), flush=True); time.sleep(15)
    rows = [json.loads(l) for l in (DATA / "cm" / f"eval_{v}.jsonl").read_text().splitlines()]
    done = {}
    out_path = DATA / "cm" / f"out_{v}.jsonl"
    if out_path.exists():
        for l in out_path.read_text().splitlines():
            r = json.loads(l); done[(r["id"], r["level"], r["bnd"])] = r

    def one(r):
        if (r["id"], r["level"], r["bnd"]) in done: return done[(r["id"], r["level"], r["bnd"])]
        for a in range(5):
            try:
                resp = c.chat(run_id, [{"role": "user", "content": r["input"]}], temperature=0.0, max_tokens=64)
                txt = (resp["choices"][0]["message"].get("content") or "").strip()
                break
            except Exception as e:
                txt = f"<<error {str(e)[:100]}>>"; time.sleep(3 + 3 * a)
        o = dict(r, pred=txt)
        with open(out_path, "a") as f: f.write(json.dumps(o) + "\n")
        return o

    with ThreadPoolExecutor(6) as ex:
        for i, _ in enumerate(ex.map(one, rows)):
            if i % 100 == 0: print(f"  {i}/{len(rows)}", flush=True)
    if "--undeploy" in sys.argv: print(c.undeploy(run_id))


if __name__ == "__main__":
    main()
