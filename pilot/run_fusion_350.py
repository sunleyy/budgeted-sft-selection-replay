"""Seed-42 factorial comparison of new example selection and replay."""
import json
import math
import random
import re
import time
from collections import Counter, defaultdict

import pyarrow.parquet as pq
import torch
from math_verify import parse
from peft import LoraConfig, get_peft_model, get_peft_model_state_dict, set_peft_model_state_dict
from transformers import AutoModelForCausalLM, AutoTokenizer

from rescore import Judge
from helpers import ROOT, boxed, read_json, read_lines, write_json

OUT = ROOT / "results_fusion_350_seed42"
SEED = 42
PATH = ROOT / "models/Qwen3-0.6B"
CAP = 512
GROUPS = {"A": (False, False), "B": (True, False), "C": (False, True), "D": (True, True)}


def prompt(tokenizer, problem):
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": problem + "\nGive a concise solution and put the final answer in \\boxed{}."}],
        tokenize=False, add_generation_prompt=True, enable_thinking=False,
    )


def load_panels(splits):
    subjects = sorted({row["type"] for row in splits["train"]})
    dev = []
    for i, subject in enumerate(subjects):
        pool = [row for row in splits["dev"] if row["type"] == subject and boxed(row["solution"])]
        dev.extend(random.Random(SEED + i).sample(pool, 10))
    math = [
        (r["unique_id"], r["subject"], r["problem"], r["answer"])
        for r in read_lines(ROOT.parent / "V9_Core/data/MATH-500/test.jsonl")
    ]
    gsm_design = read_json(ROOT / "design.json")
    gsm_rows = pq.read_table(ROOT / "test.parquet").to_pylist()
    gsm = [
        (i, "GSM8K", gsm_rows[i]["question"], gsm_rows[i]["answer"].rsplit("####", 1)[1].strip().replace(",", ""))
        for i in gsm_design["gsm_ids"]
    ]

    def math_rows(rows):
        return [(r["id"], r["type"], r["problem"], boxed(r["solution"])) for r in rows]

    return subjects, math_rows(dev), math_rows(splits["internal_panel"]), math, gsm


def candidates(splits, tokenizer):
    pools = defaultdict(lambda: defaultdict(list))
    encoded = {}
    for row in splits["train"]:
        level = re.fullmatch(r"Level ([1-5])", str(row["level"]))
        solution = row["solution"]
        match = re.search(r"\\boxed\{", solution)
        if not level or "[asy]" in row["problem"] or "[asy]" in solution or not boxed(solution):
            continue
        if solution.count(r"\boxed{") != 1 or not match or not solution[:match.start()].strip():
            continue
        prefix = tokenizer.encode(prompt(tokenizer, row["problem"]), add_special_tokens=False)
        answer = tokenizer.encode(solution + tokenizer.eos_token, add_special_tokens=False)
        if len(prefix) + len(answer) <= 1024:
            pools[row["type"]][int(level[1])].append((row["id"], len(answer)))
            encoded[row["id"]] = (prefix + answer, [-100] * len(prefix) + answer, row["type"])
    for levels in pools.values():
        for rows in levels.values():
            rows.sort(key=lambda x: (-x[1], x[0]))
    return pools, encoded


def evaluate(model, tokenizer, panel, dest, judge):
    dest.parent.mkdir(parents=True, exist_ok=True)
    prior = read_lines(dest) if dest.exists() else []
    if [r["id"] for r in prior] != [r[0] for r in panel[:len(prior)]]:
        raise RuntimeError(f"Evaluation IDs differ in {dest}")
    model.eval()
    with dest.open("ab") as stream, torch.inference_mode():
        if dest.stat().st_size:
            with dest.open("rb") as existing:
                existing.seek(-1, 2)
                if existing.read(1) != b"\n":
                    stream.write(b"\n")
        for item_id, subject, problem, gold in panel[len(prior):]:
            inp = tokenizer(prompt(tokenizer, problem), return_tensors="pt", add_special_tokens=False).to("cuda")
            ids = model.generate(**inp, max_new_tokens=CAP, do_sample=False,
                                 pad_token_id=tokenizer.eos_token_id, use_cache=True)
            new = ids[0, inp.input_ids.shape[1]:]
            output = tokenizer.decode(new, skip_special_tokens=True)
            pred = boxed(output)
            record = {"id": item_id, "subject": subject, "correct": judge.compare(gold, pred),
                      "prediction": pred, "reference": gold, "truncated": len(new) >= CAP,
                      "generated_tokens": len(new), "output": output}
            stream.write((json.dumps(record, ensure_ascii=False) + "\n").encode("utf-8"))
            stream.flush()
            prior.append(record)
            if len(prior) % 25 == 0:
                print(f"{dest.parent.name}/{dest.stem} {len(prior)}/{len(panel)}", flush=True)
    return prior


def metrics(rows):
    correct = sum(r["correct"] is True for r in rows)
    unresolved = sum(r["correct"] is None for r in rows)
    scored = len(rows) - unresolved
    return {"correct": correct, "total": len(rows), "unresolved": unresolved,
            "accuracy": correct / scored if scored else None,
            "truncation_rate": sum(r["truncated"] for r in rows) / len(rows)}


def by_subject(rows):
    return {s: metrics([r for r in rows if r["subject"] == s]) for s in sorted({r["subject"] for r in rows})}


def selection_weights(rows, subjects):
    scores = {}
    for subject in subjects:
        subset = [r for r in rows if r["subject"] == subject]
        correct = sum(r["correct"] is True for r in subset)
        wrong = 0
        for row in subset:
            if row["correct"] is False and not row["truncated"] and row["prediction"]:
                wrong += bool(parse("$" + row["prediction"] + "$", parsing_timeout=None,
                                    fallback_mode="no_fallback"))
        scores[subject] = (wrong + 1) ** 2 * (correct + 1)
    return {s: 0.25 / len(subjects) + 0.75 * v / sum(scores.values()) for s, v in scores.items()}


def train_stage(model, optimizer, pools, encoded, subjects, stage, seen, weights, drops):
    new_rng, replay_rng, order_rng = [random.Random(SEED + offset + stage) for offset in (100, 200, 300)]
    available = {s: {level: [item for item in items if item[0] not in seen]
                     for level, items in pools[s].items()} for s in subjects}
    new_ids = []
    for _ in range(70 if stage == 1 else 56):
        active = [s for s in subjects if any(available[s].values())]
        subject = new_rng.choices(active, [weights[s] for s in active])[0]
        levels = [level for level, items in available[subject].items() if items]
        level = new_rng.choices(levels, [len(available[subject][l]) * (l + 3) for l in levels])[0]
        items = available[subject][level]
        # Truncated geometric sampling, p(rank) proportional to 2**(-rank).
        rank = int(new_rng.expovariate(math.log(2)))
        while rank >= len(items):
            rank = int(new_rng.expovariate(math.log(2)))
        new_ids.append(items.pop(rank)[0])
    old_ids = []
    if stage != 1 and drops is None:
        old_ids = replay_rng.sample(seen, 14)
    elif stage != 1:
        historical = {s: [i for i in seen if encoded[i][2] == s] for s in subjects}
        for pool in historical.values():
            if pool:
                old_ids.append(pool.pop(replay_rng.randrange(len(pool))))
        while len(old_ids) < 14:
            active = [s for s in subjects if historical[s]]
            subject = replay_rng.choices(active, [drops[s] + 0.05 for s in active])[0]
            pool = historical[subject]
            old_ids.append(pool.pop(replay_rng.randrange(len(pool))))
    batch = new_ids + old_ids
    order_rng.shuffle(batch)
    model.train()
    optimizer.zero_grad(set_to_none=True)
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    losses = []
    for i, item in enumerate(batch):
        ids, labels, _ = encoded[item]
        x = torch.tensor([ids], device="cuda")
        y = torch.tensor([labels], device="cuda")
        loss = model(input_ids=x, labels=y, use_cache=False).loss
        losses.append(float(loss.detach()))
        (loss / min(8, len(batch) - (i // 8) * 8)).backward()
        if (i + 1) % 8 == 0 or i + 1 == len(batch):
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
    torch.cuda.synchronize()
    return {"stage": stage, "new_ids": new_ids, "replay_ids": old_ids, "ordered_ids": batch,
            "new_by_subject": dict(Counter(encoded[i][2] for i in new_ids)),
            "replay_by_subject": dict(Counter(encoded[i][2] for i in old_ids)),
            "selection_weights": weights, "dev_drops": drops,
            "tokens": sum(len(encoded[i][0]) for i in batch), "seconds": time.perf_counter() - start,
            "mean_loss": sum(losses) / len(losses),
            "peak_gib": torch.cuda.max_memory_allocated() / 1024**3}


def main():
    OUT.mkdir(exist_ok=True)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    splits = read_json(ROOT.parent / "V9_Core/data/processed/splits.json")
    subjects, dev, internal, math, gsm = load_panels(splits)
    tokenizer = AutoTokenizer.from_pretrained(PATH, local_files_only=True)
    pools, encoded = candidates(splits, tokenizer)
    design = {"seed": SEED, "stage_slots": [70] * 5, "replay_slots": [0, 14, 14, 14, 14],
              "lr": 1e-5, "generation_cap": CAP, "groups": {k: list(v) for k, v in GROUPS.items()},
              "dev_ids": [r[0] for r in dev], "internal_ids": [r[0] for r in internal],
              "math_ids": [r[0] for r in math], "gsm_ids": [r[0] for r in gsm],
              "eligible_by_subject_level": {s: {str(l): len(v) for l, v in levels.items()} for s, levels in pools.items()}}
    if design != read_json(ROOT / "design.json"):
        raise RuntimeError("Inputs differ from the original pilot design")
    design_path = OUT / "design.json"
    if design_path.exists() and read_json(design_path) != design:
        raise RuntimeError("Saved experiment design differs")
    write_json(design_path, design)
    base = AutoModelForCausalLM.from_pretrained(PATH, dtype=torch.bfloat16, local_files_only=True).to("cuda")
    model = get_peft_model(base, LoraConfig(r=8, lora_alpha=16, lora_dropout=0,
                           target_modules=["q_proj", "v_proj"], task_type="CAUSAL_LM"))
    model.enable_input_require_grads()
    model.gradient_checkpointing_enable()
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=1e-5)
    judge = Judge()

    def stage_run(tag, stage, seen, weights, drops):
        folder = OUT / tag
        folder.mkdir(exist_ok=True)
        checkpoint = folder / f"stage_{stage}.pt"
        if checkpoint.exists():
            state = torch.load(checkpoint, map_location="cpu", weights_only=True)
            set_peft_model_state_dict(model, state["adapter"])
            optimizer.load_state_dict(state["optimizer"])
            record = state["record"]
        else:
            torch.manual_seed(SEED + stage)
            torch.cuda.manual_seed_all(SEED + stage)
            record = train_stage(model, optimizer, pools, encoded, subjects, stage, seen, weights, drops)
            temporary = checkpoint.with_suffix(".tmp")
            torch.save({"adapter": get_peft_model_state_dict(model), "optimizer": optimizer.state_dict(),
                        "record": record}, temporary)
            temporary.replace(checkpoint)
        write_json(folder / f"stage_{stage}_training.json", record)
        print(f"{tag} stage {stage} ready", flush=True)
        return seen + record["new_ids"]

    try:
        initial = evaluate(model, tokenizer, dev, OUT / "shared/dev_0.jsonl", judge)
        initial_weights = selection_weights(initial, subjects)
        seen = stage_run("shared", 1, [], initial_weights, None)
        seen = stage_run("shared", 2, seen, initial_weights, None)
        anchor = evaluate(model, tokenizer, dev, OUT / "shared/dev_2.jsonl", judge)
        anchor_dev = by_subject(anchor)
        anchor_internal = by_subject(evaluate(model, tokenizer, internal, OUT / "shared/internal.jsonl", judge))
        summary = {}
        for tag, (dynamic, weighted) in GROUPS.items():
            state = torch.load(OUT / "shared/stage_2.pt", map_location="cpu", weights_only=True)
            set_peft_model_state_dict(model, state["adapter"])
            optimizer.load_state_dict(state["optimizer"])
            del state
            history = seen.copy()
            weights = selection_weights(anchor, subjects) if dynamic else initial_weights
            current = anchor_dev
            for stage in range(3, 6):
                drops = ({s: max(0, anchor_dev[s]["accuracy"] - current[s]["accuracy"]) for s in subjects}
                         if weighted else None)
                history = stage_run(tag, stage, history, weights, drops)
                if (weighted and stage < 5) or (dynamic and stage == 4):
                    probe = evaluate(model, tokenizer, dev, OUT / tag / f"dev_{stage}.jsonl", judge)
                    if weighted:
                        current = by_subject(probe)
                    if dynamic and stage == 4:
                        weights = selection_weights(probe, subjects)
            # Keep evaluation allocations low after training.
            optimizer.state.clear()
            torch.cuda.empty_cache()
            scores = {}
            for name, panel in (("math500", math), ("gsm8k300", gsm), ("internal", internal)):
                rows = evaluate(model, tokenizer, panel, OUT / tag / f"{name}.jsonl", judge)
                scores[name] = metrics(rows) | {"by_subject": by_subject(rows)}
                write_json(OUT / tag / f"{name}_metrics.json", scores[name])
            final = scores["internal"]["by_subject"]
            scores["internal_change_pp"] = {s: 100 * (final[s]["accuracy"] - anchor_internal[s]["accuracy"])
                                            for s in anchor_internal}
            scores["training_tokens"] = sum(read_json(OUT / (tag if i >= 3 else "shared") /
                                                      f"stage_{i}_training.json")["tokens"] for i in range(1, 6))
            summary[tag] = scores
            write_json(OUT / "summary.json", summary)
        for name in ("math500", "gsm8k300", "internal"):
            a, b, c, d = [summary[tag][name]["accuracy"] * 100 for tag in GROUPS]
            summary.setdefault("comparisons_pp", {})[name] = {
                "B-A": b-a, "C-A": c-a, "D-B": d-b, "D-C": d-c, "interaction": d-b-c+a}
        write_json(OUT / "summary.json", summary)
        (OUT / "status.txt").write_text("complete", encoding="utf-8")
    finally:
        judge.close()


if __name__ == "__main__":
    main()
