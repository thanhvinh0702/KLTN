"""Train a Sentinel probe on synthetic-hcc with the paper's procedure (arXiv 2505.23277, Appendix A).

Qwen2.5-0.5B-Instruct stays frozen. Only a logistic regression over its 336 last-token attention
features is fitted, so there are no epochs: liblinear runs until convergence.

  1. Keep training questions the proxy gets wrong without the state and right with it.
  2. Shuffle the sentences of each kept state; a sentence is positive if it holds required evidence.
  3. Class-balanced L2 logistic regression (liblinear, at most 2,000 iterations); five-fold
     cross-validation picks C from {0.01, 0.1, 1, 10, 100} by AUC.

Differences from the paper: the proxy explains its answers, so an answer counts when it starts with the
gold option (exact match keeps only 3 of 400 cases). Records are also split at newlines, because most synthetic states have no
sentence punctuation, and both cases of a pair stay in the same fold. Two extra probes are fitted for
comparison, both on every training case: one with liblinear and one with 7 epochs of mini-batch AdamW.

Run:  .venv/bin/modal run notebooks/modal_train_sentinel.py
"""
import json
from pathlib import Path
from uuid import uuid4

import modal

ROOT = Path(__file__).resolve().parents[1]
WORK = Path("/workspace/kltn")
STORAGE = "/storage"
SEED = 20261227
GATEWAY_FILES = (
    "models/settings.py", "service/compress/sentinel.py",
    "service/compress/sentence_budget.py", "service/compress/sentinel_probe.json",
)

app = modal.App("kltn-sentinel-probe")
volume = modal.Volume.from_name("kltn-hidcc-training")
image = modal.Image.debian_slim(python_version="3.12").pip_install(
    "torch==2.11.0", "transformers==5.27.0", "tokenizers==0.23.3", "huggingface-hub==2.7.0",
    "tiktoken==0.14.0", "scikit-learn", "numpy",
).env({"HF_HOME": f"{STORAGE}/huggingface-qwen"})
if modal.is_local():
    image = image.add_local_dir(ROOT / "data/synthetic-hcc", str(WORK / "data/synthetic-hcc"))
    for name in GATEWAY_FILES:  # the gateway's own code computes features, so training matches serving
        image = image.add_local_file(ROOT / "decision_gateway" / name, str(WORK / "decision_gateway" / name))


@app.function(image=image, gpu="A100", cpu=4, memory=16384, volumes={STORAGE: volume}, timeout=30 * 60)
def train(run_name: str, epochs: int, limit: int = 0) -> dict:
    import random
    import re
    import string
    import sys
    import time

    import numpy as np
    import torch
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import average_precision_score, f1_score, roc_auc_score
    from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold
    from transformers import AutoModelForCausalLM

    sys.path.insert(0, str(WORK))
    from decision_gateway.service.compress import sentinel

    out = Path(STORAGE) / "runs" / run_name
    out.mkdir(parents=True, exist_ok=True)
    rows = lambda name: [json.loads(line) for line in open(WORK / "data/synthetic-hcc" / name)]
    cases = {c["case_id"]: c for c in rows("cases.jsonl")}
    oracle = {o["case_id"]: o for o in rows("oracle_masks.jsonl")}
    units = {u["case_id"]: u["units"] for u in rows("source_units.jsonl")}
    pairs = rows("pairs.jsonl")
    split = {name: [i for i, c in cases.items() if c["split"] == name] for name in ("train", "validation", "test")}
    if limit:
        split = {name: ids[:limit] for name, ids in split.items()}
    question = lambda i: cases[i]["specification"]["question"].strip()

    started = time.time()
    compressor = sentinel.SentinelCompressor(device="cuda")
    public = dict(weights=compressor._weights.clone(), bias=compressor._bias)
    boundary = sentinel.SENTENCE_BOUNDARY

    # 1. Retrieval-dependent examples, judged by the proxy's own greedy answers.
    tokenizer = compressor._tokenizer
    generator = AutoModelForCausalLM.from_pretrained(
        sentinel.MODEL_ID, revision=sentinel.MODEL_REVISION, dtype=torch.float16
    ).eval().cuda()
    normalize = lambda text: " ".join(re.sub(
        r"\b(a|an|the)\b", " ", "".join(ch for ch in text.lower() if ch not in string.punctuation)).split())

    @torch.inference_mode()
    def answers(prompts: list[str]) -> list[str]:
        encoded = [tokenizer.encode(p, add_special_tokens=False) for p in prompts]
        result = [""] * len(prompts)
        order = sorted(range(len(prompts)), key=lambda k: len(encoded[k]))
        for start in range(0, len(order), 16):
            batch = order[start:start + 16]
            width = max(len(encoded[k]) for k in batch)
            ids = torch.full((len(batch), width), tokenizer.pad_token_id)
            mask = torch.zeros_like(ids)
            for row, k in enumerate(batch):
                ids[row, width - len(encoded[k]):] = torch.tensor(encoded[k])
                mask[row, width - len(encoded[k]):] = 1
            generated = generator.generate(
                input_ids=ids.cuda(), attention_mask=mask.cuda(), max_new_tokens=16,
                do_sample=False, repetition_penalty=1.0, pad_token_id=tokenizer.pad_token_id,
            )
            for row, k in enumerate(batch):
                text = tokenizer.decode(generated[row, width:], skip_special_tokens=True).strip()
                result[k] = text.split("\n")[0]
        return result

    train_ids = split["train"]
    with_state = answers([
        f"Given the following information: {cases[i]['state']}\nAnswer the following question based on the given "
        f"information with one or few words: {question(i)}\nAnswer:" for i in train_ids])
    closed_book = answers([
        f"Answer the following question with one or few words: {question(i)}\nAnswer:" for i in train_ids])
    starts_with = lambda text, gold: any((normalize(text) + ' ').startswith(option + ' ') for option in gold)
    selection = []
    for i, context_answer, closed_answer in zip(train_ids, with_state, closed_book, strict=True):
        gold = {normalize(o["text"]) for o in cases[i]["specification"]["options"]
                if o["id"] in cases[i]["correct_option_ids"]}
        selection.append(dict(case_id=i, gold=sorted(gold), with_state=context_answer, closed_book=closed_answer,
                              context_correct=starts_with(context_answer, gold),
                              exact_match=normalize(context_answer) in gold,
                              closed_correct=starts_with(closed_answer, gold)))
    kept = [s["case_id"] for s in selection if s["context_correct"] and not s["closed_correct"]]
    print(f"RES selection: with state correct {sum(s['context_correct'] for s in selection)}, closed-book correct "
          f"{sum(s['closed_correct'] for s in selection)}, kept {len(kept)} of {len(train_ids)}", flush=True)
    del generator
    torch.cuda.empty_cache()

    # 2. Sentence features and labels.
    def sentences(state: str) -> list[tuple[int, int]]:
        spans, cursor = [], 0
        for part in boundary.split(state):
            if part := part.strip():
                start = state.index(part, cursor)
                cursor = start + len(part)
                spans.append((start, cursor))
        return spans

    @torch.inference_mode()
    def features(texts: list[str], query: str) -> np.ndarray:
        """Per-sentence attention shares, computed as in SentinelCompressor._score."""
        encoded = [compressor._encode(" " + text) for text in texts]
        suffix = [*compressor._question_prefix, *compressor._encode(" " + query)[:256], *compressor._answer_prefix]
        context = [token for ids in encoded for token in ids]
        begin = len(compressor._prefix)
        assert begin + len(context) + len(suffix) <= compressor._window_tokens
        captured: list = []
        token = sentinel._active_probe.set((begin, begin + len(context), captured))
        try:
            compressor._model(
                input_ids=torch.tensor([[*compressor._prefix, *context, *suffix]], device="cuda"), use_cache=False)
        finally:
            sentinel._active_probe.reset(token)
        attention = torch.cat(captured)
        ends = torch.tensor([len(ids) for ids in encoded], device="cuda").cumsum(0)
        totals = torch.cat((attention.new_zeros((len(attention), 1)), attention.cumsum(-1)), -1)
        starts = torch.cat((ends.new_zeros(1), ends[:-1]))
        return (totals[:, ends] - totals[:, starts]).T.cpu().numpy()

    data = {}
    for name, ids in split.items():
        for i in ids:
            state = cases[i]["state"]
            spans = sentences(state)
            if name == "train":  # the paper shuffles training sentences against positional shortcuts
                random.Random(f"{SEED}:{i}").shuffle(spans)
            label = np.array([any(a < k["end"] and b > k["start"] for k in oracle[i]["keep_spans"]) for a, b in spans])
            data[i] = dict(spans=spans, y=label.astype(int), x=features([state[a:b] for a, b in spans], question(i)))
    check = split["test"][0]
    texts = [cases[check]["state"][a:b] for a, b in data[check]["spans"]]
    context, spans = [], []
    for text in texts:
        ids = compressor._encode(" " + text)
        spans.append((len(context), len(context) + len(ids)))
        context += ids
    served = compressor._score(context, spans, [*compressor._question_prefix,
                                                *compressor._encode(" " + question(check)), *compressor._answer_prefix])
    expected = 1 / (1 + np.exp(-(data[check]["x"] @ public["weights"].cpu().numpy() + public["bias"])))
    parity = float(np.abs(np.array(served) - expected).max())
    print(f"RES feature parity with gateway: max score difference {parity:.1e}", flush=True)
    assert parity < 1e-4
    print(f"RES features ready after {time.time() - started:.0f}s", flush=True)

    # 3. Probes.
    stack = lambda ids: (np.concatenate([data[i]["x"] for i in ids]), np.concatenate([data[i]["y"] for i in ids]),
                         np.concatenate([[cases[i]["pair_id"]] * len(data[i]["y"]) for i in ids]))

    def fit(ids: list[str]) -> dict:
        x, y, groups = stack(ids)
        search = GridSearchCV(
            LogisticRegression(solver="liblinear", class_weight="balanced", max_iter=2000, random_state=SEED),
            {"C": [0.01, 0.1, 1, 10, 100]}, scoring="roc_auc", n_jobs=4,
            cv=StratifiedGroupKFold(5, shuffle=True, random_state=SEED))
        search.fit(x, y, groups=groups)
        best = search.best_estimator_
        return dict(weights=best.coef_[0], bias=float(best.intercept_[0]), info=dict(
            cases=len(ids), sentences=len(y), positives=int(y.sum()), C=search.best_params_["C"],
            cv_auc=dict(zip(map(str, (0.01, 0.1, 1, 10, 100)), search.cv_results_["mean_test_score"].tolist())),
            iterations=int(np.max(best.n_iter_))))

    def fit_epochs(ids: list[str]) -> dict:
        torch.manual_seed(SEED)
        x, y, _ = stack(ids)
        scale = x.std(0) + 1e-8
        inputs = torch.tensor(x / scale, dtype=torch.float32)
        target = torch.tensor(y, dtype=torch.float32)
        balance = torch.where(target > 0, len(y) / (2 * target.sum()), len(y) / (2 * (1 - target).sum()))
        layer = torch.nn.Linear(x.shape[1], 1)
        torch.nn.init.zeros_(layer.weight)
        torch.nn.init.zeros_(layer.bias)
        optimizer = torch.optim.AdamW(layer.parameters(), lr=1e-2, weight_decay=0.01)
        history = []
        for epoch in range(1, epochs + 1):
            total = 0.0
            for batch in torch.randperm(len(y)).split(256):
                loss = torch.nn.functional.binary_cross_entropy_with_logits(
                    layer(inputs[batch]).squeeze(-1), target[batch], weight=balance[batch])
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                total += float(loss) * len(batch)
            probe = dict(weights=layer.weight.detach().numpy()[0] / scale, bias=float(layer.bias.detach()))
            history.append(dict(epoch=epoch, loss=total / len(y), validation=evaluate(probe, "validation")["sentence_ap"]))
        return dict(**probe, info=dict(cases=len(ids), epochs=epochs, history=history))

    # 4. Evaluation on unshuffled states.
    def evaluate(probe: dict, name: str) -> dict:
        logits = {i: data[i]["x"] @ np.asarray(probe["weights"]) + probe["bias"] for i in split[name]}
        y = np.concatenate([data[i]["y"] for i in split[name]])
        z = np.concatenate([logits[i] for i in split[name]])
        token_z, token_y, unit_score = [], [], {}
        for i in split[name]:
            mask = oracle[i]["token_mask"]
            for u in units[i]:
                k = next(k for k, (a, b) in enumerate(data[i]["spans"]) if a < u["end"] and b > u["start"])
                unit_score[i, u["id"]] = logits[i][k]
                token_z += [logits[i][k]] * (u["token_end"] - u["token_start"])
                token_y += mask[u["token_start"]:u["token_end"]]
        flips = []
        for p in pairs:
            a, b = p["pair_id"] + "_a", p["pair_id"] + "_b"
            if a not in logits or b not in logits:
                continue
            in_keep = {c: {k["id"] for k in oracle[c]["keep_spans"]} for c in (a, b)}
            for u in set(p["target_span_ids"]) & set(p["expected_keep_change"]):
                direction = (u in in_keep[b]) - (u in in_keep[a])
                if direction:
                    flips.append(((unit_score[b, u] - unit_score[a, u]) * direction, p["pattern"]))
        by_pattern = {}
        for change, pattern in flips:
            entry = by_pattern.setdefault(pattern, [0, 0])
            entry[0] += bool(change > 0)
            entry[1] += 1
        return dict(sentence_auc=float(roc_auc_score(y, z)), sentence_ap=float(average_precision_score(y, z)),
                    token_ap=float(average_precision_score(token_y, token_z)),
                    token_f1=float(f1_score(token_y, np.array(token_z) >= 0)),
                    cf_right=sum(bool(c > 0) for c, _ in flips), cf_spans=len(flips), cf_by_pattern=by_pattern)

    def compress(probe: dict, ratio: float) -> dict:
        """Evidence records surviving verbatim in the gateway compressor's own output."""
        compressor._weights = torch.as_tensor(np.asarray(torch.as_tensor(probe["weights"]).cpu()), dtype=torch.float32).cuda()
        compressor._bias = probe["bias"]
        found = total = complete = empty = 0
        for i in split["test"]:
            text = compressor.compress(cases[i]["state"], ratio, questions={"d": {"instructions": question(i)}})
            hits = [cases[i]["state"][k["start"]:k["end"]].strip() in text for k in oracle[i]["keep_spans"]]
            found, total, complete, empty = found + sum(hits), total + len(hits), complete + all(hits), empty + (not text)
        return dict(evidence=found, total=total, complete_cases=complete, empty_outputs=empty)

    public_cpu = dict(weights=public["weights"].cpu().numpy(), bias=public["bias"])
    probes = {"public": dict(**public_cpu, info={})}
    if len({cases[i]["pair_id"] for i in kept}) >= 5:
        probes["paper"] = fit(kept)
    probes["all_cases"] = fit(train_ids)
    probes[f"{epochs}epochs"] = fit_epochs(train_ids)
    report = dict(model=sentinel.MODEL_ID, revision=sentinel.MODEL_REVISION, seed=SEED, selected=len(kept),
                  train_cases=len(train_ids), feature_parity=parity, probes={})
    for name, probe in probes.items():
        result = dict(info=probe["info"], validation=evaluate(probe, "validation"), test=evaluate(probe, "test"),
                      compress={str(r): compress(probe, r) for r in (0.9, 0.8)})
        report["probes"][name] = result
        if name != "public":
            (out / f"probe_{name}.json").write_text(json.dumps(dict(
                source=f"synthetic-hcc/{run_name}", base_model=sentinel.MODEL_ID, base_revision=sentinel.MODEL_REVISION,
                sentence_boundary=boundary.pattern, intercept=float(probe["bias"]),
                coefficients=[float(w) for w in probe["weights"]])))
        print("RES", name, json.dumps(result), flush=True)
    report["seconds"] = time.time() - started
    (out / "metrics.json").write_text(json.dumps(report, indent=1))
    (out / "selection.json").write_text(json.dumps(selection, indent=1))
    volume.commit()
    return report


@app.local_entrypoint()
def main(epochs: int = 7, limit: int = 0):
    name = f"sentinel-{'smoke-' if limit else ''}synthetic-hcc-{uuid4().hex[:8]}"
    print("RUN", name)
    train.remote(name, epochs, limit)
