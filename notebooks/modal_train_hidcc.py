"""Run the current HiDCC training notebook on Modal and persist its artifacts."""
import json
import os
from pathlib import Path
from uuid import uuid4

import modal

ROOT = Path(__file__).resolve().parents[1]
REMOTE_ROOT = Path("/workspace/kltn")
DATA_NAME = os.environ.get("HIDCC_MODAL_DATA", "synthetic-hcc")
if Path(DATA_NAME).name != DATA_NAME or DATA_NAME in {"", ".", ".."}:
    raise ValueError("HIDCC_MODAL_DATA must be a dataset directory name under data/")
DATA = ROOT / "data" / DATA_NAME
NOTEBOOK_NAME = "hidcc_v2_training.ipynb"
GLOBAL_NOTEBOOK_NAME = "hidcc_v2_global_score_training.ipynb"
VOLUME_NAME = "kltn-hidcc-training"
STORAGE = Path("/storage")
CACHE = STORAGE / "huggingface"
volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)
app = modal.App("kltn-hidcc-training")

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(
        "torch==2.11.0",
        "transformers==5.27.0",
        "tokenizers==0.23.3",
        "huggingface-hub==2.7.0",
        "tqdm==4.70.1",
    )
    .add_local_file(ROOT / "notebooks" / NOTEBOOK_NAME, str(REMOTE_ROOT / "notebooks" / NOTEBOOK_NAME))
    .add_local_file(ROOT / "notebooks" / GLOBAL_NOTEBOOK_NAME, str(REMOTE_ROOT / "notebooks" / GLOBAL_NOTEBOOK_NAME))
    .add_local_dir(DATA, str(REMOTE_ROOT / "data" / DATA_NAME))
)


@app.function(image=image, cpu=2, memory=4096, volumes={str(STORAGE): volume}, timeout=20 * 60)
def prepare_backbone(dataset_name: str) -> str:
    """Cache the pinned base model before allocating a GPU."""
    import hashlib
    from huggingface_hub import snapshot_download

    manifest = json.loads((REMOTE_ROOT / "data" / dataset_name / "manifest.json").read_text())
    metadata = manifest["tokenizer"]
    checkpoint = Path(snapshot_download(
        repo_id=metadata["model"],
        revision=metadata["revision"],
        cache_dir=str(CACHE),
        allow_patterns=["config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json",
                        "special_tokens_map.json", "vocab.txt"],
    ))
    assert (checkpoint / "model.safetensors").is_file()
    assert hashlib.sha256((checkpoint / "tokenizer.json").read_bytes()).hexdigest() == metadata["sha256"]
    volume.commit()
    return str(checkpoint)


def execute_notebook(dataset_name: str, checkpoint: str, run_name: str, epochs: int,
                     local_batch_size: int, state_slots: int, *, global_score: bool = False, stop_before_training: bool = False):
    """Execute notebook cells, optionally stopping before its normal optimizer."""
    import sys
    import types
    import torch

    assert torch.cuda.is_available(), "The Modal worker must have a GPU."
    print(torch.cuda.get_device_name(0), flush=True)
    volume.reload()
    os.chdir(REMOTE_ROOT)
    os.environ.update(
        HIDCC_DATA_DIR=str(REMOTE_ROOT / "data" / dataset_name),
        HCC_ENCODER_PATH=checkpoint,
        HIDCC_RUN_DIR=str(STORAGE / "runs" / run_name),
        HIDCC_EPOCHS=str(epochs),
        HIDCC_LOCAL_BATCH_SIZE=str(local_batch_size),
        HIDCC_STATE_SLOTS=str(state_slots),
        HIDCC_CPU_OPTIMIZER_OFFLOAD="0",
        HIDCC_FP32="1",
        HIDCC_GRADIENT_BALANCE="0" if stop_before_training else "1",
    )
    notebook_path = REMOTE_ROOT / "notebooks" / (GLOBAL_NOTEBOOK_NAME if global_score else NOTEBOOK_NAME)
    notebook = json.loads(notebook_path.read_text())
    namespace = types.ModuleType("hidcc_notebook")
    namespace.__file__ = str(notebook_path)
    namespace.commit_training_artifacts = volume.commit
    sys.modules[namespace.__name__] = namespace

    for index, cell in enumerate(notebook["cells"]):
        if cell["cell_type"] != "code":
            continue
        source = "".join(cell["source"])
        if stop_before_training and "def build_optimizer(" in source:
            break
        print(f"Running notebook cell {index}", flush=True)
        exec(compile(source, f"{notebook_path}:cell-{index}", "exec"), namespace.__dict__)
    return namespace


@app.function(
    image=image,
    gpu="A100",
    cpu=4,
    memory=16384,
    volumes={str(STORAGE): volume},
    timeout=2 * 60 * 60,
)
def train(dataset_name: str, checkpoint: str, run_name: str, epochs: int, local_batch_size: int, state_slots: int, global_score: bool = False) -> str:
    namespace = execute_notebook(dataset_name, checkpoint, run_name, epochs, local_batch_size, state_slots, global_score=global_score)
    volume.commit()
    return str(Path(namespace.RUN_DIR).relative_to(STORAGE))


@app.function(
    image=image,
    gpu="A100",
    cpu=4,
    memory=16384,
    volumes={str(STORAGE): volume},
    timeout=10 * 60,
)
def overfit_counterfactual(dataset_name: str, checkpoint: str, run_name: str,
                           local_batch_size: int, steps: int, state_slots: int, global_score: bool = False) -> str:
    """Test whether the full model can memorize a small collection of changed spans."""
    import random
    import torch
    from torch.nn import functional as F

    scope = execute_notebook(dataset_name, checkpoint, run_name, 3, local_batch_size, state_slots,
                             global_score=global_score, stop_before_training=True)
    model, cfg = scope.model, scope.cfg
    # Keep gradients enabled and disable dropout for the memorization test.
    model.eval()
    patterns = {}
    for pair in scope.pairs:
        if pair["split"] != "train" or pair["pattern"] == "irrelevant_perturbation":
            continue
        if not pair["min_chunk_distance"] and pair["pattern"] != "specification_switch":
            continue
        unit = (pair["pair_id"] + "_a", pair["pair_id"] + "_b")
        spans = scope.counterfactual_targets[unit]
        if not spans:
            continue
        size = sum(len(scope.documents[i]["labels"]) + scope.documents[i]["row"]["lengths"]["specification_tokens"]
                   for i in unit)
        patterns.setdefault(pair["pattern"], []).append((size, unit, spans))
    selected = [(pattern, *min(options, key=lambda x: x[0])[1:]) for pattern, options in sorted(patterns.items())]
    if len(selected) != 6:
        raise ValueError(f"Expected six counterfactual patterns, got {len(selected)}")
    print("Selected pairs:", [(pattern, unit, len(spans)) for pattern, unit, spans in selected], flush=True)

    optimizer = torch.optim.AdamW([
        {"params": model.encoder.parameters(), "lr": cfg.encoder_learning_rate},
        {"params": model.hierarchy.parameters(), "lr": cfg.learning_rate},
    ], weight_decay=cfg.weight_decay, foreach=False)
    rng = random.Random(cfg.seed)
    history = []
    order = []

    def changes_for(unit, spans):
        scorer = model.counterfactual_logits if global_score else model
        scores = [scope.relevance_logits(scorer(scope.documents[i])) for i in unit]
        return scope.signed_changes(scores[0], scores[1], spans)

    @torch.no_grad()
    def measure(step: int):
        by_pattern = {}
        all_changes = []
        for pattern, unit, spans in selected:
            changes = changes_for(unit, spans)
            all_changes.extend(changes.cpu().tolist())
            by_pattern[pattern] = changes.cpu().tolist()
        values = torch.tensor(all_changes)
        metrics = {
            "step": step,
            "hinge_loss": float(F.relu(cfg.counterfactual_margin - values).mean()),
            "mean_signed_delta": float(values.mean()),
            "direction_accuracy": float((values > 0).float().mean()),
            "margin_satisfaction": float((values >= cfg.counterfactual_margin).float().mean()),
            "patterns": by_pattern,
        }
        history.append(metrics)
        report = {
            "purpose": "counterfactual-only memorization on training pairs",
            "dataset": dataset_name,
            "global_score": global_score,
            "pairs": [{"pattern": pattern, "case_ids": unit, "changed_spans": len(spans)}
                      for pattern, unit, spans in selected],
            "config": scope.asdict(cfg),
            "history": history,
        }
        (scope.RUN_DIR / "overfit_metrics.json").write_text(json.dumps(report, indent=2) + "\n")
        volume.commit()
        print(f"Overfit step {step}/{steps}: loss={metrics['hinge_loss']:.6f}, "
              f"delta={metrics['mean_signed_delta']:.6g}, "
              f"direction={metrics['direction_accuracy']:.1%}, "
              f"margin={metrics['margin_satisfaction']:.1%}", flush=True)
        return metrics

    measure(0)
    for step in range(1, steps + 1):
        if not order:
            order = selected.copy()
            rng.shuffle(order)
        _, unit, spans = order.pop()
        optimizer.zero_grad(set_to_none=True)
        changes = changes_for(unit, spans)
        loss = F.relu(cfg.counterfactual_margin - changes).mean()
        if not torch.isfinite(loss):
            raise RuntimeError(f"Non-finite counterfactual loss on {unit}")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip, error_if_nonfinite=True)
        optimizer.step()
        del changes, loss
        if step % 12 == 0 or step == steps:
            result = measure(step)
            if result["margin_satisfaction"] == 1.0:
                break

    optimizer.zero_grad(set_to_none=True)
    return str(Path(scope.RUN_DIR).relative_to(STORAGE))


@app.local_entrypoint()
def main(epochs: int = 3, local_batch_size: int = 8, overfit: bool = False, overfit_steps: int = 120, state_slots: int = 16, global_score: bool = False):
    if epochs < 1 or local_batch_size < 1 or state_slots < 1:
        raise ValueError("epochs, local_batch_size and state_slots must be positive")
    if not 1 <= overfit_steps <= 120:
        raise ValueError("overfit_steps must be between 1 and 120")
    checkpoint = prepare_backbone.remote(DATA_NAME)
    variant = "global-score-" if global_score else ""
    if overfit:
        run_name = f"hidcc-cf-overfit-{variant}ks{state_slots}-{DATA_NAME}-{uuid4().hex[:8]}"
        remote_run = overfit_counterfactual.remote(DATA_NAME, checkpoint, run_name, local_batch_size, overfit_steps, state_slots, global_score)
    else:
        run_name = f"hidcc-v2-{variant}counterfactual-balanced-fp32-ks{state_slots}-{DATA_NAME}-{epochs}epochs-{uuid4().hex[:8]}"
        remote_run = train.remote(DATA_NAME, checkpoint, run_name, epochs, local_batch_size, state_slots, global_score)
    print(f"Saved to volume {VOLUME_NAME}: /{remote_run}")
    print(f"Download: modal volume get {VOLUME_NAME} /{remote_run} runs/{run_name}")
