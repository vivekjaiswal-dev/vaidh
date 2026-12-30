"""Colab: Task 3 reranker. Cross-encoder fine-tuned on the hand-checked pairs, one-factor ablation, validation selection, freeze.

Design (all choices fixed BEFORE any public-evaluation number exists - public queries are never touched here):
  base model     : cross-encoder/ms-marco-MiniLM-L-6-v2 (pretrained relevance scorer, 22M params), fine-tuned end to end.
  objective      : pointwise binary cross-entropy on (question, passage) -> relevant / irrelevant (pos_weight for imbalance).
  ablation (ONE change, everything else fixed):
        with_hard_negatives    : train on relevant + hard negatives + easy negatives
        without_hard_negatives : same rows but the hard negatives are removed
  selection      : epochs 0..5 evaluated on the held-out validation FAMILIES (3 families / 5 questions); metric = MRR@5 averaged over
                   held-out questions (and Recall@5), mean of 3 seeds. Epoch 0 = zero-shot base model reference.
  freeze         : both configurations are retrained on ALL 78 checked pairs with their selected epoch count, exported to ONNX,
                   hashed into freeze_manifest.json. Public evaluation (scripts/eval_rerank_public.py, run locally) reads these files only.
Run:  python train/train_reranker.py [--smoke]
"""
import argparse
import json
import random
import time
from pathlib import Path

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ROOT, JsonlLog, device, export_onnx, sha256_file  # noqa: E402
import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

from vaidh.paths import ART, OUT, TRAIN_DATA

BASE = "cross-encoder/ms-marco-MiniLM-L-6-v2"
CONFIGS = {"with_hard_negatives": lambda r: True, "without_hard_negatives": lambda r: r["kind"] != "hard_negative"}
MAX_EPOCH, LR, BS, SEEDS, MAXLEN = 5, 2e-5, 8, (0, 1, 2), 384


def load_rows():
    return [json.loads(l) for l in open(TRAIN_DATA / "relevance_pairs.jsonl", encoding="utf-8") if l.strip()]


def scores(model, tok, rows, dev):
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(rows), 16):
            b = rows[i:i + 16]
            enc = tok([r["question"] for r in b], [r["passage"] for r in b], padding=True, truncation="only_second",
                      max_length=MAXLEN, return_tensors="pt").to(dev)
            out += model(**enc).logits.reshape(-1).float().cpu().tolist()
    return out


def val_metrics(model, tok, val_rows, dev):
    s = scores(model, tok, val_rows, dev)
    per_q, preds = {}, []
    for r, sc in zip(val_rows, s):
        per_q.setdefault(r["question_id"], []).append((sc, r))
    mrrs, recs = [], []
    for q, lst in per_q.items():
        lst.sort(key=lambda x: -x[0])
        top = lst[:5]
        n_pos = sum(1 for _, r in lst if r["label"] == 1)
        rr = next((1 / (i + 1) for i, (_, r) in enumerate(top) if r["label"] == 1), 0.0)
        rec = sum(1 for _, r in top if r["label"] == 1) / n_pos
        mrrs.append(rr); recs.append(rec)
        preds += [{"question_id": q, "pair_id": r["pair_id"], "label": r["label"], "score": sc, "rank": i + 1} for i, (sc, r) in enumerate(lst)]
    return float(np.mean(mrrs)), float(np.mean(recs)), preds


def fresh_model(seed, dev):
    torch.manual_seed(seed); random.seed(seed); np.random.seed(seed)
    m = AutoModelForSequenceClassification.from_pretrained(BASE, num_labels=1)
    return m.to(dev)


def train_epochs(rows, epochs, seed, dev, tok, on_epoch=None):
    """Trains for `epochs` epochs, calling on_epoch(model, epoch) after each. Returns the model."""
    model = fresh_model(seed, dev)
    n_pos = sum(r["label"] for r in rows); n_neg = len(rows) - n_pos
    lossf = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor(max(1.0, n_neg / max(1, n_pos)), device=dev))
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
    steps = epochs * ((len(rows) + BS - 1) // BS)
    sched = get_linear_schedule_with_warmup(opt, int(0.1 * steps), steps)
    rng = random.Random(seed)
    for ep in range(1, epochs + 1):
        model.train()
        order = list(range(len(rows))); rng.shuffle(order)
        tot = 0.0
        for i in range(0, len(order), BS):
            b = [rows[j] for j in order[i:i + BS]]
            enc = tok([r["question"] for r in b], [r["passage"] for r in b], padding=True, truncation="only_second",
                      max_length=MAXLEN, return_tensors="pt").to(dev)
            y = torch.tensor([float(r["label"]) for r in b], device=dev)
            loss = lossf(model(**enc).logits.reshape(-1), y)
            loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step(); opt.zero_grad()
            tot += loss.item() * len(b)
        if on_epoch:
            on_epoch(model, ep, tot / len(rows))
    return model


class Wrap(torch.nn.Module):
    def __init__(self, m):
        super().__init__(); self.m = m
    def forward(self, input_ids, attention_mask, token_type_ids):
        return self.m(input_ids=input_ids, attention_mask=attention_mask, token_type_ids=token_type_ids).logits


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--smoke", action="store_true"); a = ap.parse_args()
    dev = device()
    log = JsonlLog(OUT / "reranker_training_log.jsonl")
    tok = AutoTokenizer.from_pretrained(BASE)
    rows = load_rows()
    train_all, val = [r for r in rows if r["split"] == "train"], [r for r in rows if r["split"] == "val"]
    assert not ({r["case_family_id"] for r in train_all} & {r["case_family_id"] for r in val}), "family leak"
    max_ep, seeds = (1, (0,)) if a.smoke else (MAX_EPOCH, SEEDS)
    log(event="start", base=BASE, device=str(dev), n_train=len(train_all), n_val=len(val), val_questions=sorted({r["question_id"] for r in val}),
        lr=LR, batch=BS, seeds=list(seeds), max_epoch=max_ep)

    # zero-shot reference (epoch 0)
    m0 = fresh_model(0, dev)
    z_mrr, z_rec, z_pred = val_metrics(m0, tok, val, dev)
    log(event="val", config="zero_shot_base", epoch=0, mrr5=z_mrr, recall5=z_rec)
    del m0

    grid, preds_by = {}, {}
    for cname, keep in CONFIGS.items():
        tr = [r for r in train_all if keep(r)]
        per_epoch = {e: [] for e in range(1, max_ep + 1)}
        for seed in seeds:
            def cb(model, ep, loss, cname=cname, seed=seed):
                mrr, rec, preds = val_metrics(model, tok, val, dev)
                per_epoch[ep].append((mrr, rec))
                preds_by[(cname, ep, seed)] = preds
                log(event="val", config=cname, seed=seed, epoch=ep, train_loss=loss, mrr5=mrr, recall5=rec, n_train_rows=len(tr))
            train_epochs(tr, max_ep, seed, dev, tok, cb)
        grid[cname] = {e: (float(np.mean([x[0] for x in v])), float(np.mean([x[1] for x in v]))) for e, v in per_epoch.items()}

    best = {}
    for cname, g in grid.items():
        e_star = max(g, key=lambda e: (round(g[e][0], 6), -e))     # best mean val MRR@5, ties -> fewer epochs
        best[cname] = {"epochs": e_star, "val_mrr5": g[e_star][0], "val_recall5": g[e_star][1]}
    preferred = max(best, key=lambda c: (best[c]["val_mrr5"], c == "with_hard_negatives"))
    log(event="selection", zero_shot={"mrr5": z_mrr, "recall5": z_rec}, grid={c: {str(e): v for e, v in g.items()} for c, g in grid.items()},
        best=best, preferred=preferred, rule="highest mean validation MRR@5 over 3 seeds; tie -> fewer epochs / with_hard_negatives")
    (OUT / "reranker_val_predictions.json").write_text(json.dumps(
        {f"{c}|epoch{e}|seed{s}": p for (c, e, s), p in preds_by.items() if e == best[c]["epochs"]}, indent=1))

    # retrain both on ALL labelled pairs (train + validation) with the selected epochs, export, freeze
    manifest = {"base": BASE, "preferred_by_validation": preferred, "validation": best, "zero_shot_val": {"mrr5": z_mrr, "recall5": z_rec},
                "trained_on": "all 78 checked pairs (train + validation) after selection", "frozen_at": time.strftime("%Y-%m-%d %H:%M:%S"), "models": {}}
    for cname, keep in CONFIGS.items():
        rows_all = [r for r in rows if keep(r)]
        model = train_epochs(rows_all, best[cname]["epochs"], 0, dev, tok)
        out = ART / "reranker" / cname
        probe = [r for r in rows[:4]]; model.eval()      # dropout off, otherwise the reference logits are noisy
        with torch.no_grad():
            enc = tok([r["question"] for r in probe], [r["passage"] for r in probe], padding=True, truncation="only_second", max_length=MAXLEN, return_tensors="pt").to(dev)
            ref = model(**enc).logits.float().cpu().numpy()
        meta = export_onnx(Wrap(model), tok, out, ("input_ids", "attention_mask", "token_type_ids"), "logits", example_pair=True,
                           extra_meta={"config": cname, "epochs": best[cname]["epochs"], "n_rows": len(rows_all), "base": BASE})
        from vaidh.onnx_models import OnnxTextModel
        got = OnnxTextModel(out / "model.onnx", out / "tokenizer.json", MAXLEN).run([r["question"] for r in probe], [r["passage"] for r in probe])
        diff = float(np.abs(got - ref).max()); assert diff < 1e-3, diff
        manifest["models"][cname] = {"onnx_sha256": meta["onnx_sha256"], "epochs": best[cname]["epochs"], "rows": len(rows_all), "onnx_vs_torch_max_abs_diff": diff}
        log(event="frozen", config=cname, **manifest["models"][cname])
    (ART / "reranker" / "freeze_manifest.json").write_text(json.dumps(manifest, indent=1))
    print("DONE. Copy artifacts/reranker/ and outputs/reranker_* back to the laptop.")


if __name__ == "__main__":
    main()
