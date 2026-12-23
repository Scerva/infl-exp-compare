"""Hawkish/dovish classifier trained on published human annotations.

Fine-tunes RoBERTa on the Fed sentences annotated by Shah, Paturi & Chava
(2023, "Trillion Dollar Words", CC BY-NC 4.0). Only the published training
split is used for fitting; the test split is kept for comparison with the
phrase dictionary. Needs the optional ``[nlp]`` dependencies.
"""
from __future__ import annotations

import gc
import io
from pathlib import Path

import numpy as np
import pandas as pd

from src.text.clean import normalize_text
from src.text.relevance import score_sentence
from src.text.sentence_split import split_sentences
from src.utils.cache import fetch
from src.utils.logging import get_logger

logger = get_logger(__name__)

DATA_URL = "https://huggingface.co/datasets/gtfintechlab/fomc_communication/resolve/main/{split}.csv"
BASE_MODEL = "roberta-base"
MODEL_DIR = Path(__file__).resolve().parents[2] / "models_cache" / "stance_roberta"
LABELS = ["DOVISH", "HAWKISH", "NEUTRAL"]  # index = label id in the published data
MAX_TOKENS = 128
FROZEN_LAYERS = 6  # of 12; the embeddings are frozen too, to save memory


def load_human_annotations(split: str) -> pd.DataFrame:
    """Published sentences with columns ``sentence`` and ``label`` (HAWKISH/DOVISH/NEUTRAL)."""
    raw = fetch(DATA_URL.format(split=split), cache_key=f"fomc_communication_{split}", subdir="annotations", ext="csv")
    df = pd.read_csv(io.BytesIO(raw.content))
    return pd.DataFrame({"sentence": df["sentence"], "label": df["label"].map(dict(enumerate(LABELS)))})


def _device() -> str:
    import torch

    return "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"


def _load_base(device: str, dtype: str):
    import torch
    from transformers import AutoModelForSequenceClassification

    return AutoModelForSequenceClassification.from_pretrained(BASE_MODEL, num_labels=3, dtype=getattr(torch, dtype)).to(device)


def _lower_layer_outputs(sentences: list[str], tokenizer, device: str, batch_size: int = 16) -> list:
    """Hidden states after the frozen layers, one half-precision array per sentence."""
    import torch

    model = _load_base(device, "float16").roberta.eval()
    model.encoder.layer = model.encoder.layer[:FROZEN_LAYERS]
    out = []
    with torch.inference_mode():
        for i in range(0, len(sentences), batch_size):
            batch = tokenizer(sentences[i : i + batch_size], truncation=True, max_length=MAX_TOKENS, padding=True, return_tensors="pt").to(device)
            hidden = model(**batch).last_hidden_state.cpu()
            out += [h[: int(n)].clone() for h, n in zip(hidden, batch["attention_mask"].sum(1))]
    return out


def train(epochs: int = 4, batch_size: int = 16, lr: float = 2e-5, seed: int = 0) -> None:
    """Fine-tune the upper layers.

    The frozen half runs once and is then unloaded, so training needs well
    under 1 GB.
    """
    import torch
    from transformers import AutoTokenizer, get_linear_schedule_with_warmup

    class PassThrough(torch.nn.Module):
        def forward(self, input_ids=None, token_type_ids=None, position_ids=None, inputs_embeds=None, **_):
            return inputs_embeds

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    data = load_human_annotations("train")
    y = torch.tensor(data["label"].map(LABELS.index).to_numpy())
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    device = _device()
    hidden = _lower_layer_outputs(data["sentence"].tolist(), tokenizer, device)
    gc.collect()
    if device == "mps":
        torch.mps.empty_cache()
    logger.info("encoded %d training sentences on %s", len(hidden), device)

    model = _load_base("cpu", "float32")
    model.roberta.encoder.layer = model.roberta.encoder.layer[FROZEN_LAYERS:]
    model.roberta.embeddings = PassThrough()
    model.to(device).train()
    steps = epochs * int(np.ceil(len(data) / batch_size))
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    schedule = get_linear_schedule_with_warmup(optimizer, steps // 10, steps)
    for epoch in range(epochs):
        total = 0.0
        order = rng.permutation(len(data))
        for i in range(0, len(order), batch_size):
            idx = order[i : i + batch_size]
            states = torch.nn.utils.rnn.pad_sequence([hidden[j] for j in idx], batch_first=True).float().to(device)
            lengths = torch.tensor([len(hidden[j]) for j in idx])
            mask = (torch.arange(states.shape[1])[None] < lengths[:, None]).long().to(device)
            loss = model(inputs_embeds=states, attention_mask=mask, labels=y[idx].to(device)).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            schedule.step()
            optimizer.zero_grad()
            total += loss.item() * len(idx)
        logger.info("epoch %d/%d: training loss %.3f", epoch + 1, epochs, total / len(data))

    # Put the trained half back on top of the frozen half.
    full = _load_base("cpu", "float16")
    full.classifier.load_state_dict(model.classifier.state_dict())
    for target, trained in zip(full.roberta.encoder.layer[FROZEN_LAYERS:], model.roberta.encoder.layer):
        target.load_state_dict(trained.state_dict())
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    full.save_pretrained(MODEL_DIR)
    tokenizer.save_pretrained(MODEL_DIR)


def predict(sentences: list[str], batch_size: int = 64) -> pd.DataFrame:
    """Class probabilities per sentence, plus ``stance`` = P(hawkish) - P(dovish)."""
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    device = _device()
    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
    dtype = torch.float32 if device == "cpu" else torch.float16
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR, dtype=dtype).to(device).eval()
    probs = np.zeros((len(sentences), 3))
    order = np.argsort([len(s) for s in sentences])  # similar lengths together, so little padding
    with torch.inference_mode():
        for n, i in enumerate(range(0, len(order), batch_size)):
            idx = order[i : i + batch_size]
            batch = tokenizer([sentences[j] for j in idx], truncation=True, max_length=MAX_TOKENS, padding=True, return_tensors="pt").to(device)
            probs[idx] = model(**batch).logits.float().softmax(-1).cpu().numpy()
            if n % 200 == 0:
                logger.info("scored %d/%d sentences", i, len(order))
    out = pd.DataFrame(probs, columns=[f"p_{label.lower()}" for label in LABELS])
    out["stance"] = out["p_hawkish"] - out["p_dovish"]
    out["label"] = np.array(LABELS)[probs.argmax(1)]
    return out


def document_tone(texts: pd.Series) -> pd.Series:
    """Mean stance of each document's policy-relevant sentences (0 if it has none)."""
    sentences = texts.fillna("").map(lambda t: [s for s in split_sentences(normalize_text(t)) if score_sentence(s).is_relevant])
    flat = sentences.explode().dropna()
    stance = pd.Series(predict(flat.tolist())["stance"].to_numpy(), index=flat.index)
    return stance.groupby(level=0).mean().reindex(texts.index).fillna(0.0)
