"""Model 3: fine-tuned BERT (Hugging Face Transformers + PyTorch).

Imported only when BERT is used, so the rest of the project works without PyTorch installed.
The training loop is the same as Section 5 of the notebook.
"""
import time

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                          DataCollatorWithPadding, get_linear_schedule_with_warmup)

from .config import CLASS_NAMES, NUM_CLASSES, SEED

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MAX_LEN = 128


class NewsDataset(Dataset):
    def __init__(self, tokenizer, texts, labels=None):
        self.enc = tokenizer(list(texts), truncation=True, max_length=MAX_LEN)
        self.labels = labels

    def __len__(self):
        return len(self.enc["input_ids"])

    def __getitem__(self, i):
        item = {k: v[i] for k, v in self.enc.items()}
        if self.labels is not None:
            item["labels"] = int(self.labels[i])
        return item


def load_bert(path):
    tokenizer = AutoTokenizer.from_pretrained(str(path))
    model = AutoModelForSequenceClassification.from_pretrained(str(path)).to(DEVICE)
    model.eval()
    return model, tokenizer


@torch.no_grad()
def bert_logits(model, tokenizer, texts, batch_size=64):
    model.eval()
    collator = DataCollatorWithPadding(tokenizer)
    loader = DataLoader(NewsDataset(tokenizer, texts), batch_size=batch_size, shuffle=False, collate_fn=collator)
    out = []
    for batch in loader:
        batch = {k: v.to(model.device) for k, v in batch.items()}
        with torch.autocast(device_type=model.device.type, dtype=torch.float16, enabled=model.device.type == "cuda"):
            out.append(model(**batch).logits.float().cpu().numpy())
    return np.concatenate(out) if out else np.zeros((0, NUM_CLASSES))


def train_bert(model_name, X_train, y_train, X_val, y_val, epochs=2, lr=2e-5, batch_size=32, seed=SEED, log=print):
    """Fine-tunes all BERT weights. Returns (model, tokenizer, history, training_seconds).
    The epoch with the best validation macro-F1 is kept."""
    from sklearn.metrics import accuracy_score, f1_score
    torch.manual_seed(seed)
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name, num_labels=NUM_CLASSES, id2label=dict(enumerate(CLASS_NAMES)),
        label2id={c: i for i, c in enumerate(CLASS_NAMES)}).to(DEVICE)
    g = torch.Generator()
    g.manual_seed(seed)
    loader = DataLoader(NewsDataset(tokenizer, X_train, y_train), batch_size=batch_size, shuffle=True,
                        collate_fn=DataCollatorWithPadding(tokenizer), generator=g)
    no_decay = ("bias", "LayerNorm.weight", "layer_norm.weight")
    groups = [{"params": [p for n, p in model.named_parameters() if not n.endswith(no_decay)], "weight_decay": 0.01},
              {"params": [p for n, p in model.named_parameters() if n.endswith(no_decay)], "weight_decay": 0.0}]
    optimizer = torch.optim.AdamW(groups, lr=lr)
    total = len(loader) * epochs
    scheduler = get_linear_schedule_with_warmup(optimizer, int(0.06 * total), total)
    scaler = torch.amp.GradScaler("cuda", enabled=DEVICE.type == "cuda")

    history = {"epoch": [], "train_loss": [], "val_accuracy": [], "val_macro_f1": []}
    best_f1, best_state, seconds = -1.0, None, 0.0
    for epoch in range(1, epochs + 1):
        model.train()
        t0, losses = time.perf_counter(), []
        for step, batch in enumerate(loader, 1):
            batch = {k: v.to(DEVICE) for k, v in batch.items()}
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=DEVICE.type, dtype=torch.float16, enabled=DEVICE.type == "cuda"):
                loss = model(**batch).loss
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            losses.append(loss.item())
            if step % 200 == 0:
                log(f"  epoch {epoch} step {step}/{len(loader)} loss {np.mean(losses[-200:]):.4f}")
        seconds += time.perf_counter() - t0
        pred = bert_logits(model, tokenizer, X_val).argmax(1)
        acc, f1 = accuracy_score(y_val, pred), f1_score(y_val, pred, average="macro")
        history["epoch"].append(epoch)
        history["train_loss"].append(float(np.mean(losses)))
        history["val_accuracy"].append(float(acc))
        history["val_macro_f1"].append(float(f1))
        log(f"  epoch {epoch}: val accuracy {acc:.4f}, val macro-F1 {f1:.4f}")
        if f1 > best_f1:
            best_f1 = f1
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    return model, tokenizer, history, seconds


def continue_training(model, tokenizer, texts, labels, epochs=1, lr=1e-5, batch_size=16, seed=SEED):
    """Fine-tunes an already fine-tuned BERT a little further (used for retraining with editor feedback).
    A small learning rate and one epoch keep it close to what it already knows."""
    torch.manual_seed(seed)
    g = torch.Generator()
    g.manual_seed(seed)
    loader = DataLoader(NewsDataset(tokenizer, texts, labels), batch_size=batch_size, shuffle=True,
                        collate_fn=DataCollatorWithPadding(tokenizer), generator=g)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    total = len(loader) * epochs
    scheduler = get_linear_schedule_with_warmup(optimizer, int(0.1 * total), total)
    model.train()
    for _ in range(epochs):
        for batch in loader:
            batch = {k: v.to(model.device) for k, v in batch.items()}
            optimizer.zero_grad(set_to_none=True)
            loss = model(**batch).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
    model.eval()
    return model
