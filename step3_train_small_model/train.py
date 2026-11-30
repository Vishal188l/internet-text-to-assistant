"""Train a tiny next-token-prediction transformer on fineweb_corpus.txt for about 60 seconds on CPU.

Run from the folder that contains fineweb_corpus.txt and fineweb_tokens.txt:
    python train.py
Optional: python train.py --seconds 90
"""
import argparse
import csv
import os
import re
import sys
import time

import tiktoken
import torch

from model import TinyGPT, generate

# ---------------- settings ----------------
CORPUS_FILE = "fineweb_corpus.txt"
TOKENS_FILE = "fineweb_tokens.txt"
OUT_DIR = "training_outputs"
PROMPT_TEXT = "If you have set yourself"   # the same short sentence beginning every time
SAMPLE_SEED = 42                           # the same random seed every time we sample
SAMPLE_TOKENS = 25                         # tokens generated per sample
INIT_SEED = 1337                           # seed for the random starting weights
BLOCK_SIZE = 64                            # context length (tokens the model can see)
BATCH_SIZE = 32
LEARNING_RATE = 2e-3
SAMPLE_EVERY = 20                          # generate a sample every 20 updates

parser = argparse.ArgumentParser()
parser.add_argument("--seconds", type=float, default=60.0, help="training time budget")
args = parser.parse_args()

os.makedirs(OUT_DIR, exist_ok=True)
log_file = open(os.path.join(OUT_DIR, "training_log.txt"), "w", encoding="utf-8")
samples_file = open(os.path.join(OUT_DIR, "generated_samples.txt"), "w", encoding="utf-8")


def log(text="", end="\n"):
    """Print to the terminal immediately and copy into training_log.txt."""
    print(text, end=end, flush=True)
    log_file.write(text + end)
    log_file.flush()


# ---------------- 1. tokenizer and validation ----------------
enc = tiktoken.get_encoding("o200k_base")   # GPT-4o's tokenizer

with open(CORPUS_FILE, "r", encoding="utf-8") as f:
    corpus = f.read()
corpus_ids = enc.encode(corpus, disallowed_special=())

with open(TOKENS_FILE, "r", encoding="utf-8") as f:
    file_ids = [int(x) for x in re.findall(r"\d+", f.read())]

log(f"Corpus characters:            {len(corpus):,}")
log(f"Tokens from o200k_base:       {len(corpus_ids):,}")
log(f"Tokens in {TOKENS_FILE}: {len(file_ids):,}")

if file_ids == corpus_ids:
    log("Validation: token IDs in the file MATCH the corpus exactly.")
    token_ids = file_ids
else:
    first_diff = next((i for i, (a, b) in enumerate(zip(file_ids, corpus_ids)) if a != b),
                      min(len(file_ids), len(corpus_ids)))
    log(f"Validation: token IDs do NOT match (first difference at position {first_diff}).")
    log("Regenerating token IDs from the corpus and using those instead.")
    token_ids = corpus_ids
    regen_path = os.path.join(OUT_DIR, "fineweb_tokens_regenerated.txt")
    with open(regen_path, "w", encoding="utf-8") as f:
        f.write(", ".join(str(t) for t in token_ids))
    log(f"Saved regenerated IDs to {regen_path}")

# ---------------- 2. compact vocabulary ----------------
id_to_token = sorted(set(token_ids))                  # compact id -> real o200k_base id
token_to_id = {t: i for i, t in enumerate(id_to_token)}
data = torch.tensor([token_to_id[t] for t in token_ids], dtype=torch.long)
vocab_size = len(id_to_token)
log(f"Compact vocabulary: {vocab_size:,} distinct tokens (out of ~200,000 in o200k_base)")

# ---------------- 3. prompt for samples ----------------
prompt_real = enc.encode(PROMPT_TEXT)
if not all(t in token_to_id for t in prompt_real):
    prompt_real = token_ids[:5]
    log("Prompt contained unseen tokens; using the first 5 corpus tokens instead.")
prompt_text = enc.decode(prompt_real)
prompt_compact = torch.tensor([[token_to_id[t] for t in prompt_real]], dtype=torch.long)
log(f'Sample prompt: "{prompt_text}"  (seed {SAMPLE_SEED})')

# ---------------- 4. model ----------------
torch.manual_seed(INIT_SEED)
model = TinyGPT(vocab_size, block_size=BLOCK_SIZE)
n_params = sum(p.numel() for p in model.parameters())
log(f"Model: tiny causal transformer with {n_params:,} parameters, randomly initialised")
optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)


def get_batch():
    starts = torch.randint(0, len(data) - BLOCK_SIZE - 1, (BATCH_SIZE,))
    x = torch.stack([data[s:s + BLOCK_SIZE] for s in starts])
    y = torch.stack([data[s + 1:s + BLOCK_SIZE + 1] for s in starts])
    return x, y


def sample(label):
    """Generate from the same prompt and seed, streaming tokens as they appear."""
    gen = torch.Generator().manual_seed(SAMPLE_SEED)
    pieces = []

    def show(compact_id):
        piece = enc.decode([id_to_token[compact_id]])
        pieces.append(piece)
        log(piece, end="")

    log(f"\n--- sample {label} ---")
    log(prompt_text, end="")
    generate(model, prompt_compact, SAMPLE_TOKENS, gen, on_token=show)
    log("\n")
    samples_file.write(f"=== {label} ===\n{prompt_text}{''.join(pieces)}\n\n")
    samples_file.flush()


# ---------------- 5. training ----------------
sample("before training (step 0)")

csv_path = os.path.join(OUT_DIR, "training_log.csv")
csv_file = open(csv_path, "w", newline="", encoding="utf-8")
writer = csv.writer(csv_file)
writer.writerow(["step", "loss", "elapsed_seconds", "tokens_per_second"])

log(f"Training for about {args.seconds:.0f} seconds on CPU...")
log("step | loss | elapsed time | tokens/second")
steps, losses = [], []
tokens_seen = 0
train_time = 0.0
step = 0
start = time.time()
while time.time() - start < args.seconds:
    t0 = time.time()
    x, y = get_batch()
    _, loss = model(x, y)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()
    train_time += time.time() - t0
    step += 1
    tokens_seen += x.numel()

    elapsed = time.time() - start
    tps = tokens_seen / train_time if train_time > 0 else 0.0
    steps.append(step)
    losses.append(loss.item())
    writer.writerow([step, f"{loss.item():.4f}", f"{elapsed:.2f}", f"{tps:.0f}"])
    log(f"{step:5d} | {loss.item():.4f} | {elapsed:6.1f}s | {tps:9,.0f} tok/s")

    if step % SAMPLE_EVERY == 0:
        sample(f"step {step} (loss {loss.item():.3f})")

csv_file.close()
sample(f"end of training (step {step}, loss {losses[-1]:.3f})")

# ---------------- 6. save results ----------------
ckpt_path = os.path.join(OUT_DIR, "model_checkpoint.pt")
torch.save({
    "model_state": model.state_dict(),
    "config": model.config,
    "id_to_token": id_to_token,
    "tokenizer": "o200k_base",
    "prompt": prompt_text,
    "sample_seed": SAMPLE_SEED,
    "steps": step,
    "final_loss": losses[-1],
}, ckpt_path)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.figure(figsize=(8, 4.5))
plt.plot(steps, losses, linewidth=1)
plt.xlabel("Training step (update)")
plt.ylabel("Loss (cross-entropy)")
plt.title("Tiny transformer trained on 10 FineWeb documents")
plt.grid(alpha=0.3)
plt.tight_layout()
plot_path = os.path.join(OUT_DIR, "loss_plot.png")
plt.savefig(plot_path, dpi=150)

log(f"Done: {step} updates in {time.time() - start:.1f}s. "
    f"Loss went from {losses[0]:.3f} to {losses[-1]:.3f}.")
log(f"Saved in '{OUT_DIR}/': training_log.txt, training_log.csv, loss_plot.png, "
    f"generated_samples.txt, model_checkpoint.pt")
log_file.close()
samples_file.close()
