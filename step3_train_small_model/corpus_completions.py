"""Pick a short sentence that appears exactly in fineweb_corpus.txt, use its first few words
as the beginning, and let the trained tiny model complete it 100 times.

Run from the AI assignment folder (with the .venv activated):
    python corpus_completions.py
"""
import re
import sys

import tiktoken
import torch

from model import load_checkpoint, generate

CORPUS_FILE = "fineweb_corpus.txt"
CHECKPOINT = "training_outputs/model_checkpoint.pt"
OUTPUT = "corpus_completions.txt"
BEGIN_WORDS = 3            # how many words of the sentence to use as the beginning
MIN_WORDS, MAX_WORDS = 5, 15
COMMON_OPENINGS = ("The", "It", "This", "I", "We", "A", "In", "If", "There")
N_COMPLETIONS = 100
NEW_TOKENS = 20
BASE_SEED = 0

enc = tiktoken.get_encoding("o200k_base")
model, id_to_token, token_to_id, ckpt = load_checkpoint(CHECKPOINT)

with open(CORPUS_FILE, "r", encoding="utf-8") as f:
    corpus = f.read()

# 1. Split the corpus into sentences and keep short ones.
sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", corpus)]
candidates = [s for s in sentences
              if MIN_WORDS <= len(s.split()) <= MAX_WORDS and s[:1].isupper()]

# 2. Prefer sentences with a common opening word, then shorter sentences.
candidates.sort(key=lambda s: (s.split()[0] not in COMMON_OPENINGS, len(s.split())))

# 3. Take the first sentence whose beginning uses only tokens the model knows.
chosen = beginning = None
rejected = []
for s in candidates:
    begin = " ".join(s.split()[:BEGIN_WORDS])
    ids = enc.encode(begin)
    if all(t in token_to_id for t in ids):
        chosen, beginning, begin_ids = s, begin, ids
        break
    rejected.append(begin)

if chosen is None:
    print("No suitable sentence found: every candidate beginning had unknown tokens.")
    sys.exit(1)

assert chosen in corpus, "chosen sentence must appear exactly in the corpus"
expected_rest = chosen[len(beginning):]

print(f'Chosen sentence: "{chosen}"')
print(f'Beginning:       "{beginning}"')
if rejected:
    print(f"(Skipped {len(rejected)} candidate(s) whose beginning had unknown tokens.)")
print()

prompt = torch.tensor([[token_to_id[t] for t in begin_ids]], dtype=torch.long)
outputs = []
for i in range(N_COMPLETIONS):
    gen = torch.Generator().manual_seed(BASE_SEED + i)
    result = generate(model, prompt, NEW_TOKENS, gen)
    text = enc.decode([id_to_token[c] for c in result[0].tolist()])
    outputs.append(text)
    print(f"{i + 1:3d}: {text}")

# How many completions reproduce the original sentence word for word?
exact = sum(1 for t in outputs if t.startswith(chosen))

with open(OUTPUT, "w", encoding="utf-8") as out:
    out.write(f'Chosen sentence (appears exactly in {CORPUS_FILE}):\n"{chosen}"\n\n')
    out.write(f'Sentence beginning given to the model:\n"{beginning}"\n')
    out.write(f"Token IDs (o200k_base): {begin_ids}\n\n")
    out.write(f"Completions that reproduce the full original sentence: {exact} of {N_COMPLETIONS}\n\n")
    out.write(f"{N_COMPLETIONS} completions ({NEW_TOKENS} new tokens each, seeds {BASE_SEED}-{BASE_SEED + N_COMPLETIONS - 1}):\n")
    for i, t in enumerate(outputs, 1):
        out.write(f"{i:3d}: {t}\n")

print(f"\n{exact} of {N_COMPLETIONS} completions reproduce the original sentence exactly.")
print(f"Saved to {OUTPUT}")
