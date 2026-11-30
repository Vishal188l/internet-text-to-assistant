"""Load the trained tiny model and complete "The sky is" 100 times.

Run from the AI assignment folder (with the .venv activated):
    python sky_completions.py
"""
import sys

import tiktoken
import torch

from model import load_checkpoint, generate

CHECKPOINT = "training_outputs/model_checkpoint.pt"
OUTPUT = "sky_completions.txt"
PROMPT = "The sky is"
N_COMPLETIONS = 100
NEW_TOKENS = 20
BASE_SEED = 0

enc = tiktoken.get_encoding("o200k_base")
model, id_to_token, token_to_id, ckpt = load_checkpoint(CHECKPOINT)

prompt_real = enc.encode(PROMPT)
missing = [t for t in prompt_real if t not in token_to_id]

with open(OUTPUT, "w", encoding="utf-8") as out:
    out.write(f'Prompt: "{PROMPT}"\n')
    out.write(f"o200k_base token IDs: {prompt_real}\n")
    out.write(f"Pieces: {[enc.decode([t]) for t in prompt_real]}\n\n")

    if missing:
        pieces = [repr(enc.decode([t])) for t in missing]
        msg = (f"FAILED: {len(missing)} of {len(prompt_real)} prompt tokens never appeared in the "
               f"training corpus, so they are not in the model's vocabulary: {', '.join(pieces)}\n"
               f"The model cannot read or produce tokens it never saw during training.\n")
        out.write(msg)
        print(msg)
        print(f"Saved this result to {OUTPUT}")
        sys.exit(1)

    prompt_compact = torch.tensor([[token_to_id[t] for t in prompt_real]], dtype=torch.long)
    for i in range(N_COMPLETIONS):
        gen = torch.Generator().manual_seed(BASE_SEED + i)
        result = generate(model, prompt_compact, NEW_TOKENS, gen)
        text = enc.decode([id_to_token[c] for c in result[0].tolist()])
        line = f"{i + 1:3d}: {text}"
        print(line)
        out.write(line + "\n")

print(f"\nSaved {N_COMPLETIONS} completions to {OUTPUT}")
