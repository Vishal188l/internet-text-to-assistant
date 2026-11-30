"""Tiny causal transformer (GPT-style) shared by the training and sampling scripts."""
import torch
import torch.nn as nn
import torch.nn.functional as F


class Block(nn.Module):
    def __init__(self, n_embd, n_head, block_size):
        super().__init__()
        self.ln1 = nn.LayerNorm(n_embd)
        self.attn = nn.MultiheadAttention(n_embd, n_head, batch_first=True)
        self.ln2 = nn.LayerNorm(n_embd)
        self.mlp = nn.Sequential(
            nn.Linear(n_embd, 4 * n_embd),
            nn.GELU(),
            nn.Linear(4 * n_embd, n_embd),
        )
        # True = "may not look here": each token can only see itself and earlier tokens.
        mask = torch.triu(torch.ones(block_size, block_size, dtype=torch.bool), diagonal=1)
        self.register_buffer("mask", mask, persistent=False)

    def forward(self, x):
        T = x.size(1)
        h = self.ln1(x)
        a, _ = self.attn(h, h, h, attn_mask=self.mask[:T, :T], need_weights=False)
        x = x + a
        x = x + self.mlp(self.ln2(x))
        return x


class TinyGPT(nn.Module):
    def __init__(self, vocab_size, block_size=64, n_embd=96, n_head=4, n_layer=3):
        super().__init__()
        self.config = dict(vocab_size=vocab_size, block_size=block_size,
                           n_embd=n_embd, n_head=n_head, n_layer=n_layer)
        self.block_size = block_size
        self.tok_emb = nn.Embedding(vocab_size, n_embd)
        self.pos_emb = nn.Embedding(block_size, n_embd)
        self.blocks = nn.ModuleList([Block(n_embd, n_head, block_size) for _ in range(n_layer)])
        self.ln_f = nn.LayerNorm(n_embd)
        self.head = nn.Linear(n_embd, vocab_size)

    def forward(self, idx, targets=None):
        B, T = idx.shape
        pos = torch.arange(T, device=idx.device)
        x = self.tok_emb(idx) + self.pos_emb(pos)
        for block in self.blocks:
            x = block(x)
        logits = self.head(self.ln_f(x))
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
        return logits, loss


@torch.no_grad()
def generate(model, idx, max_new_tokens, generator, temperature=1.0, on_token=None):
    """Sample one token at a time. on_token(compact_id) is called as each token appears."""
    was_training = model.training
    model.eval()
    for _ in range(max_new_tokens):
        cond = idx[:, -model.block_size:]
        logits, _ = model(cond)
        probs = F.softmax(logits[:, -1, :] / temperature, dim=-1)
        nxt = torch.multinomial(probs, num_samples=1, generator=generator)
        idx = torch.cat([idx, nxt], dim=1)
        if on_token is not None:
            on_token(nxt.item())
    if was_training:
        model.train()
    return idx


def load_checkpoint(path):
    """Returns (model, id_to_token, token_to_id, checkpoint_dict)."""
    ckpt = torch.load(path, map_location="cpu")
    model = TinyGPT(**ckpt["config"])
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    id_to_token = ckpt["id_to_token"]
    token_to_id = {t: i for i, t in enumerate(id_to_token)}
    return model, id_to_token, token_to_id, ckpt
