# From internet text to an AI assistant

Hands-on case for **AI in Business 2026** (SDU Business School), based on Andrej Karpathy's video
[Deep Dive into LLMs like ChatGPT](https://www.youtube.com/watch?v=7xTGNNLPyMI).

All results in this repository come from my own runs (30 November 2026).

## Repository contents

| Folder | Step | Files |
|---|---|---|
| `step1_training_data/` | 1. Training data | `fineweb_sample.json`, `fineweb_corpus.txt` |
| `step2_text_representation/` | 2. Bits, bytes and tokens | `fineweb_bits.txt`, `fineweb_bytes.txt`, `fineweb_tokens.txt` |
| `step3_train_small_model/` | 3. Train a small model | `train.py`, `model.py`, `requirements.txt`, `sky_completions.py`, `corpus_completions.py`, `training_outputs/`, `sky_completions.txt`, `corpus_completions.txt` |
| `step4_base_vs_assistant/` | 4. Base model and assistant | `step4_outputs.txt` |
| `step5_supervised_finetuning/` | 5. Supervised fine-tuning data | `conversations.json`, `oasst_sample.json` |
| `step6_hallucinations_thinking_tools/` | 6. Hallucinations, thinking and tools | `step6_outputs.txt` |
| `step7_local_model/` | 7. Run a model locally | `local_model.png` |

## Key findings

### 1. Training data
- 10 FineWeb documents joined into one text: about 22,000 characters.
- The "knowledge" is messy internet text: a soap-opera forum post, a blog rant, cancer news headlines,
  a supermarket trade article, a restaurant health inspection and a login page.

### 2. Text representation
- First sentence (66 characters) = 66 bytes, shown as 8-bit binary and as decimal numbers (0–255).
- GPT-4o tokenizer (o200k_base): the corpus is **4,731 tokens**, about 4–5 characters per token.
- Rare words are split into pieces (e.g. `STEFANO` → `STE` + `FANO`), which explains why models
  struggle with spelling and letter counting.
- In chat mode Tiktokenizer adds special tokens (`<|im_start|>`, `<|im_sep|>`, `<|im_end|>`) that mark
  conversation turns. I used plain `o200k_base` to tokenize the raw corpus.

### 3. Training a small model
- Tiny randomly initialised transformer, trained for about 60 seconds on my MacBook Air CPU.
- **1,905 updates; loss fell from 7.654 to 0.053** (see `training_outputs/loss_plot.png`).
- Samples went from random tokens to near-verbatim copies of the corpus: the model **memorised**
  4,700 tokens rather than learning general language.
- `"The sky is …"` **failed**: the token `" sky"` never appears in the corpus, so it is not in the
  model's vocabulary. A model can only use what was in its training data.
- Corpus sentence `"I wont use it again."`, beginning `"I wont use"`: **17 of 100** completions
  reproduced it exactly. The rest jumped to other documents at the word "use"
  (e.g. "use suitable utensils such as deli tissue…"), a small-scale form of hallucination.

### 4. Base model vs assistant (SmolLM2-135M vs SmolLM2-135M-Instruct, CPU)
- **Base model, "What is 2+2?"**: 0 of 3 answered. It continued the text as a worksheet, a blog post
  ("one plus one equals three") and wrong maths ("2 + 2 = -4").
- **Instruct model**: 2 of 3 said "4", but with leftovers from internet text ("1 Like"), one wrong
  answer ("4,000") and not stopping at the end of its turn (it invented the user's next messages).
- **Paris landmarks**: the base model wrote blog-style lists with invented places ("Place d'Arc-de-Cley"),
  repetition, Versailles listed as being in Paris, and false facts ("over 1 billion people").
- **Few-shot prompting**: giving the base model a short Human/Assistant example conversation made it
  answer "Why is the sky blue?" correctly and concisely. The assistant behaviour came from the prompt alone.
- **Knowledge cutoff**: 2020 Economics Nobel, answered wrong with an invented professor quote
  (actual: Paul Milgrom and Robert Wilson). 2026, answered with invented content
  (actual: Robert E. Hall and Michael Woodford). The model was trained before 2026.

### 5. Supervised fine-tuning data
- 3 English question/answer pairs from OpenAssistant (oasst1), using the top-ranked human answer:
  monopsony in economics, SEO, and contrastive learning.
- Even human-written training data contains errors: the monopsony answer cites a paper that is
  about executive pay, not monopsony.

### 6. Hallucinations, thinking and tools
- **Obscure article** (*Nonlabens dokdonensis*, Wikipedia), Claude Opus 5.5:
  - Without the article: 5/5 correct, but with extra details I could not verify from the source.
  - With the article (fetched via web tool): 5/5 correct, every answer cited, extra details dropped,
    and it said explicitly what the article does *not* state.
- **"Who created you?"**: "Anthropic … Claude Opus 5.5". Correct according to Anthropic's model documentation.
- **Retailer profit** (correct answer **€930.46**, verified with executed Python):

  | Model | Prompt | Answer |
  |---|---|---|
  | Claude Opus 5.5 (Low thinking) | Final answer only | €930.46 ✅ |
  | Claude Opus 5.5 (Low thinking) | Show calculation | €930.46 ✅ |
  | Claude Haiku 5.5 (Low thinking) | Final answer only | €894.74 ❌ |
  | Claude Haiku 5.5 (Low thinking) | Show calculation | €894.74 ❌ |

  Haiku's shown calculation reveals the error: 1,247 × 0.83 = 1,034.01 (correct: 1,035.01).
  Showing the calculation did not prevent the error, but it made it findable. Both models showed a
  short thinking step even on the lowest setting.
- **9.11 vs 9.9, r's in "strawberry", every third character of "Ubiquitous"**: correct both
  without and with executed code (9.9, 3, "Uqts"). With code, the answers are calculated, not predicted.

### 7. Running a model locally
- Llama 3.2 1B Instruct (GGUF, Q8_0, 1.32 GB) downloaded to my Mac with LM Studio Bionic and run locally.
- Pelican joke: a working pun ("fowl temper") followed by a wrong fact (a pelican has a "fish-like body").
