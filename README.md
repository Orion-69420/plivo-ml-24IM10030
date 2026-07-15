# Plivo 2,000-Step LLM Speedrun — submission

Train a GPT-style LM from scratch under hard caps and minimize **bits-per-byte (bpb)**
on held-out text (lower is better).

**Result: dev bpb 2.3718 → 1.6870** (−28.9%) on `data/dev_eval.txt`, within every cap.

| Cap | Limit | This submission |
|---|---|---|
| Optimizer steps | ≤ 2,000 | 2,000 |
| Parameters | ≤ 2,000,000 | 1,585,600 |
| Training data | `train_corpus.txt` only | ✅ (tokenizer trained on it too) |
| Stack | pure PyTorch + numpy + stdlib, CPU | ✅ |

## Layout

```
data/                     provided corpus (unmodified)
  train_corpus.txt        7.3 MB, mixed English + Hindi — the ONLY training data
  dev_eval.txt            held-out text for local scoring
starter/                  the submission folder
  ckpt.pt                 final checkpoint (records step count)
  tokenizer.json          trained byte-level BPE merges (vocab 1024)
  tokenizer.py            BPE tokenizer + trainer (lossless, byte fallback)
  model.py                config-driven GPT (optional RoPE/RMSNorm/SwiGLU)
  train.py                trainer; asserts both hard caps every run
  evaluate.py             official scorer (interface unmodified)
  verify.py               guardrail: param cap, step cap, tokenizer round-trip
  RUNLOG.md               one entry per training run (hypothesis → result → conclusion)
  NOTES.md                best config, in ≤10 sentences
  SUMMARY.html            architecture + full optimization history
  toks/                   BPE tokenizers at vocab 512 / 1024 / 2048 (sweep)
  wave*.sh, run_exp.sh    experiment harness used to run the sweeps
```

## Reproduce

```bash
cd starter
python evaluate.py --checkpoint ckpt.pt --text_file ../data/dev_eval.txt
# -> {"bpb": 1.687, "n_params": 1585600, "steps": 2000, ...}

python verify.py --checkpoint ckpt.pt          # asserts caps + lossless round-trip

# retrain the champion from scratch (2000 steps, CPU)
python train.py --data ../data/train_corpus.txt --out ckpt.pt \
  --optimizer adamw --schedule cosine --lr 4e-3 --min_lr 1e-4 --warmup 100 \
  --wd 0.1 --clip 1.0 --batch 48 --block_size 128
```

## What moved the number

| Change | dev bpb |
|---|---|
| Baseline (raw-byte tokenizer, Adam const 3e-4, batch 8) | 2.3718 |
| + byte-level BPE, vocab 1024 (Devanagari-aware pre-tokenizer) | 2.1324 |
| + AdamW, warmup → cosine, grad clip, peak lr 2e-3 | 2.0564 |
| + batch 8 → 32 | 1.7439 |
| + batch 48, lr 3e-3 | 1.6926 |
| + lr 4e-3 | **1.6870** |

Rejected (made bpb worse under the 2000-step budget): weight tying, a 5th layer,
small-std scaled init. See `starter/RUNLOG.md` for the reasoning on each.

The data under `data/` is Plivo's provided assignment corpus, included unmodified
for reproducibility.
