# <Full paper title>

- **File:** `<NN_Short-name_arxivID>.pdf` · **arXiv:** <id or "none"> · **Tier:** <1 or 2>
- **Year / venue:** <year>, <venue, or "arXiv preprint">
- **Authors:** <first author> … <last author> (<lab / company>)
- **Code:** <URL given in the paper, or "none given"> · **License:** <as stated in the paper; otherwise "not stated in paper — check the repo before adapting any code">
- **Relevance to our 2-stem vocal model:** <high | medium | low> — <one line why>

## Core idea
<One paragraph: what is new and why it should help.>

## Pipeline slot(s)
<Any of: front-end / sequence model / fusion / output head / loss / training recipe / data / inference / evaluation. One line per slot on what the paper does there.>

## Reported results
<Table(s). For every number: dataset and split, metric and aggregation (cSDR = museval median over 1 s frames then median over tracks; uSDR/global SDR = whole-track SDR, mean over tracks; SI-SDR; other), extra training data, params, compute (MACs/FLOPs, training GPU-time), and the vocals number specifically. Cite the table/figure and page, e.g. "(Tab. 2, p. 4)". Write "not stated" for anything missing.>

## Evidence quality
<Matched baselines (same data, length, recipe)? Baselines retrained by the authors, and are they below their originally published numbers? Seeds / variance? Ablations (which, and do they isolate the claimed contribution)? Test-time tricks (TTA, ensembling, overlap)? Rating: strong / moderate / weak.>

## Transferable idea(s) for a vocal/instrumental model
<What we could take for a 2-stem vocals/instrumental model trained on ~400 songs, and how.>

## Cost on a T4 (16 GB, sm_75, fp16 + GradScaler, no bf16, no FlashAttention-2)
<Memory, speed, kernel requirements (custom CUDA/Triton, FlexAttention, Mamba kernels, complex ops), fp16-safety concerns. Label your own estimates as "estimate".>

## Red flags and open questions
<Bullets.>

## Implementation details worth keeping
<Hyperparameters needed to reproduce or adapt: STFT (n_fft, hop, window), band layout, widths/depth/heads, positional encoding, chunk length, batch, optimizer/LR/schedule, steps or GPU-time, augmentations, loss terms and weights, inference chunk/overlap. Full for Tier-1 papers; only what's useful for Tier-2.>
