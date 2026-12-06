# Conclusion

This repository contains **two separately-scoped prototypes**. Their status is different,
and this document states plainly what each one does and does **not** demonstrate.

| | `ContextSign AI` (pose generation) | `SignLingo-AI-Mini` (pose retrieval) |
|---|---|---|
| Core task | Text → novel ASL pose sequence | Retrieve closest ASL pose clip |
| Real How2Sign training | ❌ none | ✅ InfoNCE ranker on 450 val clips |
| Trained checkpoints | ❌ none (random weights) | ✅ `models/ranker.pt` |
| Evaluation reported | ❌ synthetic smoke tests only | ✅ Recall@1/5/10, MRR, latency |
| ASL-quality / signer study | ❌ not done | ❌ pending (kit ready, no ratings) |
| Text-generation metric (BLEU) | ❌ not applicable | ❌ not applicable |

BLEU is not reported anywhere because neither system produces text to score against
reference text. Reporting a BLEU value here would be fabricated.

---

## What the evidence actually shows

### ContextSign AI (generation)
- The architecture (DistilBERT text encoder, pose context encoder, cross-attention fusion,
  CVAE, transformer decoder) is implemented as module code.
- Only synthetic smoke tests have been run. There is **no trained generator** and **no
  generated-pose evaluation**, so **no quality claim is possible**.

### SignLingo AI Mini (retrieval)
Real validation split, n = 450 (val n = 90):

| Protocol | Mode | Model | R@1 | R@5 | R@10 | MRR |
|---|---|---|---|---|---|---|
| full | text_only | baseline | 1.000 | 1.000 | 1.000 | 1.000 |
| full | text_only | trained | 1.000 | 1.000 | 1.000 | 1.000 |
| full | context_aware | baseline | 1.000 | 1.000 | 1.000 | 1.000 |
| full | context_aware | trained | 0.989 | 1.000 | 1.000 | 0.994 |
| ctx-only | context_aware | baseline | 0.044 | 0.256 | 0.422 | 0.159 |
| ctx-only | context_aware | trained | 0.044 | 0.256 | 0.300 | 0.147 |

- The near-perfect `full` scores are an artifact: the query caption is present in the
  index, so this is exact-caption lookup, not understanding.
- On the non-trivial `ctx-only` ablation the trained ranker does **not** beat the fixed
  weighted-cosine baseline (R@1 0.044 vs 0.044; MRR 0.147 vs 0.159).

---

## Supported vs. unsupported claims

**Supported**
- The SignLingo retrieval pipeline is implemented, reproducible, and tested (31 pytest
  tests pass, frontend builds, browser E2E passes).
- Real How2Sign 2D keypoints convert to `[T,274]` and are retrievable end-to-end.

**Not supported**
- That context-aware modeling improves generation or retrieval.
- That generated or retrieved ASL is correct, natural, or usable.
- Accessibility readiness of any kind.

---

## Final statement

The engineering contribution is real and reproducible for the retrieval prototype: a
working text-to-pose-retrieval pipeline with honest, openly reported metrics. The
scientific claim the project set out to test — that discourse context improves ASL pose
output — is **not demonstrated** by the current results: the generation system has no
trained model, and the retrieval ranker does not outperform a simple baseline on the
meaningful ablation. Human evaluation by qualified ASL signers remains outstanding. Any
future write-up should cite exactly this scope and no more.
