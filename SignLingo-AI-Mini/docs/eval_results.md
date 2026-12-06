# SignLingo AI Mini — Retrieval Evaluation

- Samples: 450 (val n=90)
- Index: `models/retrieval_index.pkl`
- Ranker: `models/ranker.pt`

| Protocol | Mode | Model | R@1 | R@5 | R@10 | MRR | p50 ms | p95 ms |
|---|---|---|---|---|---|---|---|---|
| full | text_only | baseline | 1.000 | 1.000 | 1.000 | 1.000 | 6.3 | 9.7 |
| full | text_only | trained | 1.000 | 1.000 | 1.000 | 1.000 | 6.8 | 9.4 |
| full | context_aware | baseline | 1.000 | 1.000 | 1.000 | 1.000 | 14.2 | 22.1 |
| full | context_aware | trained | 0.989 | 1.000 | 1.000 | 0.994 | 14.1 | 22.5 |
| ctx-only | context_aware | baseline | 0.044 | 0.256 | 0.422 | 0.159 | 6.5 | 10.3 |
| ctx-only | context_aware | trained | 0.044 | 0.256 | 0.300 | 0.147 | 6.9 | 10.7 |

`full` includes the query caption in the index (exact-caption retrieval is near-trivial). `ctx-only` hides the current sentence, so it measures whether context + previous pose carry signal. These are retrieval metrics, not ASL correctness; human signer evaluation is pending.

## Conclusion

- `full` R@1 = 1.000 for both models is an artifact of exact-caption lookup, not evidence of model quality.
- On the meaningful `ctx-only` ablation both systems are near-chance and the trained ranker does **not** beat the baseline.
- Supported claim: the retrieval pipeline is implemented, reproducible and tested. Unsupported claim: that context-aware training improves retrieval. No BLEU/text metric applies because the system outputs poses, not text; ASL correctness awaits signer evaluation.
