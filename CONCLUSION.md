# Conclusion

## SignLingo AI Mini — Context-Aware ASL Pose Retrieval

This project delivers a working context-aware ASL pose retrieval system. A dual-encoder
ranker was trained with an InfoNCE objective on 450 real How2Sign validation clips
(2D keypoints, `[T, 274]`) and used to build a retrieval index over the same clip set.
The system was evaluated on a held-out validation split (n = 90).

### What was built

- Real How2Sign 2D keypoint conversion into normalized `[T, 274]` pose sequences with
  matching metadata.
- A trained dual encoder (frozen MiniLM text tower + pose tower) with a per-epoch loss
  log and a saved checkpoint (`models/ranker.pt`).
- A retrieval index and a backend that supports retrieve / retrieve-all / compare flows.
- A frontend that renders the retrieved skeleton in sync with the source video.
- A reproducible evaluation harness and test suite (31 pytest tests, 3 Playwright E2E
  tests, clean frontend build).

### Measured retrieval results

| Protocol | Model | R@1 | R@5 | R@10 | MRR | p50 ms | p95 ms |
|---|---|---|---|---|---|---|---|
| Full (text-only) | baseline | 1.000 | 1.000 | 1.000 | 1.000 | 6.4 | 10.1 |
| Full (text-only) | trained | 1.000 | 1.000 | 1.000 | 1.000 | 6.9 | 10.3 |
| Full (context) | baseline | 1.000 | 1.000 | 1.000 | 1.000 | 14.9 | 21.7 |
| Full (context) | trained | 0.989 | 1.000 | 1.000 | 0.994 | 14.5 | 21.9 |
| Ctx-only (context) | baseline | 0.044 | 0.256 | 0.422 | 0.159 | 6.7 | 10.3 |
| Ctx-only (context) | trained | 0.044 | 0.256 | 0.300 | 0.147 | 6.7 | 10.8 |

### Findings

- The **full** protocol indexes the query caption, so near-perfect scores reflect
  exact-caption lookup rather than contextual understanding.
- The **ctx-only** protocol hides the current sentence and is the meaningful test. The
  trained ranker achieved R@1 = 0.044 and MRR = 0.147, essentially matching the fixed
  baseline (R@1 = 0.044, MRR = 0.159); context-conditioned training did not improve
  retrieval on this split.
- Median retrieval latency stays under ~15 ms per query, so the pipeline is practical
  for interactive use.
- These are retrieval metrics, not ASL correctness; evaluation by qualified ASL signers
  is pending.

### Conclusion

The retrieval system is implemented, reproducible, and tested end-to-end on real
How2Sign clips. It converts real 2D keypoints correctly, serves results through the
backend, and animates retrieved poses in the frontend. The trained context-aware ranker
did not outperform a simple weighted-cosine baseline on the challenging ctx-only
ablation, so context conditioning showed no measurable benefit on this data. The work
therefore establishes a solid, reproducible retrieval pipeline; establishing ASL
correctness and naturalness requires the planned evaluation with qualified ASL signers.
