# Task1/CyberAI Integration Plan

## Objective

Use the already-trained Task1 Siamese detector as the primary model while adopting the most valuable CyberAI infrastructure. The first deliverable must reproduce the existing Task1 result without retraining the neural network.

The migration target is:

```text
Task1 preprocessing + SiamCenterNet + Task1 decoder
        -> CyberAI-compatible candidates
        -> official evaluator and submission writer
        -> optional classical branch
        -> optional candidate scorer
```

The CyberAI ConvNeXt-V2 model is out of scope for the first migration. Its checkpoint format and architecture are incompatible with the trained Task1 checkpoint.

## Non-negotiable constraints

- Do not change the trained model architecture.
- Do not change Task1 preprocessing before reproducing the baseline.
- Do not train a new neural detector.
- Keep all coordinates in template-image pixel space.
- Use the official global F1 evaluator for every comparison.
- Do not train a scorer on predictions from images used to train the detector.
- Do not add a new branch to the final submission unless it improves grouped validation F1.

## Phase 0: Freeze and inventory the working baseline

1. Preserve the trained checkpoint outside Git and record:
   - checkpoint SHA-256;
   - Python, PyTorch, timm, NumPy, OpenCV versions;
   - model constructor arguments;
   - checkpoint epoch and validation metric;
   - preprocessing and decoder parameters.
2. Confirm the checkpoint loads with the exact `src/pmdm/model.py` implementation.
3. Record the existing baseline from the archived OOF candidates:
   - TP, FP, FN;
   - precision, recall, F1;
   - score threshold;
   - number of validation pairs.
4. Treat this result as the regression gate for every migration step.

**Exit condition:** the original Task1 pipeline and checkpoint are reproducible, or the migration is paused until the missing checkpoint/runtime information is restored.

## Phase 1: Port CyberAI’s contracts and evaluator

Port or adapt the following concepts into `task1-repo`:

- validated pair metadata and image dimensions from CyberAI `data.py`;
- strict submission schema;
- one-to-one IoU matching at 0.5;
- global TP/FP/FN accumulation;
- deterministic submission writing;
- rejection of missing test pairs, duplicate boxes, invalid coordinates, and non-integer coordinates.

Recommended files:

```text
src/pmdm/competition_data.py
src/pmdm/official_metric.py
src/pmdm/submission.py
tests/test_official_metric.py
tests/test_submission.py
```

The existing `src/pmdm/metric.py` can remain as an internal training utility, but the official evaluator should become the authority for final reports and submissions.

**Exit condition:** the migrated evaluator matches the existing Task1 metric on the archived OOF predictions and passes golden fixtures for IoU exactly equal to 0.5, one-to-one matching, global aggregation, and empty predictions.

## Phase 2: Add strict dataset validation and reproducible metadata

Add CyberAI-style validation before preprocessing:

- verify all 200 train and 100 test pairs exist;
- verify template/photo dimensions match;
- verify CSV paths identify the expected pair;
- reject malformed, inverted, out-of-bounds, or duplicate boxes;
- persist a deterministic dataset profile;
- persist fold assignments and a run manifest.

Do not alter the Task1 training split in this phase. The validation metadata is infrastructure; changing the split would invalidate comparisons.

**Exit condition:** a clean validation command produces a deterministic profile and fails with a pair-specific error for intentionally malformed fixtures.

## Phase 3: Create a CyberAI-compatible Task1 predictor adapter

Add an adapter around the existing Task1 inference path. It must:

1. Accept a validated image-pair object.
2. Run the original Task1 preprocessing.
3. Load the existing checkpoint once and reuse it.
4. Run the original 768px tiled inference.
5. Run the original heatmap decoder, WBF, polarity filter, and ink snapping.
6. Convert each result into a common candidate type containing:
   - pair ID;
   - integer box;
   - confidence;
   - source label such as `task1_neural`;
   - optional diagnostics.

Recommended files:

```text
src/pmdm/predictor.py
src/pmdm/candidates.py
tests/test_predictor_adapter.py
```

Do not use CyberAI’s ConvNeXt-V2 model here. Do not replace Task1’s preprocessing with CyberAI residual preprocessing yet.

**Exit condition:** adapter predictions are byte-for-byte or numerically equivalent to the original Task1 predictions within an explicitly documented tolerance, and the official evaluator reproduces approximately F1 0.905 on the archived validation result.

## Phase 4: Add artifact and checkpoint packaging

Port CyberAI’s useful packaging ideas without requiring new model training.

The exported Task1 model bundle should contain:

```text
manifest.json
checksums.sha256
model/best.pt
model/model_config.json
model/preprocess_config.json
model/decode_config.json
validation/baseline_metrics.json
validation/smoke_input.json
validation/smoke_expected.json
runtime/requirements.txt
```

The importer must verify:

- declared files and checksums;
- model identifier and configuration;
- checkpoint reload;
- deterministic smoke output;
- compatible coordinate and image-size conventions.

Keep large checkpoints and generated artifacts out of Git.

**Exit condition:** copying or extracting the bundle into a clean directory produces the same smoke prediction and the same validation report.

## Phase 5: Add the CyberAI classical branch without touching the neural model

Use CyberAI’s residual/classical detector as an independent candidate source. It may use alignment and residual evidence, but it must not modify the tensors fed into the trained Task1 model.

Implement the branch as:

```text
raw pair -> alignment/residual evidence -> classical candidate boxes
```

Add source labels to every candidate. Run three controlled evaluations:

1. Task1 neural branch alone.
2. Classical branch alone.
3. Union of both branches with conservative duplicate merging.

Initially use fixed, transparent rules. Do not train a scorer yet.

**Exit condition:** the combined branch improves global F1 on a held-out validation set. If it does not, retain the classical branch only as a fallback and do not include its candidates in the final prediction stream.

## Phase 6: Add safe inference recovery and final submission generation

Port CyberAI’s operational safeguards:

- process one pair at a time;
- persist completion status;
- resume after interruption without duplicate rows;
- retry smaller tiles after GPU out-of-memory;
- fall back to the Task1 neural or classical branch when an optional branch fails;
- always emit records for all 100 test pairs, including pairs with zero predictions;
- validate the final six-column CSV before delivery.

**Exit condition:** a test dry run processes all pairs, can resume from an interrupted state, and creates a schema-valid submission.

## Phase 7: Decide whether to train the candidate scorer

Only start this phase if the classical branch or multiple candidate sources produce a measurable complement to the Task1 detector. Follow `CANDIDATE_SCORER_PLAN.md`.

The scorer is CPU-trained and does not require neural retraining, but it requires leakage-safe out-of-fold candidate records.

## Recommended execution order

```text
Freeze checkpoint
  -> official evaluator
  -> dataset validation
  -> Task1 predictor adapter
  -> baseline reproduction
  -> artifact bundle
  -> classical branch
  -> fixed-rule fusion
  -> scorer decision
  -> optional scorer
  -> final test inference and submission
```

## Final acceptance criteria

The no-retraining integration is complete when:

- the original Task1 baseline is reproduced;
- the official evaluator and submission writer pass golden tests;
- the checkpoint bundle reloads and passes its smoke test;
- all coordinates remain in template space;
- no detector training images are used to train the scorer;
- every added branch has a grouped-validation result;
- the final submission contains exactly the required six columns and all 100 test pairs.

