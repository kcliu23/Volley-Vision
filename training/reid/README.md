# Re-ID look model fine-tuned on your player labels (night of 2026-12-07)

LightMBN (models/lmbn_n_market.pt) fine-tuned on full-body crops of your numbered players:
batches from one clip at a time (teammates are the hard negatives), batch-hard triplet loss,
6 x 200 steps on MPS (~20 min). Trained on the 25 small labeled clips, scored on full_rally_test
(never trained on). Weights: models/lmbn_volley.pt (local only, 37 MB, git-ignored).

    python training/reid/crops.py CROPS <stems...>          # crops from data/player_ids + pose.json
    python training/reid/train.py CROPS OUT.pt --size 384 128 --epochs 6 --steps 200 --eval full_rally_test
    python training/reid/joins.py OUT.pt body 0.45 0.55 0.65   # core.people.reid.build_ids with this model

## Measured on full_rally_test

Crop level (nearest same-side piece is the same player / teammate AUC):
base 92.1% / 0.798 -> fine-tuned 94.2% / 0.898.

Join level (build_ids; groups to name for 90% of frames | purity), sweeping LOOK_MAX:

| model, crop       | 0.35        | 0.45        | 0.55        | 0.65        |
|-------------------|-------------|-------------|-------------|-------------|
| base, torso (now) | 186 / 87.0% | 161 / 81.8% | 152 / 79.6% | 143 / 78.2% |
| base, body        | 204 / 91.1% | 169 / 84.4% | 148 / 80.6% | 143 / 79.2% |
| fine-tuned, body  | 220 / 95.1% | 187 / 90.6% | 164 / 87.4% | 148 / 82.7% |

At the same naming effort, purity is 2-3 points higher (e.g. ~164 groups: 87.4% vs ~84%).
Real but small: the look model is not the bottleneck. ~150 groups to name comes from the
joiner (MAX_GAP_S 4 s, greedy joins, tracker swaps 12.9% of frames), not from looks.

## Not merged, why
- +2-3 points purity does not change what you do (still ~150 groups to name per game).
- Wiring it in means body boxes in core/people/reid._looks and a 37 MB weights file to ship.
Worth revisiting together with a joiner change (e.g. a global assignment per rally of 6 per side).
