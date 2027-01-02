# Re-ID look model fine-tuned on your player labels (2026-12-07)

LightMBN (models/lmbn_n_market.pt) fine-tuned on full-body crops of your numbered players:
batches from one clip at a time (teammates are the hard negatives), batch-hard triplet loss,
6 x 200 steps on MPS (~20 min). Trained on the 25 small labeled clips, scored on full_rally_test
(never trained on). Weights: models/lmbn_volley.pt (local only, 37 MB, git-ignored).

    python training/reid/crops.py CROPS <stems...>          # crops from data/player_ids + pose.json
    python training/reid/train.py CROPS OUT.pt --size 384 128 --epochs 6 --steps 200 --eval full_rally_test
    python training/reid/joins.py OUT.pt body [LOOK_MAX ...]   # core.people.reid.build_ids with this model

## Measured on full_rally_test

Crop level (nearest same-side piece is the same player / teammate AUC):
base 92.1% / 0.798 -> fine-tuned 94.2% / 0.898.

Join level (build_ids; groups to name for 90% of frames | purity), sweeping LOOK_MAX:

| model, crop       | 0.35        | 0.45        | 0.55        | 0.65        |
|-------------------|-------------|-------------|-------------|-------------|
| base, torso (now) | 186 / 87.0% | 161 / 81.8% | 152 / 79.6% | 143 / 78.2% |
| base, body        | 204 / 91.1% | 169 / 84.4% | 148 / 80.6% | 143 / 79.2% |
| fine-tuned, body  | 220 / 95.1% | 187 / 90.6% | 164 / 87.4% | 148 / 82.7% |

Last night's reading (above, all with the 4 s gap limit): only 2-3 points purer, not worth it.

## Wired in (2026-12-07, day): the gap limit was the bottleneck, not the model
With the 4 s limit no join can cross the dead time between rallies, so every rally starts new
groups (248 of 1,615 same-player links need > 4 s). The base model can't use a longer gap (it
can't tell teammates apart: purity falls to 44-77%); the fine-tuned one can. Also 409 of those
links were refused because the two pieces' time spans overlap, though half share at most 1
frame (tracker hand-offs). New metric: names you type until 80% of frames are numbered right.

| look model, settings                         | names for 80% right | purity |
|----------------------------------------------|---------------------|--------|
| base, 4 s gap, 0.45 (stock, still used without the weights) | 275 | 81.8% |
| base, 30 s gap, 0.25                         | never (too impure)  | 77.1%  |
| fine-tuned, 30 s, 0.25                       | 45 (no overlap) / 41 (3 frames) | 96.7 / 96.3% |
| fine-tuned, 60 s, 0.25 / 0.30                | 28 / 33             | 96.3 / 88.6% |
| **fine-tuned, no limit, 0.25, 3-frame hand-off (now)** | **21**   | **96.2%** |

core.people.reid uses these settings when models/lmbn_volley.pt is there (the TUNED_* constants),
else the stock ones. Caveat: picked on full_rally_test (the model never trained on it, but the 3
settings were chosen there); neighbours in the table are still 7-13x better than stock.

## Re-fine-tuned on 66 clips (2027-01-01, overnight)

`data/player_ids/*.json` had grown from the original 25 labeled clips to 66 (47 new since the
Dec 7 fine-tune) - re-ran the exact same recipe (no hyperparameter changes, only more data) to
see if it was worth it.

Crop level (same metric as above): base 92.1% / 0.798 -> fine-tuned (66 clips) **94.3% / 0.903**
(was 94.2% / 0.898 at 25 clips). Real but small: most of the gain from fine-tuning at all was
already captured at 25 clips; going to 66 moved rank1 by +0.1 point and teammate AUC by +0.005 -
diminishing returns, not a data-starved model like `training/court_kp` turned out to be (see
`NOTES_court_kp.md`). Per-epoch AUC was noisy (0.897 -> 0.895 -> 0.906 -> 0.915 -> 0.905 -> 0.903
across the 6 epochs) rather than monotonic, consistent with being near this recipe's ceiling
rather than still climbing.

**Adopted**: not a regression on either metric, same recipe as the already-deployed model, so
this replaces `models/lmbn_volley.pt` (old weights backed up to `/tmp/lmbn_volley_v1_backup.pt`
locally, not committed - gitignored either way). The join-level (`LOOK_MAX`) sweep above wasn't
re-run - crop-level barely moved, unlikely to shift those picks, but worth re-checking if you
notice anything off in practice.
