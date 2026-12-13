# Arm B grid: where each run was computed

Config: `configs/armB.yaml` (45 runs, 6 shards). Code: commit 33f4930, uploaded as
`data/kaggle_upload/armB_kaggle_bundle.zip` (sha256 14f864419fc76f14ab43ed428ed28bd4d7e34923d1fc85d95026cea8f91413ea).

| Session | Shards | Runs | Kaggle version | Environment | Wall time | Status |
|---|---|---|---|---|---|---|
| 1 | 0, 1 | 16 | scriptVersionId 376835991 | 2x Tesla T4, Python 3.13.16, torch 2.11.0+cu130, torchvision 0.26.0+cu130 | 17760 s | FAIL=0 |
| 2 | 2, 3 | 15 | not recorded | 2x Tesla T4, torch 2.11.0+cu130 (from the manifests) | not recorded (log not downloaded) | 15/15 runs present, manifests planned = runs |
| 3 | 4, 5 | 14 | not recorded | 2x Tesla T4, torch 2.11.0+cu130 (from the manifests) | not recorded (log not downloaded) | 14/14 runs present, same config_hash |

All 45 planned runs are present (checked against `armB_runs(configs/armB.yaml)` on 2026-12-04). Session 3 was
also downloaded into `probe/session 3`, and was moved here.

Session 2 was downloaded into `probe/session 2` by mistake and moved here on 2026-12-03. Its 15 runs have the
bundle's source hashes, the same recipe as session 1, and the same top-level config_hash 9774e803... in
`run_manifest_shard{2,3}of6.json`.

Session 1 numbers come from its Kaggle log and from `run_manifest_shard{0,1}of6.json` plus the 16 `metrics.json`
files in this folder.

## Note on the source hashes

`identity.source_sha256` in each metrics.json is the hash of the bundle's files. Those files have CRLF line
endings: `git archive` applied `core.autocrlf=true`. The laptop working tree has LF.

The code itself is identical: with CRLF changed to LF, all 7 hashed files equal the working tree, and that check
was run on 2026-12-02. So a laptop rerun computes a different `config_hash`, and would refuse to resume these
runs. All 45 grid runs come from the same bundle, so their hashes agree with each other.
