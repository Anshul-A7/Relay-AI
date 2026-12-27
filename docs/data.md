# Data
Rights register: `ml/manifests/rights-register.csv`; loaders refuse unlisted datasets and mixed lanes.
Licences were read from search excerpts and dataset pages; re-read them at source before any release.

Manifest (JSONL): `id, video, dataset, lane, source_id, split, signer_id, label, gloss[], text`.
Splits: INCLUDE uses AI4Bharat's official lists (**not** signer-disjoint). iSign is grouped by source video.
Recordings are grouped by signer code. Reports state `signer_independent` truthfully.
ELAN import is not implemented.
