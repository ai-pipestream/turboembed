# AnCora token split heads (#1705, second run)

The receipts of the two token split heads the zoo lists as the Spanish
and Catalan word splitters (#1802). Each head was trained by
`turbo-train-head train-split` at commit `d78408f1` over the sealed
`FacebookAI/xlm-roberta-base` bundle (manifest `4c5a35e4...`), on UD
Spanish-AnCora and UD Catalan-AnCora r2.16 (CC BY 4.0), and assembled
with that encoder into one bundle per language.

| File | Corpus | Test accuracy | Majority baseline | Delta, 95% interval | Unseen words right |
|---|---|---|---|---|---|
| `es-ancora-split.json` | `ud-es-ancora-split` | 0.9982 | 0.9983 | -0.0001 [-0.0004, +0.0002] | 2,850 vs 2,831 of 2,919 |
| `ca-ancora-split.json` | `ud-ca-ancora-split` | 0.9987 | 0.9986 | +0.00003 [-0.0001, +0.0002] | 2,904 vs 2,894 of 2,968 |

Both heads are level with the majority baseline on the whole test split
(each interval holds zero) and ahead of it on words training never saw,
which is what the baseline cannot split. These files are the receipts
published beside each release (`receipt-split.json`): the run's host
field is left out and the command's absolute paths are reduced to folder
names; nothing else differs from the receipts on #1705 (SHA-256
`582e2a69...` and `39b055ad...` before that change).

`tests/ancora_split_records.rs` holds each zoo entry to its receipt.
