# Red-team 6: select_band_tokens.py and the per-token judge changes (2026-12-03)

Subagent review of `scripts/select_band_tokens.py` (new) and the changes to
`scripts/compute_rubric_attribution_per_token.py` (token list, chunked saving with resume, `--metric all`,
throughput log, dry run). Reproduction scripts in the session scratchpad `redteam_band/`.

## Findings and action taken

| # | severity | finding | action |
|---|---|---|---|
| 1 | high | Resume skipped documents by example_idx only: a stale attributions.csv from another metric, seed or token list silently won and the run wrote nothing. Also changed the legacy path, which previously overwrote. | `resume_state()`: refuses a file whose metric column differs or whose rows are not a subset of the planned (doc, position) set; `--overwrite` deletes first. Tested. |
| 2 | medium/high | A write interrupted mid-row left a partial last line; resume then marked that document done and appended after the partial line, corrupting the CSV. | `resume_state()` cuts a trailing partial line, drops documents whose rows do not exactly match the plan and rewrites the file; those documents are rescored. Tested with a truncated file. |
| 3 | medium | `--metric all wrongness` passed argparse and crashed on `static_instruction("all")` after loading the model; duplicates in `--metric` produced a subfolder layout. | `"all" in args.metric` and dedupe with `dict.fromkeys`. Tested in dry run (9 metrics). |
| 4 | medium | `stratified_sample(df, 0)` crashed on `pd.concat([])` when the budget was fully used by the tails. | returns an empty frame for `n <= 0`. Tested (`--max-tokens 1000 --tail-share 1`). |
| 5 | medium | `--docs-file <the _docs.txt written by --n-docs>` with the same seed did not reproduce the token sample (the document draw advanced the shared rng). | document sample uses its own generator `default_rng([seed, 1])`; docs-file rerun is byte-identical. Tested. |
| 6 | low | overlapping `--mid-band` and tails produced duplicate tokens with two labels. | rejected with a message. |
| 7 | low | odd cap lost one token; a tail smaller than cap//2 left budget unused. | the smaller tail keeps everything, the remainder goes to the other. Tested (cap 51 → 12 + 13). |
| 8 | low | `--n-docs` above the document count gave a raw numpy error. | explicit message. |
| 9 | low | dry-run prompt token count used the dataset (OLMo) tokenizer and template without saying so. | labelled in the log line. |
| 10 | low | token_id from the token list was not checked against the dataset. | checked when the column is present; raises on mismatch. |
| 11 | low | `--chunk-docs 0` produced an empty chunk. | rejected. |
| 13 | medium | (found after the review, in the end-to-end test) token texts containing newlines are quoted across lines, so cutting a partial row at the last newline could land inside a quoted field and leave an unparseable last row. | `resume_state()` retries the parse, cutting one more line each time, and drops rows with missing key fields. Tested with cuts of 1 to 60 bytes into rows holding newline and quote tokens, and on the real career selection. |
| 12 | note | several `generate()` calls instead of one may change logprobs in the last bits versus the old single batch (bf16 batch composition). | accepted; not testable without a GPU. |

## Checked and fine (reviewer)
Legacy path `build_token_rows` and CSV byte-identical to the committed version; `score_via_local_vllm`
signature unchanged; `load_judge` passes the previous vLLM kwargs when `max_num_batched_tokens` is unset;
argparse group and `nargs="+"` choices behave; token-list documents contiguous and positions sorted;
int types across CSV, dict keys and `ds[...]`; percentile convention equal to the notebook's; tie handling
at band edges (ties move as a block); `stratified_sample` fuzzed over 3,000 configurations for n ≥ 1;
output order and columns; the thinning note and the middle warning use the right conditions.

## Consequence for data
`scped_IFS/band_tokens/bands_career.csv` was regenerated after fix 5 (different random 1,600 documents,
same seed). `check_band_tokens.ipynb` re-executed clean on the new file.
