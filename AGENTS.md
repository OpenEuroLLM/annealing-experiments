# AGENTS.md

Research repo for OpenEuroLLM annealing data-mixture experiments. No build system,
tests, lint, or CI — just Python scripts, datamix text files, and evaluation CSVs/plots.
Two experiment cycles, each with its own directory and README documenting how its
datamix files were derived:

- `prelude/` — the Prelude ("Baby") cycle; README.md records the derivation of every
  `multilingual*.txt` / `dominant*.txt` file
- `sonata/` — the Sonata ("Flag") cycle

## Datamix file conventions (from prelude/README.md)

- Mix files are lines of `<ratio> <relative path under the collection root>`.
- Split into a **dominant** component (English/high-quality datasets) and a
  **multilingual** component; mixes are usually a combination of one of each.
- Suffix `b` = adapted to the BSC environment (baby → flag collection parts).
- Suffix `s` = ratios re-shared proportionally across available token shards
  (`share.py` does this).
- Final one-line mixes: `datamix_lumi_*` target LUMI, `datamix_mn5_*` target
  MareNostrum 5 (BSC). Generate with `create_mixture.py` / `create_mixture_lumi.py`.

## Scripts (repo root)

- `create_mixture.py` — render `<ratio> <relpath>` files into a one-line datamix.
  Default collection root is LUMI (`/scratch/project_465002530/training/collection`);
  pass `--base` elsewhere. `--test` verifies `.idx`/`.bin` files exist.
- `plot_eval_progress.py` — main plotting tool; reads `results.csv` files produced by
  `oellm-eval collect` (columns: model_name, task, n_shot, performance, metric_name).
  `--input` accepts files or directories (searched recursively for results.csv) and is
  repeatable. Key flags: `--supergroup {oellm-multilingual-eu,dclm-core-22,reasoning,
  multilingual,english,NorEval}`, `--supergroups_file` (default `prelude/evals/groups1.csv`,
  two columns: task,group), `--origin_checkpoint` (splices a baseline checkpoint as the
  first point of every model's line), `--by_language`, `--language`, `--summary
  {zscore,naive}`. Also writes `eval_results.csv` (all source scores) to the CWD.
- `convert_noreval.py <in.csv> <out.csv>` — flatten oellm-eval results by folding
  `formulation`/`prompt` into the task name (for NorEval-style results).
- `prelude/plot_micro_annealing_report.py` — standalone Prelude micro-annealing summary
  figure (reads `prelude/evals/` by default via `--prelude-dir`); see its docstring for
  the exact methodology.
- `prelude/share.py`, `prelude/bsc-edu.py` — re-share ratios across token shards /
  distribute HPLT 4.0 by BSC-edu scores. Both must read `.info.json` token counts from
  the collection root, so they only run where the data collection is mounted.

## Environment gotchas

- `plot_eval_progress.py` needs pandas/numpy/matplotlib and is designed to run inside
  a shared Singularity container with scratch binds — see README.md for
  the exact `singularity exec --bind ...` invocation (Agg backend, no display needed).
- Collection roots and eval scratch paths are machine-specific and hardcoded as
  defaults: LUMI `/scratch/project_465002530` (collection) and
  `/scratch/project_465002891` (evals/checkpoints), MN5
  `/gpfs/projects/ehpc533/training-data-collection/`. When working on another cluster,
  pass `--base`/`--root` and adjust bind mounts; results.csv `model_name` columns also
  contain absolute checkpoint paths from the machine where evals ran.
- Eval results live under `<cycle>/evals/<supergroup>/<tokens>bt/` (e.g.
  `prelude/evals/reasoning/300bt/`); raw result CSVs also accumulate at the repo root.
- `wsm/` is currently empty.
