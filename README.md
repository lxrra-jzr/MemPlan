# MemPlan: Operation Planning for Long-Term Memory Reasoning in LLMs

MemPlan converts a question into an operation and retrieval queries, collects
evidence, and binds operands to source passages. It can compute a result directly
from the operands or pass evidence to a reader. This repository contains the
core implementation, prompts, model configurations and unit tests.

## Quick start

From the repository root, use Python 3.10 on Linux. Install a PyTorch build
suited to your device, then install the remaining dependencies:

```bash
python -m pip install -r requirements.txt
python demo.py
python -m pytest -q
```

The demo uses two synthetic passages and fixed planner and binder outputs.
It exercises the actual parser, binding checks and date arithmetic without
downloading a model. The proposed answer is deliberately incorrect.

```text
How many days passed between the workshop and the concert?
Plan: difference (duration)
Proposed: 9 days | Computed: 7 days (date_difference)
```

## Where to start

The original Python package is named `scopeledger`. The experiment identifier
`memory_query_compiler` denotes MemPlan; `mqc` and `tmc` in filenames refer to
internal development names. These names are retained for the JSONL interfaces.

| Component | Source in [scopeledger](scopeledger/) |
| --- | --- |
| Planner prompt, parsing and routing | [memory_program.py](scopeledger/memory_program.py), [run_memory_programs.py](scopeledger/run_memory_programs.py) |
| Candidate retrieval and evidence construction | `program_candidate_backend.py`, `evidence_cells.py`, `path_compiler.py` |
| Operator prompts and execution | [run_program_executor.py](scopeledger/run_program_executor.py), `execute_typed_arithmetic.py`, `execute_evidence_ledger.py` |
| Operand extraction, validation and recovery | [run_typed_operand_binding.py](scopeledger/run_typed_operand_binding.py), `compose_typed_operand_bindings.py` |
| Result selection | `apply_typed_operand_answers.py`, `materialize_longmtbench_typed_lowering.py` |
| Event sequencing | [run_eventqa_retrieval.py](scopeledger/run_eventqa_retrieval.py) |
| Reader and judge prompts, scoring | [run_qa.py](scopeledger/run_qa.py), `metrics.py` |

## Running the core pipelines

[run.sh](run.sh) runs local inference with both Qwen3 and Mistral readers and
a Phi judge. The scripts use CUDA for retrieval. Model IDs, revisions, budgets
and decoding settings are in [configs](configs/). Obtain the datasets and
access to the model repositories separately. Model weights, conversations,
annotations, prediction caches and third-party baseline packages are excluded.

### EventQA

Use the Accurate_Retrieval test parquet from MemoryAgentBench with the
`eventqa_full` source. See [the retrieval config](configs/mqc_eventqa_transfer.json)
for the dataset revision. This path needs no trained controller.

```bash
bash run.sh EventQA data/accurate_retrieval_test.parquet outputs/eventqa
```

### Conversation memory

First train the retrieval controller using the GroupMemBench root containing
`data/final/` and `questions/`. This step uses Finance for training and
Technology for validation. Reuse the resulting checkpoint across datasets.

```bash
python -m scopeledger.train_dual_state_memory --dataset-root data/GroupMemBench \
  --train-domains Finance --dev-domains Technology --initial-candidates 24 \
  --expand-anchors 12 --navigation-margin 0.05 --device cuda --output-root outputs/controller
```

Use the respective JSON files and a fresh output directory per invocation:

```bash
bash run.sh LoCoMo data/locomo10.json outputs/locomo outputs/controller/controller.pt
bash run.sh LongMemEvalS data/longmemeval_s_cleaned.json outputs/longmem outputs/controller/controller.pt
bash run.sh LongMTBenchPlus data/Long-MT-Bench-Plus.json outputs/longmt outputs/controller/controller.pt
```

For LongMTBench+ parquet input, use `python -m scopeledger.prepare_longmtbench --help`
for conversion. LoCoMo excludes category 5. The LongMemEval S driver runs
the 470 answerable questions; the paper's 500-question aggregation also
includes 30 abstention items evaluated separately. The driver covers the core
method, not the full baseline, ablation or human evaluation suite.

### Outputs

Paths below are relative to the selected output directory. Replace `READER`
with `qwen` or `mistral` and `DOMAIN` with the first argument to the script.

- LoCoMo and LongMemEval S: `final/READER/qa/DOMAIN/memory_query_compiler_operand_binding.jsonl`.
  The two readers share bindings in `composed/bindings/DOMAIN/typed_operand_bindings.jsonl`.
- LongMTBench+ and EventQA: `READER/qa/DOMAIN/memory_query_compiler.jsonl`.

Use `python -m scopeledger.<module> --help` for individual stages.
