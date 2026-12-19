#!/usr/bin/env bash
# Run from the repository root. Use a fresh output directory for each run.
set -euo pipefail
domain=$1
data=$2
out=$3
method=memory_query_compiler
profile=longmemeval
qwen=configs/tmc_natural_qa.yaml
mistral=configs/mqc_mistral_reader_phi_judge.yaml
case "$domain" in
  EventQA)
    profile=eventqa
    qwen=configs/mqc_eventqa_qwen.yaml
    mistral=configs/mqc_eventqa_mistral.yaml
    ;;
  LoCoMo)
    dataset=locomo
    scans=(tmc_retrieval)
    ;;
  LongMemEvalS)
    dataset=longmemeval
    scans=(reranked_rag_18)
    ;;
  LongMTBenchPlus)
    dataset=longmtbench
    scans=(tmc_retrieval reranked_rag dense_bge fixed_thread tmc)
    qwen=configs/mqc_longmtbench_qwen_phi_judge.yaml
    mistral=configs/mqc_longmtbench_mistral_phi_judge.yaml
    ;;
  *) echo "Expected LoCoMo, LongMemEvalS, LongMTBenchPlus or EventQA" >&2; exit 2 ;;
esac

evidence="$out/compiled"
if [[ "$domain" == EventQA ]]; then
  python -m scopeledger.prepare_memoryagentbench_eventqa \
    --parquet "$data" --output-root "$out/inputs"
  python -m scopeledger.run_eventqa_retrieval --data-root "$out/inputs" \
    --output-root "$evidence" --cache-root "$out/cache" --methods "$method" --device cuda
else
  checkpoint=${4:?Provide the controller.pt path as argument 4}
  python -m "scopeledger.run_${dataset}_tmc" --data "$data" --checkpoint "$checkpoint" \
    --methods "${scans[@]}" --output-root "$out/base" --device cuda
  base="$out/base/retrieval/$domain"
  passthrough="$base/${scans[0]}.jsonl"
  python -m scopeledger.run_memory_programs --data "$data" \
    --domain "$domain" --output-root "$out/plans"
  plans="$out/plans/memory_programs.jsonl"
  python -m "scopeledger.run_${dataset}_program" --data "$data" --programs "$plans" \
    --passthrough "$passthrough" --output-root "$out/program" --cache-root "$out/base/cache" \
    --candidate-backend hybrid_rrf --device cuda
  program_rows="$out/program/retrieval/$domain/tmc_program.jsonl"
  python -m scopeledger.run_program_executor --domain "$domain" --data "$data" \
    --retrieval "$program_rows" --passthrough "$passthrough" --output-root "$out/executor" \
    --execution-policy frozen --executor-profile operator_kernels
  executed="$out/executor/retrieval/$domain/tmc_program_executed.jsonl"
  if [[ "$domain" == LongMemEvalS ]]; then
    python -m scopeledger.execute_typed_arithmetic --domain "$domain" --data "$data" \
      --programs "$plans" --program-evidence "$program_rows" --executed "$executed" \
      --output-root "$out/arithmetic"
    executed="$out/arithmetic/retrieval/$domain/tmc_program_executed.jsonl"
  fi
  python -m scopeledger.materialize_memory_query_compiler --domain "$domain" \
    --base "$passthrough" --programs "$plans" --executed "$executed" --output-root "$evidence"
  compiled="$evidence/retrieval/$domain/$method.jsonl"
  if [[ "$domain" == LongMemEvalS ]]; then
    evidence="$out/ledger"
    python -m scopeledger.execute_evidence_ledger --domain "$domain" \
      --input "$compiled" --output-root "$evidence"
  elif [[ "$domain" == LongMTBenchPlus ]]; then
    evidence="$out/selected"
    python -m scopeledger.materialize_longmtbench_typed_lowering \
      --program-rows "$compiled" --raw-scan "$base/reranked_rag.jsonl" \
      --lookup-scan "$base/dense_bge.jsonl" --thread-scan "$base/fixed_thread.jsonl" \
      --operand-scan "$base/tmc.jsonl" --structured-scan "$compiled" \
      --contract-forms calculation sequence --output-root "$evidence"
  fi
fi

for reader in qwen mistral; do
  config=${!reader}
  python -m scopeledger.run_qa --config "$config" --retrieval-root "$evidence" \
    --result-root "$out/$reader" --domains "$domain" --methods "$method" \
    --prompt-profile "$profile" --judge
done

if [[ "$domain" == LoCoMo || "$domain" == LongMemEvalS ]]; then
  bind=(python -m scopeledger.run_typed_operand_binding --config "$qwen" \
    --domain "$domain" --input "$out/qwen/qa/$domain/$method.jsonl" --no-judge)
  bindings="bindings/$domain/typed_operand_bindings.jsonl"
  "${bind[@]}" --targets time count duration --output-root "$out/primary"
  "${bind[@]}" --targets quantity --output-root "$out/quantity"
  "${bind[@]}" --targets time count duration --output-root "$out/recovery" \
    --recovery-from "$out/primary/$bindings"
  python -m scopeledger.compose_typed_operand_bindings --domain "$domain" \
    --primary "$out/primary/$bindings" --recovery "$out/recovery/$bindings" \
    --append-bindings "$out/quantity/$bindings" --output-root "$out/composed"
  for reader in qwen mistral; do
    python -m scopeledger.apply_typed_operand_answers --config "${!reader}" \
      --input "$out/$reader/qa/$domain/$method.jsonl" --domain "$domain" \
      --bindings "$out/composed/$bindings" --output-root "$out/final/$reader"
  done
fi
