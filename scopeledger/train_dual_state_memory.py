from __future__ import annotations

import argparse
import copy
import json
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from .config import load_config
from .data import conversation_path, load_messages, load_questions
from .dual_state_memory import (
    ControllerExample,
    DeployableMemoryGraph,
    DualStateValueNetwork,
    FrontierNode,
    ReconstructionState,
    answer_support_utility,
    controller_scalars,
    evidence_set_utility,
    message_support_utility,
    state_embedding,
)
from .retrieval import CorpusIndex
from .text import DATE_RE


@dataclass
class SupervisionArrays:
    query: list[np.ndarray]
    node: list[np.ndarray]
    evidence_state: list[np.ndarray]
    navigation_state: list[np.ndarray]
    scalars: list[np.ndarray]
    answer_target: list[float]
    navigation_target: list[float]
    records: list[ControllerExample]

    @classmethod
    def empty(cls) -> "SupervisionArrays":
        return cls([], [], [], [], [], [], [], [])

    def extend(self, other: "SupervisionArrays") -> None:
        for field_name in (
            "query",
            "node",
            "evidence_state",
            "navigation_state",
            "scalars",
            "answer_target",
            "navigation_target",
            "records",
        ):
            getattr(self, field_name).extend(getattr(other, field_name))

    def tensors(self, scalar_mean: np.ndarray, scalar_std: np.ndarray) -> TensorDataset:
        scalar_matrix = (np.asarray(self.scalars, dtype=np.float32) - scalar_mean) / scalar_std
        return TensorDataset(
            torch.from_numpy(np.asarray(self.query, dtype=np.float32)),
            torch.from_numpy(np.asarray(self.node, dtype=np.float32)),
            torch.from_numpy(np.asarray(self.evidence_state, dtype=np.float32)),
            torch.from_numpy(np.asarray(self.navigation_state, dtype=np.float32)),
            torch.from_numpy(scalar_matrix.astype(np.float32)),
            torch.from_numpy(np.asarray(self.answer_target, dtype=np.float32)),
            torch.from_numpy(np.asarray(self.navigation_target, dtype=np.float32)),
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the DMR dual-value controller")
    parser.add_argument("--config", type=Path, default=Path("configs/tmc_natural_qa.yaml"))
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, default=Path("results/dmr_dev"))
    parser.add_argument(
        "--embedding-cache",
        type=Path,
        default=Path("results/scopeledger/cache"),
        help="Shared BGE corpus cache; no duplicate corpus encoding is created when present.",
    )
    parser.add_argument("--train-domains", nargs="+", default=["Finance"])
    parser.add_argument("--dev-domains", nargs="+", default=["Technology"])
    parser.add_argument("--qtypes", nargs="+", default=None)
    parser.add_argument("--initial-candidates", type=int, default=12)
    parser.add_argument("--expand-anchors", type=int, default=8)
    parser.add_argument("--expansion-size", type=int, default=12)
    parser.add_argument("--support-threshold", type=float, default=0.75)
    parser.add_argument("--navigation-margin", type=float, default=0.15)
    parser.add_argument("--exploration-cost", type=float, default=0.02)
    parser.add_argument("--minimum-gain", type=float, default=0.05)
    parser.add_argument("--trajectory-steps", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=24)
    parser.add_argument("--batch-size", type=int, default=384)
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--device", default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def _device(requested: str | None) -> torch.device:
    if requested:
        return torch.device(requested)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _safe_metric(function: Any, targets: np.ndarray, scores: np.ndarray) -> float | None:
    if len(np.unique(targets)) < 2:
        return None
    return float(function(targets, scores))


def _label_metrics(answer_targets: np.ndarray, navigation_targets: np.ndarray, scores: np.ndarray) -> dict[str, Any]:
    answer_scores = scores[:, 0]
    navigation_scores = scores[:, 1]
    answer_binary = (answer_targets > 0.0).astype(np.float32)
    navigation_binary = (navigation_targets > 0.0).astype(np.float32)
    return {
        "examples": int(len(scores)),
        "answer_positive_rate": float(answer_binary.mean()),
        "navigation_positive_rate": float(navigation_binary.mean()),
        "answer_mean_target": float(answer_targets.mean()),
        "navigation_mean_target": float(navigation_targets.mean()),
        "answer_mse": float(np.mean((answer_scores - answer_targets) ** 2)),
        "navigation_mse": float(np.mean((navigation_scores - navigation_targets) ** 2)),
        "answer_average_precision": _safe_metric(average_precision_score, answer_binary, answer_scores),
        "answer_roc_auc": _safe_metric(roc_auc_score, answer_binary, answer_scores),
        "navigation_average_precision": _safe_metric(
            average_precision_score, navigation_binary, navigation_scores
        ),
        "navigation_roc_auc": _safe_metric(roc_auc_score, navigation_binary, navigation_scores),
    }


def _predict(
    model: DualStateValueNetwork,
    dataset: TensorDataset,
    *,
    device: torch.device,
    batch_size: int,
) -> np.ndarray:
    output: list[np.ndarray] = []
    model.eval()
    with torch.inference_mode():
        for query, node, evidence, navigation, scalars, _answer, _nav in DataLoader(
            dataset, batch_size=batch_size, shuffle=False
        ):
            answer_logits, navigation_logits = model(
                query.to(device),
                node.to(device),
                evidence.to(device),
                navigation.to(device),
                scalars.to(device),
            )
            output.append(
                torch.stack(
                    [torch.sigmoid(answer_logits), torch.sigmoid(navigation_logits)], dim=-1
                )
                .cpu()
                .numpy()
            )
    return np.concatenate(output, axis=0)


def _support_map(
    reference: str,
    question: str,
    messages: list[dict[str, Any]],
    indices: set[int],
) -> dict[int, float]:
    return {
        index: message_support_utility(reference, messages[index], question)
        for index in indices
    }


def build_domain_supervision(
    *,
    domain: str,
    dataset_root: Path,
    cache_dir: Path,
    config: dict[str, Any],
    initial_candidates: int,
    expand_anchors: int,
    expansion_size: int,
    support_threshold: float,
    navigation_margin: float,
    exploration_cost: float,
    minimum_gain: float,
    trajectory_steps: int,
    qtypes: list[str] | None,
    limit: int | None,
    device: str | None,
) -> tuple[SupervisionArrays, dict[str, Any]]:
    retrieval_config = config["retrieval"]
    messages = load_messages(conversation_path(dataset_root, domain))
    questions = load_questions(dataset_root, domain, qtypes=qtypes or (
        "multi_hop",
        "knowledge_update",
        "temporal",
        "user_implicit",
        "term_ambiguity",
        "abstention",
    ))
    if limit is not None:
        questions = questions[:limit]
    index = CorpusIndex(
        messages,
        domain=domain,
        cache_dir=cache_dir,
        dense_model=str(retrieval_config["dense_model"]),
        dense_revision=str(retrieval_config["dense_revision"]),
        dense_batch_size=int(retrieval_config["dense_batch_size"]),
        candidate_k=int(retrieval_config["candidate_k"]),
        rrf_k0=int(retrieval_config["rrf_k0"]),
        device=device,
    )
    embeddings = index.ensure_dense_embeddings()
    embedding_dim = int(embeddings.shape[1])
    graph = DeployableMemoryGraph(messages, index)
    arrays = SupervisionArrays.empty()
    query_summaries: list[dict[str, Any]] = []
    started = time.perf_counter()

    for question_number, question in enumerate(questions, start=1):
        question_text = str(question["question"])
        asking_user = str(question.get("asking_user_id") or "")
        reference = str(question.get("answer") or "")
        context = index.prepare_query(question_text, asking_user)
        query_vector = index.dense_query_embedding(question_text)
        initial = context.hybrid_order[:initial_candidates]
        expansion_anchors = initial[:expand_anchors]
        expansions = graph.expand_many(
            context,
            expansion_anchors,
            limit=expansion_size,
        )
        candidate_union = set(initial)
        for children in expansions.values():
            candidate_union.update(child.index for child in children)

        utilities = _support_map(reference, question_text, messages, candidate_union)
        best_initial = max((utilities[index] for index in initial), default=0.0)
        initial_set = set(initial)
        unlocked_utility: dict[int, float] = {}
        for anchor in initial:
            unseen_children = [
                child.index for child in expansions.get(anchor, []) if child.index not in initial_set
            ]
            unlocked = max((utilities[index] for index in unseen_children), default=0.0)
            unlocked_utility[anchor] = unlocked
        initial_unlock = any(
            unlocked_utility.get(anchor, 0.0) >= best_initial + navigation_margin
            and unlocked_utility.get(anchor, 0.0) >= support_threshold
            for anchor in initial
        )

        instance_id = f"{domain}/{question['qtype']}/{question['id']}"
        contents = [str(row.get("content") or "") for row in messages]
        temporal_reference = bool(DATE_RE.findall(reference))

        def set_utility(node_indices: list[int]) -> float:
            if temporal_reference:
                return max((utilities.get(node, 0.0) for node in node_indices), default=0.0)
            return evidence_set_utility(
                reference, [contents[node] for node in node_indices]
            )

        state = ReconstructionState(
            frontier={node: FrontierNode(node) for node in initial}
        )

        def append_example(
            frontier: FrontierNode,
            *,
            evidence_state_indices: list[int],
            navigation_state_indices: list[int],
            answer_target: float,
            navigation_target: float,
            unlocked: float,
            current_utility: float,
        ) -> None:
            example_state = ReconstructionState(
                evidence=list(evidence_state_indices),
                navigation=list(navigation_state_indices),
            )
            scalars = controller_scalars(index, context, frontier, example_state)
            arrays.query.append(query_vector)
            arrays.node.append(np.asarray(embeddings[frontier.index], dtype=np.float32))
            arrays.evidence_state.append(
                state_embedding(embeddings, evidence_state_indices, embedding_dim)
            )
            arrays.navigation_state.append(
                state_embedding(embeddings, navigation_state_indices, embedding_dim)
            )
            arrays.scalars.append(scalars)
            arrays.answer_target.append(answer_target)
            arrays.navigation_target.append(navigation_target)
            arrays.records.append(
                ControllerExample(
                    domain=domain,
                    instance_id=instance_id,
                    question=question_text,
                    asking_user=asking_user,
                    node_index=frontier.index,
                    node_id=str(messages[frontier.index].get("msg_node") or ""),
                    depth=frontier.depth,
                    relations=frontier.relations,
                    answer_target=answer_target,
                    navigation_target=navigation_target,
                    target_utility=current_utility + answer_target,
                    unlocked_utility=unlocked,
                    scalars=tuple(float(value) for value in scalars),
                )
            )

        oracle_trace: list[str] = []
        for _step in range(trajectory_steps):
            available = [
                frontier
                for frontier in state.frontier.values()
                if frontier.index not in state.evidence
            ]
            if not available:
                break
            current_utility = set_utility(state.evidence)
            answer_gains: dict[int, float] = {}
            navigation_gains: dict[int, float] = {}
            for frontier in available:
                new_utility = set_utility(state.evidence + [frontier.index])
                answer_gains[frontier.index] = max(0.0, new_utility - current_utility)
                children = (
                    expansions.get(frontier.index, [])
                    if frontier.index not in state.expanded
                    else []
                )
                unseen_children = [
                    child
                    for child in children
                    if child.index not in state.frontier and child.index not in state.consumed
                ]
                child_gain = max(
                    (
                        set_utility(state.evidence + [child.index])
                        - current_utility
                        for child in unseen_children
                    ),
                    default=0.0,
                )
                navigation_gains[frontier.index] = max(0.0, child_gain - exploration_cost)

            for frontier in available:
                append_example(
                    frontier,
                    evidence_state_indices=state.evidence,
                    navigation_state_indices=state.navigation,
                    answer_target=answer_gains[frontier.index],
                    navigation_target=navigation_gains[frontier.index],
                    unlocked=current_utility + navigation_gains[frontier.index],
                    current_utility=current_utility,
                )

            best_answer_node = max(
                available, key=lambda node: (answer_gains[node.index], -node.index)
            )
            best_navigation_node = max(
                available, key=lambda node: (navigation_gains[node.index], -node.index)
            )
            best_answer_gain = answer_gains[best_answer_node.index]
            best_navigation_gain = navigation_gains[best_navigation_node.index]
            if max(best_answer_gain, best_navigation_gain) < minimum_gain:
                oracle_trace.append("STOP")
                break
            if best_navigation_gain > best_answer_gain + navigation_margin:
                anchor = best_navigation_node
                state.expanded.add(anchor.index)
                state.navigation.append(anchor.index)
                for child in expansions.get(anchor.index, []):
                    if child.index not in state.frontier:
                        state.frontier[child.index] = FrontierNode(
                            child.index,
                            depth=anchor.depth + 1,
                            parent=anchor.index,
                            relations=child.relations,
                        )
                oracle_trace.append("EXPLORE")
            else:
                state.consumed.add(best_answer_node.index)
                state.evidence.append(best_answer_node.index)
                oracle_trace.append("COMMIT")
                if current_utility + best_answer_gain >= 1.0 - 1e-6:
                    break

        query_summaries.append(
            {
                "instance_id": instance_id,
                "qtype": question["qtype"],
                "initial_positive": bool(best_initial >= support_threshold),
                "navigation_positive": initial_unlock,
                "best_initial_utility": best_initial,
                "best_expanded_utility": max(utilities.values(), default=0.0),
                "candidate_nodes": len(candidate_union),
                "oracle_actions": oracle_trace,
                "oracle_final_utility": set_utility(state.evidence),
            }
        )
        if question_number % 20 == 0 or question_number == len(questions):
            print(
                f"[{domain}] supervision {question_number}/{len(questions)} "
                f"examples={len(arrays.records)}",
                flush=True,
            )

    summary = {
        "domain": domain,
        "messages": len(messages),
        "questions": len(questions),
        "examples": len(arrays.records),
        "answer_positives": int(sum(value > 0.0 for value in arrays.answer_target)),
        "navigation_positives": int(sum(value > 0.0 for value in arrays.navigation_target)),
        "mean_answer_target": float(np.mean(arrays.answer_target)),
        "mean_navigation_target": float(np.mean(arrays.navigation_target)),
        "queries_with_initial_support": int(sum(row["initial_positive"] for row in query_summaries)),
        "queries_with_navigation_unlock": int(sum(row["navigation_positive"] for row in query_summaries)),
        "runtime_seconds": time.perf_counter() - started,
        "by_qtype": {},
    }
    for qtype in sorted({row["qtype"] for row in query_summaries}):
        subset = [row for row in query_summaries if row["qtype"] == qtype]
        summary["by_qtype"][qtype] = {
            "questions": len(subset),
            "initial_support_rate": float(np.mean([row["initial_positive"] for row in subset])),
            "navigation_unlock_rate": float(np.mean([row["navigation_positive"] for row in subset])),
            "mean_best_initial_utility": float(np.mean([row["best_initial_utility"] for row in subset])),
            "mean_best_expanded_utility": float(np.mean([row["best_expanded_utility"] for row in subset])),
            "mean_oracle_final_utility": float(np.mean([row["oracle_final_utility"] for row in subset])),
        }
    return arrays, {"summary": summary, "queries": query_summaries}


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> int:
    args = parse_args()
    if args.output_root.exists() and any(args.output_root.iterdir()) and not args.force:
        raise FileExistsError(f"Refusing to overwrite non-empty output without --force: {args.output_root}")
    args.output_root.mkdir(parents=True, exist_ok=True)
    config = load_config(args.config)
    seed = int(config["experiment"]["seed"])
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    device = _device(args.device)

    train = SupervisionArrays.empty()
    dev = SupervisionArrays.empty()
    domain_reports: dict[str, Any] = {}
    for split, domains, destination in (
        ("train", args.train_domains, train),
        ("dev", args.dev_domains, dev),
    ):
        for domain in domains:
            arrays, report = build_domain_supervision(
                domain=domain,
                dataset_root=args.dataset_root,
                cache_dir=args.embedding_cache,
                config=config,
                initial_candidates=args.initial_candidates,
                expand_anchors=args.expand_anchors,
                expansion_size=args.expansion_size,
                support_threshold=args.support_threshold,
                navigation_margin=args.navigation_margin,
                exploration_cost=args.exploration_cost,
                minimum_gain=args.minimum_gain,
                trajectory_steps=args.trajectory_steps,
                qtypes=args.qtypes,
                limit=args.limit,
                device=str(device),
            )
            destination.extend(arrays)
            domain_reports[domain] = {"split": split, **report}
            _write_jsonl(
                args.output_root / "supervision" / f"{domain}.jsonl",
                [asdict(record) for record in arrays.records],
            )

    if not train.records or not dev.records:
        raise ValueError("Both train and dev supervision must be non-empty")
    if not any(value > 0.0 for value in train.answer_target) or not any(
        value > 0.0 for value in train.navigation_target
    ):
        raise ValueError(
            "Training supervision has no positive answer or navigation examples; adjust candidate budgets."
        )

    train_scalars = np.asarray(train.scalars, dtype=np.float32)
    scalar_mean = train_scalars.mean(axis=0)
    scalar_std = train_scalars.std(axis=0)
    scalar_std[scalar_std < 1e-5] = 1.0
    train_dataset = train.tensors(scalar_mean, scalar_std)
    dev_dataset = dev.tensors(scalar_mean, scalar_std)
    embedding_dim = int(np.asarray(train.query[0]).shape[0])
    scalar_dim = int(train_scalars.shape[1])
    model_config = {
        "embedding_dim": embedding_dim,
        "scalar_dim": scalar_dim,
        "hidden_dim": args.hidden_dim,
    }
    model = DualStateValueNetwork(**model_config).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay
    )
    loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
    history: list[dict[str, Any]] = []
    best_score = -1.0
    best_epoch = -1
    best_state: dict[str, torch.Tensor] | None = None
    training_started = time.perf_counter()

    for epoch in range(1, args.epochs + 1):
        model.train()
        losses: list[float] = []
        answer_losses: list[float] = []
        navigation_losses: list[float] = []
        for query, node, evidence, navigation, scalars, answer_target, navigation_target in loader:
            optimizer.zero_grad(set_to_none=True)
            answer_logits, navigation_logits = model(
                query.to(device),
                node.to(device),
                evidence.to(device),
                navigation.to(device),
                scalars.to(device),
            )
            answer_target = answer_target.to(device)
            navigation_target = navigation_target.to(device)
            answer_weights = 1.0 + 9.0 * (answer_target > 0.0).float()
            navigation_weights = 1.0 + 19.0 * (navigation_target > 0.0).float()
            loss_answer = (
                answer_weights * (torch.sigmoid(answer_logits) - answer_target).square()
            ).mean()
            loss_navigation = (
                navigation_weights
                * (torch.sigmoid(navigation_logits) - navigation_target).square()
            ).mean()
            loss = loss_answer + loss_navigation
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            losses.append(float(loss.detach().cpu()))
            answer_losses.append(float(loss_answer.detach().cpu()))
            navigation_losses.append(float(loss_navigation.detach().cpu()))

        dev_scores = _predict(model, dev_dataset, device=device, batch_size=args.batch_size * 2)
        dev_metrics = _label_metrics(
            np.asarray(dev.answer_target, dtype=np.float32),
            np.asarray(dev.navigation_target, dtype=np.float32),
            dev_scores,
        )
        selection_score = float(dev_metrics["answer_average_precision"] or 0.0) + float(
            dev_metrics["navigation_average_precision"] or 0.0
        )
        row = {
            "epoch": epoch,
            "loss": float(np.mean(losses)),
            "answer_loss": float(np.mean(answer_losses)),
            "navigation_loss": float(np.mean(navigation_losses)),
            "selection_score": selection_score,
            "dev": dev_metrics,
        }
        history.append(row)
        print(json.dumps(row, ensure_ascii=False), flush=True)
        if selection_score > best_score:
            best_score = selection_score
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())

    if best_state is None:
        raise RuntimeError("No controller checkpoint was selected")
    model.load_state_dict(best_state)
    train_scores = _predict(model, train_dataset, device=device, batch_size=args.batch_size * 2)
    dev_scores = _predict(model, dev_dataset, device=device, batch_size=args.batch_size * 2)
    final_metrics = {
        "train": _label_metrics(
            np.asarray(train.answer_target, dtype=np.float32),
            np.asarray(train.navigation_target, dtype=np.float32),
            train_scores,
        ),
        "dev": _label_metrics(
            np.asarray(dev.answer_target, dtype=np.float32),
            np.asarray(dev.navigation_target, dtype=np.float32),
            dev_scores,
        ),
    }
    checkpoint_path = args.output_root / "controller.pt"
    torch.save(
        {
            "model_config": model_config,
            "model_state_dict": best_state,
            "scalar_mean": scalar_mean,
            "scalar_std": scalar_std,
            "metadata": {
                "method": "Navigation Evidence Controller",
                "method_id": "dmr_dual_state",
                "seed": seed,
                "train_domains": args.train_domains,
                "dev_domains": args.dev_domains,
                "initial_candidates": args.initial_candidates,
                "expand_anchors": args.expand_anchors,
                "expansion_size": args.expansion_size,
                "support_threshold": args.support_threshold,
                "navigation_margin": args.navigation_margin,
                "exploration_cost": args.exploration_cost,
                "minimum_gain": args.minimum_gain,
                "trajectory_steps": args.trajectory_steps,
                "best_epoch": best_epoch,
            },
        },
        checkpoint_path,
    )
    manifest = {
        "status": "complete",
        "method": "Navigation Evidence Controller",
        "method_id": "dmr_dual_state",
        "checkpoint": str(checkpoint_path),
        "seed": seed,
        "single_seed_override": bool(config["experiment"]["single_seed_override"]),
        "external_review": False,
        "device": str(device),
        "train_domains": args.train_domains,
        "dev_domains": args.dev_domains,
        "qtypes": args.qtypes or "all",
        "hyperparameters": {
            "initial_candidates": args.initial_candidates,
            "expand_anchors": args.expand_anchors,
            "expansion_size": args.expansion_size,
            "support_threshold": args.support_threshold,
            "navigation_margin": args.navigation_margin,
            "exploration_cost": args.exploration_cost,
            "minimum_gain": args.minimum_gain,
            "trajectory_steps": args.trajectory_steps,
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "hidden_dim": args.hidden_dim,
            "learning_rate": args.learning_rate,
            "weight_decay": args.weight_decay,
        },
        "best_epoch": best_epoch,
        "best_selection_score": best_score,
        "training_runtime_seconds": time.perf_counter() - training_started,
        "metrics": final_metrics,
        "domains": domain_reports,
        "history": history,
        "evidence_contract": {
            "labels": "training-only deterministic answer-support and one-step graph-unlock labels",
            "inference_gold_access": False,
            "inference_generative_calls": 0,
            "graph_fields": ["content", "author", "role", "timestamp", "reply_to", "msg_node", "_channel"],
        },
    }
    (args.output_root / "training_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps({"checkpoint": str(checkpoint_path), "metrics": final_metrics}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
