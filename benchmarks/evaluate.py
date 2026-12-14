"""Unified evaluation entry point for HyPIC across all supported hybrid models."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _preparse_gpus() -> None:
    """Allow optional --gpus CLI flag before importing torch, while respecting CUDA_VISIBLE_DEVICES."""
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--gpus", type=str, default=None)
    known, _ = parser.parse_known_args()
    if known.gpus is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = known.gpus


_preparse_gpus()

import torch

from benchmarks.dataset import DataLoader
from hypic import (
    SUPPORTED_MODELS,
    HyPIC,
    create_dynamic_cache,
    detect_model_type,
    load_model_and_tokenizer,
)


def best_score(pred_text: str, answers: List[str], metric_fn, tokenizer) -> float:
    try:
        return max(float(metric_fn(pred_text, a, tokenizer)) for a in answers)
    except Exception:
        return 0.0


def safe_mean(values: List[float]) -> float:
    if not values:
        return 0.0
    return float(torch.tensor(values).mean().item())


def _pin_cpu(val: Any) -> Any:
    if isinstance(val, tuple):
        return tuple(_pin_cpu(v) for v in val)
    if val.numel() == 0:
        return torch.empty(val.shape, dtype=val.dtype, device="cpu")
    src = val.detach().contiguous()
    if src.device.type == "cpu":
        return src.pin_memory() if torch.cuda.is_available() and not src.is_pinned() else src
    dst = torch.empty(src.shape, dtype=src.dtype, device="cpu", pin_memory=torch.cuda.is_available())
    dst.copy_(src, non_blocking=torch.cuda.is_available())
    if torch.cuda.is_available():
        torch.cuda.current_stream(src.device).synchronize()
    return dst


def _to_dev(val: Any, device: torch.device) -> Any:
    if isinstance(val, tuple):
        return tuple(_to_dev(v, device) for v in val)
    if val.device.type == "cpu" and not val.is_contiguous():
        val = val.contiguous()
    return val.to(device=device, non_blocking=val.is_pinned())


def _get_layer_partition(model: Any, model_type: str) -> Tuple[List[int], List[int]]:
    """Return ``(ssm_layer_indices, attn_layer_indices)`` for baseline state-merging methods."""
    if model_type == "kimi_linear":
        n = model.model.config.num_hidden_layers
        ssm = [i for i in range(n) if model.model.layers[i].is_linear_attn]
        attn = [i for i in range(n) if not model.model.layers[i].is_linear_attn]
        return ssm, attn
    if model_type == "nemotron_h":
        n = model.config.num_hidden_layers
        ssm = [i for i in range(n) if model.model.layers[i].block_type == "mamba"]
        attn = [i for i in range(n) if model.model.layers[i].block_type == "attention"]
        return ssm, attn
    n = model.config.text_config.num_hidden_layers
    types = [model.model.language_model.layers[i].layer_type for i in range(n)]
    ssm = [i for i, t in enumerate(types) if t == "linear_attention"]
    attn = [i for i, t in enumerate(types) if t == "full_attention"]
    return ssm, attn


def _get_recurrent_dict(cache: Any, model_type: str):
    return cache.ssm_states if model_type == "nemotron_h" else cache.recurrent_states


def _compute_chunk_decay(model: Any, doc_cache: Any, layer_idx: int, model_type: str, target_device: torch.device) -> torch.Tensor:
    if model_type == "kimi_linear":
        g = doc_cache.decays[layer_idx].to(target_device)
        return torch.exp(g.sum(dim=0))[None, :, None].to(model.dtype)
    if model_type == "nemotron_h":
        dt_sum = doc_cache.decay[layer_idx].to(target_device)[0].sum(dim=0)
        layer_mixer = model.model.layers[layer_idx].mixer
        A = -torch.exp(layer_mixer.A_log.float()).to(target_device)
        A = A[:, None, None].expand(layer_mixer.num_heads, layer_mixer.head_dim, layer_mixer.ssm_state_size)
        dt_sum_expanded = dt_sum.unsqueeze(1).expand(-1, layer_mixer.head_dim)
        return torch.exp(dt_sum_expanded[..., None] * A).to(model.dtype)[None]
    dt_sum = doc_cache.decay[layer_idx].to(target_device)[0].sum(dim=0)
    layer_mixer = model.model.language_model.layers[layer_idx].linear_attn
    A = -torch.exp(layer_mixer.A_log.float()).to(target_device)
    if dt_sum.dim() == 0:
        dt_sum = dt_sum.unsqueeze(0)
    if dt_sum.dim() == 1:
        dt_sum = dt_sum.unsqueeze(0)
    decay = torch.exp(dt_sum * A.unsqueeze(0))[:, :, None, None].to(model.dtype)
    return decay[None]


def build_segment_ids(
    loader: DataLoader, tokenizer: Any, model: Any, idx: int
) -> Tuple[torch.Tensor, List[torch.Tensor], torch.Tensor]:
    doc_prompts, q_prompt, _ = loader[idx]
    all_chunks = [loader.system_prompt_template] + doc_prompts + [q_prompt]
    prompt_str = tokenizer.apply_chat_template(
        conversation=[{"role": "user", "content": "<SEP>".join(all_chunks)}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    all_chunks = prompt_str.split("<SEP>")

    system_ids = tokenizer(all_chunks[0], return_tensors="pt", add_special_tokens=False).input_ids.to(model.device)
    doc_ids_list = [
        tokenizer(d, return_tensors="pt", add_special_tokens=False).input_ids.to(model.device)
        for d in all_chunks[1:-1]
    ]
    question_ids = tokenizer(all_chunks[-1], return_tensors="pt", add_special_tokens=False).input_ids.to(model.device)
    return system_ids, doc_ids_list, question_ids


@torch.no_grad()
def run_segment(model: Any, cache: Any, start_pos: int, input_ids: torch.Tensor) -> int:
    seg_len = int(input_ids.shape[1])
    if seg_len <= 0:
        return start_pos
    cache_position = torch.arange(start_pos, start_pos + seg_len, device=model.device)
    model(input_ids=input_ids, past_key_values=cache, cache_position=cache_position, use_cache=True)
    return start_pos + seg_len


@torch.no_grad()
def prefill_question_and_get_first_token(
    model: Any, cache: Any, start_pos: int, question_ids: torch.Tensor
) -> Tuple[int, torch.Tensor]:
    q_len = int(question_ids.shape[1])
    if q_len <= 0:
        raise ValueError("question_ids must contain at least one token")
    cache_position = torch.arange(start_pos, start_pos + q_len, device=model.device)
    out = model(input_ids=question_ids, past_key_values=cache, cache_position=cache_position, use_cache=True)
    first_token = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
    return start_pos + q_len, first_token


@torch.no_grad()
def generate_from_cache(
    model: Any,
    tokenizer: Any,
    cache: Any,
    full_input_ids: torch.Tensor,
    prompt_total_len: int,
    max_new_tokens: int,
    model_type: str,
) -> List[int]:
    if max_new_tokens <= 0:
        return []
    out_ids: List[int] = [full_input_ids[0, -1].item()]
    if max_new_tokens == 1:
        return out_ids

    cache_position = torch.arange(prompt_total_len, full_input_ids.shape[-1], device=model.device)
    gen_kwargs: Dict[str, Any] = {
        "input_ids": full_input_ids,
        "max_new_tokens": max_new_tokens - 1,
        "do_sample": False,
        "use_cache": True,
        "past_key_values": cache,
        "cache_position": cache_position,
    }
    if model_type != "nemotron_h":
        gen_kwargs["attention_mask"] = torch.ones_like(full_input_ids)
        gen_kwargs["pad_token_id"] = tokenizer.eos_token_id

    generated = model.generate(**gen_kwargs)
    if generated.shape[1] > 1:
        out_ids.extend(generated[0, full_input_ids.shape[-1] :].tolist())
    return out_ids


@torch.no_grad()
def infer_full_recompute(
    model: Any,
    tokenizer: Any,
    model_type: str,
    system_ids: torch.Tensor,
    doc_ids_list: List[torch.Tensor],
    question_ids: torch.Tensor,
    max_new_tokens: int,
) -> Tuple[str, float]:
    cache = create_dynamic_cache(model)
    time0 = time.perf_counter()
    all_chunks = [system_ids] + doc_ids_list + [question_ids[:, :-1]]
    seq_len = run_segment(model, cache, 0, torch.cat(all_chunks, dim=1))
    seq_len, first_token = prefill_question_and_get_first_token(model, cache, seq_len, question_ids[:, -1:])
    time1 = time.perf_counter()
    full_input_ids = torch.cat([system_ids] + doc_ids_list + [question_ids, first_token], dim=1)
    out_ids = generate_from_cache(model, tokenizer, cache, full_input_ids, seq_len, max_new_tokens, model_type)
    return tokenizer.decode(out_ids, skip_special_tokens=True), time1 - time0


@torch.no_grad()
def infer_hypic(
    model: Any,
    tokenizer: Any,
    model_type: str,
    helper: HyPIC,
    system_ids: torch.Tensor,
    doc_ids_list: List[torch.Tensor],
    question_ids: torch.Tensor,
    max_new_tokens: int,
) -> Tuple[str, float]:
    cache = create_dynamic_cache(model)
    seq_len = run_segment(model, cache, 0, system_ids)
    remain_chunks = doc_ids_list + [question_ids[:, :-1]]
    offline_docs = helper.offline_precompute_batched(remain_chunks)
    time0 = time.perf_counter()
    cache = helper.online_inference_batched(cache, seq_len, offline_docs, remain_chunks)
    for doc in remain_chunks:
        seq_len += int(doc.shape[-1])
    seq_len, first_token = prefill_question_and_get_first_token(model, cache, seq_len, question_ids[:, -1:])
    time1 = time.perf_counter()
    full_input_ids = torch.cat([system_ids] + doc_ids_list + [question_ids, first_token], dim=1)
    out_ids = generate_from_cache(model, tokenizer, cache, full_input_ids, seq_len, max_new_tokens, model_type)
    return tokenizer.decode(out_ids, skip_special_tokens=True), time1 - time0


@torch.no_grad()
def infer_average(
    model: Any,
    tokenizer: Any,
    model_type: str,
    system_ids: torch.Tensor,
    doc_ids_list: List[torch.Tensor],
    question_ids: torch.Tensor,
    max_new_tokens: int,
) -> Tuple[str, float]:
    ssm_layers, attn_layers = _get_layer_partition(model, model_type)
    cache = create_dynamic_cache(model)
    seq_len = run_segment(model, cache, 0, system_ids)
    all_chunks = doc_ids_list + [question_ids[:, :-1]]

    offline_caches = []
    for doc_ids in all_chunks:
        doc_cache = create_dynamic_cache(model)
        run_segment(model, doc_cache, 0, doc_ids)
        doc_rec = _get_recurrent_dict(doc_cache, model_type)
        for l in ssm_layers:
            doc_rec[l] = _pin_cpu(doc_rec[l])
            doc_cache.conv_states[l] = _pin_cpu(doc_cache.conv_states[l])
        for l in attn_layers:
            doc_cache.key_cache[l] = _pin_cpu(doc_cache.key_cache[l])
            doc_cache.value_cache[l] = _pin_cpu(doc_cache.value_cache[l])
        offline_caches.append(doc_cache)

    time0 = time.perf_counter()
    cache_rec = _get_recurrent_dict(cache, model_type)
    for i, doc_cache in enumerate(offline_caches):
        doc_rec = _get_recurrent_dict(doc_cache, model_type)
        for l in ssm_layers:
            dev = cache_rec[l].device
            cache_rec[l] = cache_rec[l] + _to_dev(doc_rec[l], dev)
            if i == len(all_chunks) - 1:
                cache.conv_states[l] = _to_dev(doc_cache.conv_states[l], dev)
        for l in attn_layers:
            dev = cache.key_cache[l].device
            cache.key_cache[l] = torch.cat([cache.key_cache[l], _to_dev(doc_cache.key_cache[l], dev)], dim=2)
            cache.value_cache[l] = torch.cat([cache.value_cache[l], _to_dev(doc_cache.value_cache[l], dev)], dim=2)
        seq_len += int(all_chunks[i].shape[1])

    for l in ssm_layers:
        cache_rec[l] = cache_rec[l] / (len(all_chunks) + 1)

    seq_len, first_token = prefill_question_and_get_first_token(model, cache, seq_len, question_ids[:, -1:])
    time1 = time.perf_counter()
    full_input_ids = torch.cat([system_ids] + doc_ids_list + [question_ids, first_token], dim=1)
    out_ids = generate_from_cache(model, tokenizer, cache, full_input_ids, seq_len, max_new_tokens, model_type)
    return tokenizer.decode(out_ids, skip_special_tokens=True), time1 - time0


@torch.no_grad()
def infer_a_decay(
    model: Any,
    tokenizer: Any,
    model_type: str,
    system_ids: torch.Tensor,
    doc_ids_list: List[torch.Tensor],
    question_ids: torch.Tensor,
    max_new_tokens: int,
) -> Tuple[str, float]:
    ssm_layers, attn_layers = _get_layer_partition(model, model_type)
    cache = create_dynamic_cache(model)
    seq_len = run_segment(model, cache, 0, system_ids)
    all_chunks = doc_ids_list + [question_ids[:, :-1]]

    offline_caches = []
    for doc_ids in all_chunks:
        doc_cache = create_dynamic_cache(model)
        run_segment(model, doc_cache, 0, doc_ids)
        doc_rec = _get_recurrent_dict(doc_cache, model_type)
        for l in ssm_layers:
            doc_rec[l] = _pin_cpu(doc_rec[l])
            doc_cache.conv_states[l] = _pin_cpu(doc_cache.conv_states[l])
            if model_type == "kimi_linear":
                doc_cache.decays[l] = _pin_cpu(doc_cache.decays[l])
            else:
                doc_cache.decay[l] = _pin_cpu(doc_cache.decay[l])
        for l in attn_layers:
            doc_cache.key_cache[l] = _pin_cpu(doc_cache.key_cache[l])
            doc_cache.value_cache[l] = _pin_cpu(doc_cache.value_cache[l])
        offline_caches.append(doc_cache)

    time0 = time.perf_counter()
    cache_rec = _get_recurrent_dict(cache, model_type)
    for i, doc_cache in enumerate(offline_caches):
        doc_rec = _get_recurrent_dict(doc_cache, model_type)
        for l in ssm_layers:
            dev = cache_rec[l].device
            decay = _compute_chunk_decay(model, doc_cache, l, model_type, dev)
            cache_rec[l] = _to_dev(doc_rec[l], dev) + decay * cache_rec[l]
            if i == len(offline_caches) - 1:
                cache.conv_states[l] = _to_dev(doc_cache.conv_states[l], dev)
        for l in attn_layers:
            dev = cache.key_cache[l].device
            cache.key_cache[l] = torch.cat([cache.key_cache[l], _to_dev(doc_cache.key_cache[l], dev)], dim=2)
            cache.value_cache[l] = torch.cat([cache.value_cache[l], _to_dev(doc_cache.value_cache[l], dev)], dim=2)
        seq_len += int(all_chunks[i].shape[1])

    seq_len, first_token = prefill_question_and_get_first_token(model, cache, seq_len, question_ids[:, -1:])
    time1 = time.perf_counter()
    full_input_ids = torch.cat([system_ids] + doc_ids_list + [question_ids, first_token], dim=1)
    out_ids = generate_from_cache(model, tokenizer, cache, full_input_ids, seq_len, max_new_tokens, model_type)
    return tokenizer.decode(out_ids, skip_special_tokens=True), time1 - time0


def run_single_eval(
    model: Any,
    tokenizer: Any,
    model_type: str,
    loader: DataLoader,
    algo: str,
    start: int,
    end: int,
    anchor_k: int | None = None,
) -> Dict[str, Any]:
    if algo == "hypic":
        if anchor_k is None:
            raise ValueError(f"anchor_k must be provided for {algo} evaluation")
        helper = HyPIC(model=model, anchor_window_k=anchor_k)
    else:
        helper = None

    scores: List[float] = []
    samples: List[Dict[str, Any]] = []

    progress = tqdm(
        range(start, end),
        desc=f"{model_type}/{loader.dataset}/{algo}",
        unit="sample",
    )
    for idx in progress:
        system_ids, doc_ids_list, question_ids = build_segment_ids(loader, tokenizer, model, idx)
        _, _, answers = loader[idx]

        if algo == "full_recompute":
            pred, ttft = infer_full_recompute(
                model, tokenizer, model_type, system_ids, doc_ids_list, question_ids, loader.max_tokens
            )
        elif algo == "hypic":
            pred, ttft = infer_hypic(
                model,
                tokenizer,
                model_type,
                helper,
                system_ids,
                doc_ids_list,
                question_ids,
                loader.max_tokens,
            )
        elif algo == "average":
            pred, ttft = infer_average(
                model, tokenizer, model_type, system_ids, doc_ids_list, question_ids, loader.max_tokens
            )
        elif algo == "a_decay":
            pred, ttft = infer_a_decay(
                model, tokenizer, model_type, system_ids, doc_ids_list, question_ids, loader.max_tokens
            )
        else:
            raise ValueError(f"Unsupported algorithm: {algo}")

        score = best_score(pred, answers, loader.metric, tokenizer)
        scores.append(score)
        samples.append({"idx": idx, "pred": pred, "ttft": ttft, "score": score})

    result: Dict[str, Any] = {
        "model_type": model_type,
        "dataset": loader.dataset,
        "algo": algo,
        "sample_count": len(samples),
        "start_idx": start,
        "end_idx": end - 1,
        "mean_score": safe_mean(scores),
        "mean_ttft": safe_mean([s["ttft"] for s in samples]),
        "samples": samples,
    }
    if anchor_k is not None:
        result["anchor_k"] = anchor_k
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Unified HyPIC Evaluation")
    parser.add_argument("--model_id", type=str, required=True, help="Local model path or HuggingFace model ID")
    parser.add_argument(
        "--model_type",
        type=str,
        default="auto",
        help=f"Model family ('auto' or one of: {', '.join(SUPPORTED_MODELS)})",
    )
    parser.add_argument("--dataset", type=str, default="hotpotqa")
    parser.add_argument("--k", type=int, default=5, help="Number of retrieved context chunks per sample")
    parser.add_argument("--max_examples", type=int, default=200)
    parser.add_argument("--start_idx", type=int, default=0)
    parser.add_argument("--anchor_k", type=int, default=64, help="Anchor window length K")
    parser.add_argument(
        "--eval_algo",
        type=str,
        default="hypic",
        choices=["full_recompute", "hypic", "average", "a_decay"],
    )
    parser.add_argument(
        "--config",
        type=str,
        default=str(Path(__file__).resolve().parent / "config.json"),
        help="Path to dataset configuration JSON",
    )
    parser.add_argument("--data_dir", type=str, default=None, help="Optional directory overriding dataset file dir")
    parser.add_argument("--gpus", type=str, default=None, help="Comma-separated GPU IDs (sets CUDA_VISIBLE_DEVICES)")
    parser.add_argument("--output", type=str, default=None, help="Optional JSON file path to save evaluation results")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        config = json.load(f)

    if args.dataset not in config["datasets"]:
        raise ValueError(f"Dataset '{args.dataset}' not found in {args.config}")

    print(f"Loading model: {args.model_id} (model_type={args.model_type})")
    model, tokenizer, resolved_model_type = load_model_and_tokenizer(
        model_id=args.model_id,
        model_type=args.model_type,
    )
    assert detect_model_type(model) == resolved_model_type

    loader = DataLoader(
        args.dataset,
        config["datasets"][args.dataset],
        k=args.k,
        data_dir=args.data_dir,
    )
    total_n = len(loader)
    if total_n == 0:
        raise ValueError(f"Dataset is empty: {args.dataset}")

    start = max(0, int(args.start_idx))
    end = min(total_n, start + int(args.max_examples))
    if start >= end:
        raise ValueError(
            f"Invalid range for {args.dataset}: start_idx={start}, "
            f"max_examples={args.max_examples}, dataset_size={total_n}"
        )

    algo = args.eval_algo
    anchor_k = args.anchor_k if algo == "hypic" else None

    print("=" * 80)
    print(
        f"Model: {resolved_model_type} | Dataset: {args.dataset} | algo: {algo} | "
        f"anchor_k: {anchor_k} | evaluating idx {start}..{end - 1}"
    )

    run_result = run_single_eval(
        model=model,
        tokenizer=tokenizer,
        model_type=resolved_model_type,
        loader=loader,
        algo=algo,
        start=start,
        end=end,
        anchor_k=anchor_k,
    )

    print("=" * 80)
    if anchor_k is not None:
        print(
            f"Summary | model={resolved_model_type} dataset={args.dataset} algo={algo} "
            f"anchor_k={anchor_k} mean_score={run_result['mean_score']:.6f} "
            f"mean_ttft={run_result['mean_ttft']:.3f}s"
        )
    else:
        print(
            f"Summary | model={resolved_model_type} dataset={args.dataset} algo={algo} "
            f"mean_score={run_result['mean_score']:.6f} mean_ttft={run_result['mean_ttft']:.3f}s"
        )

    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(run_result, f, ensure_ascii=False, indent=2)
        print(f"Saved evaluation results to {out_path}")


if __name__ == "__main__":
    main()
