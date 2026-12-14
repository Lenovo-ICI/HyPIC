"""HyPIC engine for Kimi-Linear (KDA + MLA hybrid architecture)."""

from __future__ import annotations

from typing import Any, Dict, List

import torch

from ...engine import ChainedLayerPrefetcher, HyPIC
from .modeling_kimi import KimiDynamicCache, KimiLinearForCausalLM


class KimiLinearHyPIC(HyPIC):
    def __init__(
        self,
        model: KimiLinearForCausalLM,
        anchor_window_k: int = 32,
        anchor_head_ratio: float = 0.5,
        **_: Any,
    ):
        self.model = model
        self.config = model.model.config
        self.anchor_window_k = int(anchor_window_k)
        self.anchor_head_ratio = float(anchor_head_ratio)
        if not (0.0 <= self.anchor_head_ratio <= 1.0):
            raise ValueError(f"anchor_head_ratio must be in [0, 1], got {self.anchor_head_ratio}")
        self.device = model.device
        self.num_layers = int(model.model.config.num_hidden_layers)
        self.is_linear_layer = [
            model.model.layers[i].is_linear_attn for i in range(self.num_layers)
        ]
        self.layer_kinds = ["ssm" if is_lin else "attn" for is_lin in self.is_linear_layer]

    def _zero_recurrent_state(self, layer_idx: int, device: torch.device | None = None) -> torch.Tensor:
        layer_mixer = self.model.model.layers[layer_idx].self_attn
        return torch.zeros(
            (1, layer_mixer.num_heads, layer_mixer.head_dim, layer_mixer.head_dim),
            dtype=torch.float32,
            device=device or self.device,
        )

    def _zero_conv_state(
        self, layer_idx: int, device: torch.device | None = None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        layer_mixer = self.model.model.layers[layer_idx].self_attn
        dev = device or self.device
        shape = (1, layer_mixer.head_dim * layer_mixer.num_heads, layer_mixer.conv_size)
        return (
            torch.zeros(shape, dtype=self.model.dtype, device=dev),
            torch.zeros(shape, dtype=self.model.dtype, device=dev),
            torch.zeros(shape, dtype=self.model.dtype, device=dev),
        )

    def _cum_decay_shape(self, layer_idx: int) -> tuple[int, ...]:
        layer_mixer = self.model.model.layers[layer_idx].self_attn
        return (layer_mixer.num_heads, layer_mixer.head_dim)

    def _empty_decay_segment(self, layer_idx: int, device: torch.device | None = None) -> torch.Tensor:
        layer_mixer = self.model.model.layers[layer_idx].self_attn
        return torch.zeros(
            (0, layer_mixer.num_heads, layer_mixer.head_dim), dtype=torch.float32, device=device or self.device
        )

    def _slice_or_empty_decay(self, decay: torch.Tensor, start: int, end: int, layer_idx: int) -> torch.Tensor:
        if end <= start:
            return self._empty_decay_segment(layer_idx, device=decay.device)
        return decay[start:end]

    def _get_layer_device(self, layer_idx: int) -> torch.device:
        layer = self.model.model.layers[layer_idx]
        return next(layer.parameters()).device

    def _resolve_layer_devices(self) -> List[torch.device]:
        return [self._get_layer_device(i) for i in range(self.num_layers)]

    def _build_virtual_windows(
        self,
        offline_caches: List[dict],
        doc_ids_list: List[torch.Tensor],
    ) -> List[Dict[str, Any]]:
        attn_layers = [i for i, is_lin in enumerate(self.is_linear_layer) if not is_lin]
        windows: List[Dict[str, Any]] = []
        pending_tail_tokens: torch.Tensor | None = None
        pending_lmk_ssm: Dict[int, torch.Tensor | None] | None = None
        pending_lmk_conv: Dict[int, Any] | None = None

        for offline, doc_ids in zip(offline_caches, doc_ids_list):
            anchor_len = int(offline["anchor_k"])
            lmk = int(offline["lmk"])

            prefix_tokens = doc_ids[:, :anchor_len]
            if pending_tail_tokens is None:
                window_tokens = prefix_tokens
            else:
                window_tokens = torch.cat([pending_tail_tokens, prefix_tokens], dim=-1)

            if "ref_mid_keys" in offline:
                mid_keys = offline["ref_mid_keys"]
                mid_values = offline["ref_mid_values"]
            else:
                mid_keys = {
                    l: self._slice_or_empty_kv(offline["ref_full_keys"][l], anchor_len, lmk)
                    for l in attn_layers
                }
                mid_values = {
                    l: self._slice_or_empty_kv(offline["ref_full_values"][l], anchor_len, lmk)
                    for l in attn_layers
                }

            window_anchor_len = int(window_tokens.shape[-1])
            windows.append(
                {
                    "input_ids": window_tokens,
                    "doc_len": window_anchor_len + max(lmk - anchor_len, 0),
                    "anchor_k": window_anchor_len,
                    "ref_k_ssm_states": offline["ref_k_ssm_states"],
                    "ref_end_ssm_states": offline["ref_lmk_ssm_states"],
                    "ref_end_conv_states": offline["ref_lmk_conv_states"],
                    "cum_decay": offline["cum_decay"],
                    "decay_anchor": offline.get("decay_anchor"),
                    "ref_mid_keys": mid_keys,
                    "ref_mid_values": mid_values,
                }
            )

            pending_tail_tokens = doc_ids[:, lmk:]
            pending_lmk_ssm = offline["ref_lmk_ssm_states"]
            pending_lmk_conv = offline["ref_lmk_conv_states"]

        if pending_tail_tokens is not None and int(pending_tail_tokens.shape[-1]) > 0:
            tail_len = int(pending_tail_tokens.shape[-1])
            windows.append(
                {
                    "input_ids": pending_tail_tokens,
                    "doc_len": tail_len,
                    "anchor_k": tail_len,
                    "ref_k_ssm_states": pending_lmk_ssm,
                    "ref_end_ssm_states": pending_lmk_ssm,
                    "ref_end_conv_states": pending_lmk_conv,
                    "cum_decay": None,
                    "decay_anchor": None,
                    "ref_mid_keys": None,
                    "ref_mid_values": None,
                }
            )

        return windows

    @torch.no_grad()
    def offline_precompute_batched(self, doc_ids_list: List[torch.Tensor]) -> List[Dict[str, Any]]:
        batch_size = len(doc_ids_list)
        if batch_size == 0:
            return []

        tail_window = self.anchor_window_k
        head_window = self.anchor_window_k
        anchor_k_list = [min(head_window, int(doc.shape[1])) for doc in doc_ids_list]
        lmk_list = [
            max(anchor_k, int(doc.shape[1]) - min(tail_window, int(doc.shape[1])))
            for doc, anchor_k in zip(doc_ids_list, anchor_k_list)
        ]
        seq_len_list = [int(doc.shape[1]) for doc in doc_ids_list]

        def run_left_padded_prefix_batch(prefix_len_list: List[int]) -> KimiDynamicCache:
            cache = KimiDynamicCache(self.config)
            max_prefix = max(prefix_len_list) if prefix_len_list else 0
            if max_prefix <= 0:
                return cache

            padded_inputs = []
            attention_masks = []
            for doc_ids, cur_prefix_len in zip(doc_ids_list, prefix_len_list):
                valid_ids = doc_ids[:, :cur_prefix_len]
                pad_len = max_prefix - cur_prefix_len
                if pad_len > 0:
                    pad_ids = torch.zeros((1, pad_len), dtype=doc_ids.dtype, device=doc_ids.device)
                    padded = torch.cat([pad_ids, valid_ids], dim=1)
                    mask = torch.cat(
                        [
                            torch.zeros((1, pad_len), dtype=torch.long, device=doc_ids.device),
                            torch.ones((1, cur_prefix_len), dtype=torch.long, device=doc_ids.device),
                        ],
                        dim=1,
                    )
                else:
                    padded = valid_ids
                    mask = torch.ones((1, cur_prefix_len), dtype=torch.long, device=doc_ids.device)
                padded_inputs.append(padded)
                attention_masks.append(mask)

            batch_inputs = torch.cat(padded_inputs, dim=0)
            batch_masks = torch.cat(attention_masks, dim=0)
            cache_position = torch.arange(0, max_prefix, device=self.device)
            self.model(
                input_ids=batch_inputs,
                attention_mask=batch_masks,
                past_key_values=cache,
                cache_position=cache_position,
                use_cache=True,
            )
            return cache

        def extract_left_padded_decay(decay_tensor: torch.Tensor, valid_len: int, layer_idx: int) -> torch.Tensor:
            if valid_len <= 0:
                return self._empty_decay_segment(layer_idx)
            return decay_tensor[-valid_len:]

        def extract_left_padded_mid_kv(cache_tensor: torch.Tensor, valid_lmk: int, anchor_k: int) -> torch.Tensor:
            if valid_lmk <= anchor_k or cache_tensor is None:
                return cache_tensor[:, :, :0, :] if cache_tensor is not None else torch.empty(0)
            return cache_tensor[:, :, -valid_lmk:, :][:, :, anchor_k:valid_lmk, :]

        head_cache = run_left_padded_prefix_batch(anchor_k_list)
        lmk_cache = run_left_padded_prefix_batch(lmk_list)

        results: List[Dict[str, Any]] = []
        for i in range(batch_size):
            seq_len = seq_len_list[i]
            anchor_k = anchor_k_list[i]
            lmk = lmk_list[i]
            res: Dict[str, Any] = {
                "seq_len": seq_len,
                "anchor_k": anchor_k,
                "lmk": lmk,
                "ref_k_ssm_states": {},
                "ref_lmk_ssm_states": {},
                "ref_lmk_conv_states": {},
                "decay_anchor": {},
                "cum_decay": {},
                "ref_mid_keys": {},
                "ref_mid_values": {},
            }
            for layer_idx in range(self.num_layers):
                if self.is_linear_layer[layer_idx]:
                    res["ref_k_ssm_states"][layer_idx] = (
                        head_cache.recurrent_states[layer_idx][i : i + 1] if anchor_k > 0 else None
                    )
                    res["ref_lmk_ssm_states"][layer_idx] = (
                        lmk_cache.recurrent_states[layer_idx][i : i + 1] if lmk > 0 else None
                    )
                    res["ref_lmk_conv_states"][layer_idx] = (
                        (
                            lmk_cache.conv_states[layer_idx][0][i : i + 1],
                            lmk_cache.conv_states[layer_idx][1][i : i + 1],
                            lmk_cache.conv_states[layer_idx][2][i : i + 1],
                        )
                        if lmk > 0
                        else None
                    )
                    res["decay_anchor"][layer_idx] = (
                        extract_left_padded_decay(head_cache.decays[layer_idx][i], anchor_k, layer_idx)
                        if (anchor_k > 0 and head_cache.decays[layer_idx] is not None)
                        else self._empty_decay_segment(layer_idx)
                    )
                    if lmk > anchor_k:
                        decay_lmk = extract_left_padded_decay(lmk_cache.decays[layer_idx][i], lmk, layer_idx)
                        res["cum_decay"][layer_idx] = self._slice_or_empty_decay(
                            decay_lmk, anchor_k, lmk, layer_idx
                        ).sum(dim=0)
                    else:
                        res["cum_decay"][layer_idx] = torch.zeros(
                            self._cum_decay_shape(layer_idx), dtype=torch.float32, device="cpu"
                        )
                else:
                    if lmk > anchor_k and lmk_cache.key_cache[layer_idx] is not None:
                        res["ref_mid_keys"][layer_idx] = extract_left_padded_mid_kv(
                            lmk_cache.key_cache[layer_idx][i : i + 1], lmk, anchor_k
                        )
                        res["ref_mid_values"][layer_idx] = extract_left_padded_mid_kv(
                            lmk_cache.value_cache[layer_idx][i : i + 1], lmk, anchor_k
                        )
                    else:
                        layer_attn = self.model.model.layers[layer_idx].self_attn
                        res["ref_mid_keys"][layer_idx] = torch.empty(
                            (1, layer_attn.num_heads, 0, layer_attn.q_head_dim),
                            dtype=self.model.dtype,
                            device="cpu",
                        )
                        res["ref_mid_values"][layer_idx] = torch.empty(
                            (1, layer_attn.num_heads, 0, layer_attn.v_head_dim),
                            dtype=self.model.dtype,
                            device="cpu",
                        )
            results.append(res)
        return self._pack_and_pin_docs(results)

    @torch.no_grad()
    def online_inference_batched(
        self,
        hist_state: KimiDynamicCache,
        hist_length: int,
        offline_caches: List[dict],
        doc_ids_list: List[torch.Tensor],
        **_: Any,
    ) -> KimiDynamicCache:
        if len(doc_ids_list) == 0:
            return hist_state
        windows = self._build_virtual_windows(offline_caches, doc_ids_list)
        windows = [w for w in windows if int(w["input_ids"].shape[-1]) > 0]

        if len(windows) == 0:
            return hist_state

        window_start = hist_length
        for window in windows:
            window["doc_start"] = window_start
            window_start += int(window["doc_len"])

        max_anchor_len = max(int(window["input_ids"].shape[-1]) for window in windows)
        batch_cache = KimiDynamicCache(self.config)
        batch_cache.is_chained_anchor = True
        batch_cache.offline_docs = windows
        batch_cache.doc_ids_list = [window["input_ids"] for window in windows]

        layer_devices = self._resolve_layer_devices()
        copy_streams = {dev: self._get_copy_stream(dev) for dev in set(layer_devices)}
        prefetcher = ChainedLayerPrefetcher(
            windows=windows,
            layer_kinds=self.layer_kinds,
            layer_devices=layer_devices,
            copy_streams=copy_streams,
            batch_cache=batch_cache,
            hist_state=hist_state,
            ssm_attr="recurrent_states",
            zero_ssm_fn=self._zero_recurrent_state,
            zero_conv_fn=self._zero_conv_state,
            cum_decay_shape_fn=self._cum_decay_shape,
            conv_is_tuple=True,
            need_anchor_decay=True,
            need_last_end_conv=True,
        )
        batch_cache.layer_prefetcher = prefetcher
        prefetcher.prime()

        padded_windows = []
        window_masks = []
        window_position_ids = []
        for window in windows:
            doc = window["input_ids"]
            seq_len = int(doc.shape[-1])
            cur_start = int(window["doc_start"])
            pad_len = max_anchor_len - seq_len
            position_ids = torch.arange(
                cur_start,
                cur_start + seq_len,
                device=doc.device,
                dtype=torch.long,
            ).unsqueeze(0)
            if pad_len > 0:
                pad_tensor = torch.zeros((1, pad_len), dtype=doc.dtype, device=doc.device)
                padded_doc = torch.cat([pad_tensor, doc], dim=1)
                mask = torch.cat(
                    [
                        torch.zeros((1, pad_len), dtype=torch.long, device=doc.device),
                        torch.ones((1, seq_len), dtype=torch.long, device=doc.device),
                    ],
                    dim=1,
                )
                position_ids = torch.cat(
                    [
                        torch.zeros((1, pad_len), dtype=torch.long, device=doc.device),
                        position_ids,
                    ],
                    dim=1,
                )
            else:
                padded_doc = doc
                mask = torch.ones((1, seq_len), dtype=torch.long, device=doc.device)
            padded_windows.append(padded_doc)
            window_masks.append(mask)
            window_position_ids.append(position_ids)

        batch_inputs = torch.cat(padded_windows, dim=0)
        batch_masks = torch.cat(window_masks, dim=0)
        batch_position_ids = torch.cat(window_position_ids, dim=0)
        batch_position = torch.arange(hist_length, hist_length + max_anchor_len, device=self.model.device)
        self.model(
            input_ids=batch_inputs,
            attention_mask=batch_masks,
            position_ids=batch_position_ids,
            past_key_values=batch_cache,
            cache_position=batch_position,
            use_cache=True,
        )

        for layer_idx in range(self.num_layers):
            if self.is_linear_layer[layer_idx]:
                hist_state.recurrent_states[layer_idx] = batch_cache.recurrent_states[layer_idx][:1]
                hist_state.conv_states[layer_idx] = (
                    batch_cache.conv_states[layer_idx][0][:1],
                    batch_cache.conv_states[layer_idx][1][:1],
                    batch_cache.conv_states[layer_idx][2][:1],
                )
            else:
                hist_state.key_cache[layer_idx] = batch_cache.key_cache[layer_idx]
                hist_state.value_cache[layer_idx] = batch_cache.value_cache[layer_idx]
        return hist_state
