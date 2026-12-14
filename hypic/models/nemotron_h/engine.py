"""HyPIC engine for Nemotron-H (Mamba-2 + GQA hybrid architecture)."""

from __future__ import annotations

from typing import Any, Dict, List

import torch

from ...engine import ChainedLayerPrefetcher, HyPIC
from .modeling_nemotron_h import NemotronHForCausalLM, NemotronHHybridDynamicCache


class NemotronHHyPIC(HyPIC):
    def __init__(
        self,
        model: NemotronHForCausalLM,
        anchor_window_k: int = 32,
        **_: Any,
    ):
        self.model = model
        self.config = model.config
        self.anchor_window_k = int(anchor_window_k)
        self.device = model.device
        self.num_layers = int(model.config.num_hidden_layers)
        self.layer_types = [model.model.layers[i].block_type for i in range(self.num_layers)]
        self.layer_kinds = [
            "ssm" if t == "mamba" else ("attn" if t == "attention" else "other")
            for t in self.layer_types
        ]

    @staticmethod
    def _slice_or_empty_decay(decay: torch.Tensor, start: int, end: int) -> torch.Tensor:
        if end <= start:
            return torch.zeros((0, decay.shape[-1]), dtype=decay.dtype, device=decay.device)
        return decay[start:end]

    def _zero_ssm_state(self, layer_idx: int, device: torch.device | None = None) -> torch.Tensor:
        layer_mixer = self.model.model.layers[layer_idx].mixer
        return torch.zeros(
            (1, layer_mixer.num_heads, layer_mixer.head_dim, layer_mixer.ssm_state_size),
            dtype=self.model.dtype,
            device=device or self.device,
        )

    def _zero_conv_state(self, layer_idx: int, device: torch.device | None = None) -> torch.Tensor:
        layer_mixer = self.model.model.layers[layer_idx].mixer
        return torch.zeros(
            (1, layer_mixer.conv_dim, layer_mixer.conv_kernel_size),
            dtype=self.model.dtype,
            device=device or self.device,
        )

    def _cum_decay_shape(self, layer_idx: int) -> tuple[int, ...]:
        layer_mixer = self.model.model.layers[layer_idx].mixer
        return (layer_mixer.num_heads,)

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
        attn_layers = [i for i, t in enumerate(self.layer_types) if t == "attention"]
        windows: List[Dict[str, Any]] = []
        pending_tail_tokens: torch.Tensor | None = None
        pending_lmk_ssm: Dict[int, torch.Tensor | None] | None = None
        pending_lmk_conv: Dict[int, torch.Tensor | None] | None = None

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
        num_docs = len(doc_ids_list)
        if num_docs == 0:
            return []

        tail_window = self.anchor_window_k
        head_window = self.anchor_window_k
        anchor_k_list = [min(head_window, int(doc.shape[1])) for doc in doc_ids_list]
        lmk_list = [
            max(anchor_k, int(doc.shape[1]) - min(tail_window, int(doc.shape[1])))
            for doc, anchor_k in zip(doc_ids_list, anchor_k_list)
        ]
        seq_len_list = [int(doc.shape[1]) for doc in doc_ids_list]

        def run_left_padded_prefix_batch(prefix_len_list: List[int]) -> NemotronHHybridDynamicCache:
            cache = NemotronHHybridDynamicCache(
                self.config, batch_size=num_docs, dtype=self.model.dtype, device=self.device
            )
            max_prefix = max(prefix_len_list) if len(prefix_len_list) > 0 else 0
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

        def extract_left_padded_decay(decay_tensor: torch.Tensor, valid_len: int) -> torch.Tensor:
            if valid_len <= 0:
                return torch.zeros((0, decay_tensor.shape[-1]), dtype=decay_tensor.dtype, device=decay_tensor.device)
            return decay_tensor[-valid_len:]

        def extract_left_padded_mid_kv(cache_tensor: torch.Tensor, valid_lmk: int, anchor_k: int) -> torch.Tensor:
            if valid_lmk <= anchor_k or cache_tensor.shape[-1] == 0:
                return torch.empty(0)
            return cache_tensor[:, :, -valid_lmk:, :][:, :, anchor_k:valid_lmk, :]

        head_cache = run_left_padded_prefix_batch(anchor_k_list)
        lmk_cache = run_left_padded_prefix_batch(lmk_list)

        results: List[Dict[str, Any]] = []
        for i in range(num_docs):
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
            for l in range(self.num_layers):
                if self.layer_types[l] == "mamba":
                    res["ref_k_ssm_states"][l] = (
                        head_cache.ssm_states[l][i : i + 1] if anchor_k > 0 else None
                    )
                    res["ref_lmk_ssm_states"][l] = (
                        lmk_cache.ssm_states[l][i : i + 1] if lmk > 0 else None
                    )
                    res["ref_lmk_conv_states"][l] = (
                        lmk_cache.conv_states[l][i : i + 1] if lmk > 0 else None
                    )
                    res["decay_anchor"][l] = (
                        extract_left_padded_decay(head_cache.decay[l][i], anchor_k)
                        if (anchor_k > 0 and head_cache.decay[l] is not None)
                        else torch.zeros((0, *self._cum_decay_shape(l)), dtype=torch.float32, device="cpu")
                    )
                    if lmk > anchor_k and lmk_cache.decay[l] is not None:
                        decay_lmk = extract_left_padded_decay(lmk_cache.decay[l][i], lmk)
                        res["cum_decay"][l] = self._slice_or_empty_decay(decay_lmk, anchor_k, lmk).sum(dim=0)
                    else:
                        res["cum_decay"][l] = torch.zeros(
                            self._cum_decay_shape(l), dtype=torch.float32, device="cpu"
                        )
                elif self.layer_types[l] == "attention":
                    if lmk > anchor_k and lmk_cache.key_cache[l].shape[-1] > 0:
                        res["ref_mid_keys"][l] = extract_left_padded_mid_kv(
                            lmk_cache.key_cache[l][i : i + 1], lmk, anchor_k
                        )
                        res["ref_mid_values"][l] = extract_left_padded_mid_kv(
                            lmk_cache.value_cache[l][i : i + 1], lmk, anchor_k
                        )
                    else:
                        layer_attn = self.model.model.layers[l].mixer
                        empty_kv = torch.empty(
                            (1, layer_attn.config.num_key_value_heads, 0, layer_attn.head_dim),
                            dtype=self.model.dtype,
                            device="cpu",
                        )
                        res["ref_mid_keys"][l] = empty_kv
                        res["ref_mid_values"][l] = empty_kv
            results.append(res)

        return self._pack_and_pin_docs(results)

    @torch.no_grad()
    def online_inference_batched(
        self,
        hist_state: NemotronHHybridDynamicCache,
        hist_length: int,
        offline_caches: List[dict],
        doc_ids_list: List[torch.Tensor],
        **_: Any,
    ) -> NemotronHHybridDynamicCache:
        if len(doc_ids_list) == 0:
            return hist_state
        windows = self._build_virtual_windows(offline_caches, doc_ids_list)
        windows = [w for w in windows if int(w["input_ids"].shape[-1]) > 0]

        if len(windows) == 0:
            return hist_state

        max_anchor_len = max(int(window["input_ids"].shape[-1]) for window in windows)
        batch_cache = NemotronHHybridDynamicCache(
            self.model.config, batch_size=1, dtype=self.model.dtype, device=self.model.device
        )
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
            ssm_attr="ssm_states",
            zero_ssm_fn=self._zero_ssm_state,
            zero_conv_fn=self._zero_conv_state,
            cum_decay_shape_fn=self._cum_decay_shape,
            conv_is_tuple=False,
            need_anchor_decay=True,
            need_last_end_conv=False,
        )
        batch_cache.layer_prefetcher = prefetcher
        prefetcher.prime()

        padded_windows = []
        window_masks = []
        for window in windows:
            doc = window["input_ids"]
            seq_len = int(doc.shape[-1])
            pad_len = max_anchor_len - seq_len
            if pad_len > 0:
                pad_tensor = torch.zeros((1, pad_len), dtype=doc.dtype, device=doc.device)
                padded_doc = torch.cat([doc, pad_tensor], dim=1)
                mask_real = torch.ones((1, seq_len), dtype=torch.long, device=doc.device)
                mask_pad = torch.zeros((1, pad_len), dtype=torch.long, device=doc.device)
                mask = torch.cat([mask_real, mask_pad], dim=1)
            else:
                padded_doc = doc
                mask = torch.ones((1, seq_len), dtype=torch.long, device=doc.device)
            padded_windows.append(padded_doc)
            window_masks.append(mask)

        batch_inputs = torch.cat(padded_windows, dim=0)
        batch_masks = torch.cat(window_masks, dim=0)
        batch_position = torch.arange(hist_length, hist_length + max_anchor_len, device=self.model.device)
        self.model(
            input_ids=batch_inputs,
            attention_mask=batch_masks,
            past_key_values=batch_cache,
            cache_position=batch_position,
            use_cache=True,
        )

        for l in range(self.num_layers):
            if self.layer_types[l] == "mamba":
                hist_state.ssm_states[l][0] = batch_cache.ssm_states[l][0]
                hist_state.conv_states[l][0] = batch_cache.conv_states[l][0]
            elif self.layer_types[l] == "attention":
                hist_state.key_cache[l] = batch_cache.key_cache[l]
                hist_state.value_cache[l] = batch_cache.value_cache[l]
        return hist_state
