"""Unified HyPIC base class and model-aware dispatcher."""

from __future__ import annotations

from collections import defaultdict
from contextlib import nullcontext
from typing import Any, Callable, Dict, List, Tuple

import torch
import torch.nn.functional as F


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    """Rotates half the hidden dims of the input."""
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary_pos_emb(
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    unsqueeze_dim: int = 1,
) -> torch.Tensor:
    cos = cos.unsqueeze(unsqueeze_dim)
    sin = sin.unsqueeze(unsqueeze_dim)
    rotary_dim = cos.shape[-1]
    k_rot, k_pass = k[..., :rotary_dim], k[..., rotary_dim:]
    k_embed = (k_rot * cos.to(k.device)) + (rotate_half(k_rot) * sin.to(k.device))
    return torch.cat([k_embed, k_pass], dim=-1)


class HyPIC:
    """Unified Position-Independent Cache (HyPIC) interface for hybrid SSM-Attention LLMs.

    Instantiating ``HyPIC(model, anchor_window_k=...)`` automatically dispatches
    to the concrete engine matching ``model``:
      - ``KimiLinearHyPIC`` for Kimi-Linear (KDA + MLA)
      - ``NemotronHHyPIC`` for Nemotron-H (Mamba-2 + GQA)
      - ``Qwen3_5HyPIC`` for Qwen3.5 (Gated DeltaNet + GQA)
      - ``Qwen3_5MoeHyPIC`` for Qwen3.5-MoE (Gated DeltaNet + GQA + MoE)
    """

    def __new__(cls, model: Any, *args: Any, **kwargs: Any):
        if cls is HyPIC:
            from .models import get_hypic_engine_cls

            target_cls = get_hypic_engine_cls(model)
            return super().__new__(target_cls)
        return super().__new__(cls)

    @staticmethod
    def _slice_or_empty_kv(cache_tensor: torch.Tensor, start: int, end: int) -> torch.Tensor:
        if end <= start:
            return cache_tensor[:, :, :0, :]
        return cache_tensor[:, :, start:end, :]

    def _get_copy_stream(self, device: torch.device) -> torch.cuda.Stream | None:
        if device.type != "cuda" or not torch.cuda.is_available():
            return None
        streams = getattr(self, "_h2d_copy_streams", None)
        if streams is None:
            streams = {}
            self._h2d_copy_streams = streams
        if device not in streams:
            streams[device] = torch.cuda.Stream(device=device)
        return streams[device]

    def _pin_to_cpu(self, value: Any) -> Any:
        if isinstance(value, tuple):
            return tuple(self._pin_to_cpu(item) for item in value)
        if value.numel() == 0:
            return torch.empty(value.shape, dtype=value.dtype, device="cpu")
        if value.device.type == "cpu":
            cpu_tensor = value.detach().contiguous()
            if torch.cuda.is_available() and not cpu_tensor.is_pinned():
                return cpu_tensor.pin_memory()
            return cpu_tensor
        src = value.detach().contiguous()
        dst = torch.empty(src.shape, dtype=src.dtype, device="cpu", pin_memory=torch.cuda.is_available())
        dst.copy_(src, non_blocking=torch.cuda.is_available())
        if torch.cuda.is_available():
            torch.cuda.current_stream(src.device).synchronize()
        return dst

    def _pack_and_pin_docs(self, docs: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Coalesce each document's GPU tensors into a single 16B-aligned pinned CPU buffer."""
        if not docs:
            return docs

        use_pin = torch.cuda.is_available()
        touched_devices: set[torch.device] = set()
        pending_unpack: List[Tuple[torch.Tensor, List[Tuple[int, int, torch.dtype, torch.Size, Dict[Any, Any], Any, int | None]]]] = []
        tuple_builders: List[Tuple[Dict[Any, Any], Any, List[torch.Tensor | None]]] = []

        for doc in docs:
            by_device: Dict[torch.device, List[Tuple[torch.Tensor, Dict[Any, Any], Any, int | None]]] = defaultdict(list)
            for field_val in doc.values():
                if not isinstance(field_val, dict):
                    continue
                for layer_idx, item in list(field_val.items()):
                    if item is None:
                        continue
                    if isinstance(item, tuple):
                        slots: List[torch.Tensor | None] = [None] * len(item)
                        tuple_builders.append((field_val, layer_idx, slots))
                        for t_idx, sub in enumerate(item):
                            if sub.numel() == 0:
                                slots[t_idx] = torch.empty(sub.shape, dtype=sub.dtype, device="cpu")
                            elif sub.device.type == "cpu":
                                c = sub.detach().contiguous()
                                slots[t_idx] = c.pin_memory() if (use_pin and not c.is_pinned()) else c
                            else:
                                by_device[sub.device].append((sub, field_val, slots, t_idx))
                    elif isinstance(item, torch.Tensor):
                        if item.numel() == 0:
                            field_val[layer_idx] = torch.empty(item.shape, dtype=item.dtype, device="cpu")
                        elif item.device.type == "cpu":
                            c = item.detach().contiguous()
                            field_val[layer_idx] = c.pin_memory() if (use_pin and not c.is_pinned()) else c
                        else:
                            by_device[item.device].append((item, field_val, layer_idx, None))

            for src_dev, entries in by_device.items():
                flat_parts: List[torch.Tensor] = []
                meta: List[Tuple[int, int, torch.dtype, torch.Size, Dict[Any, Any], Any, int | None]] = []
                offset = 0
                for tensor, container, key_or_slots, tuple_idx in entries:
                    contig = tensor.detach().contiguous()
                    u8 = contig.view(torch.uint8).reshape(-1)
                    nbytes = u8.numel()
                    pad = (-nbytes) % 16
                    meta.append((offset, nbytes, contig.dtype, contig.shape, container, key_or_slots, tuple_idx))
                    flat_parts.append(F.pad(u8, (0, pad)) if pad else u8)
                    offset += nbytes + pad

                if offset > 0:
                    gpu_packed = torch.cat(flat_parts, dim=0)
                    cpu_packed = torch.empty(offset, dtype=torch.uint8, device="cpu", pin_memory=use_pin)
                    cpu_packed.copy_(gpu_packed, non_blocking=use_pin)
                    touched_devices.add(src_dev)
                    pending_unpack.append((cpu_packed, meta))

        for src_dev in touched_devices:
            torch.cuda.current_stream(src_dev).synchronize()

        for cpu_packed, meta in pending_unpack:
            for offset, nbytes, dtype, shape, container, key_or_slots, tuple_idx in meta:
                view = cpu_packed[offset : offset + nbytes].view(dtype).reshape(shape)
                if tuple_idx is None:
                    container[key_or_slots] = view
                else:
                    key_or_slots[tuple_idx] = view

        for container, layer_idx, slots in tuple_builders:
            container[layer_idx] = tuple(slots)  # type: ignore[assignment]

        return docs

    def _move_to_device(self, value: Any, device: torch.device | str) -> Any:
        if isinstance(value, tuple):
            return tuple(self._move_to_device(item, device) for item in value)
        target_device = torch.device(device)
        if value.device == target_device:
            return value
        if value.device.type == "cpu":
            if not value.is_contiguous():
                value = value.contiguous()
            return value.to(device=target_device, non_blocking=value.is_pinned())
        return value.to(device=target_device)

    @staticmethod
    def _build_piece(
        tokens: torch.Tensor,
        start_ref_states: Dict[int, torch.Tensor],
        end_ref_states: Dict[int, torch.Tensor],
        decay_segment: Dict[int, torch.Tensor],
        end_conv_states: Dict[int, torch.Tensor],
        keys: Dict[int, torch.Tensor],
        values: Dict[int, torch.Tensor],
    ) -> Dict[str, Any]:
        return {
            "tokens": tokens,
            "start_ref_states": start_ref_states,
            "end_ref_states": end_ref_states,
            "decay_segment": decay_segment,
            "end_conv_states": end_conv_states,
            "keys": keys,
            "values": values,
        }

    def offline_precompute_batched(self, doc_ids_list: List[torch.Tensor]) -> List[Dict[str, Any]]:
        raise NotImplementedError

    def online_inference_batched(
        self,
        hist_state: Any,
        hist_length: int,
        offline_caches: List[Dict[str, Any]],
        doc_ids_list: List[torch.Tensor],
        **kwargs: Any,
    ) -> Any:
        raise NotImplementedError


def _record_stream_recursive(obj: Any, stream: torch.cuda.Stream) -> None:
    if isinstance(obj, torch.Tensor):
        if obj.is_cuda:
            obj.record_stream(stream)
    elif isinstance(obj, (tuple, list)):
        for item in obj:
            _record_stream_recursive(item, stream)
    elif isinstance(obj, dict):
        for val in obj.values():
            _record_stream_recursive(val, stream)


class ChainedLayerPrefetcher:
    """Asynchronous layer-wise H2D prefetcher overlapping PCIe DMA with forward compute."""

    def __init__(
        self,
        windows: List[Dict[str, Any]],
        layer_kinds: List[str],
        layer_devices: List[torch.device],
        copy_streams: Dict[torch.device, torch.cuda.Stream | None],
        batch_cache: Any,
        hist_state: Any,
        ssm_attr: str,
        zero_ssm_fn: Callable[[int, torch.device], torch.Tensor],
        zero_conv_fn: Callable[[int, torch.device], Any],
        cum_decay_shape_fn: Callable[[int], Tuple[int, ...]],
        conv_is_tuple: bool = False,
        need_anchor_decay: bool = False,
        need_last_end_conv: bool = False,
    ):
        self.windows = windows
        self.batch_size = len(windows)
        self.layer_kinds = layer_kinds
        self.num_layers = len(layer_kinds)
        self.layer_devices = layer_devices
        self.copy_streams = copy_streams
        self.batch_cache = batch_cache
        self.hist_state = hist_state
        self.ssm_attr = ssm_attr
        self.zero_ssm_fn = zero_ssm_fn
        self.zero_conv_fn = zero_conv_fn
        self.cum_decay_shape_fn = cum_decay_shape_fn
        self.conv_is_tuple = conv_is_tuple
        self.need_anchor_decay = need_anchor_decay
        self.need_last_end_conv = need_last_end_conv

        first_attn = next((i for i, k in enumerate(layer_kinds) if k == "attn"), 3)
        self.lookahead = max(4, first_attn + 1)

        self._enqueued: set[int] = set()
        self._events: Dict[int, torch.cuda.Event] = {}
        self._layer_data: Dict[int, Dict[str, Any]] = {}
        self._device_meta: Dict[torch.device, Dict[str, torch.Tensor | None]] = {}
        self._device_meta_recorded: set[torch.device] = set()
        self._cpu_staging_refs: List[torch.Tensor] = []
        self._cursor = 0

        self.anchor_steps: List[int] = [0] * self.batch_size
        self.t_max = 0
        if self.need_anchor_decay:
            ssm_l0 = next((i for i, k in enumerate(layer_kinds) if k == "ssm"), None)
            if ssm_l0 is not None:
                self.anchor_steps = [
                    int(w["decay_anchor"][ssm_l0].shape[0]) if w.get("decay_anchor") is not None else 0
                    for w in windows
                ]
                self.t_max = max(self.anchor_steps) if self.anchor_steps else 0

    def prime(self) -> None:
        use_pin = any(d.type == "cuda" for d in self.layer_devices) and torch.cuda.is_available()
        anchor_ks_cpu = torch.tensor(
            [float(w["anchor_k"]) for w in self.windows], dtype=torch.float32, pin_memory=use_pin
        )
        doc_lens_cpu = torch.tensor(
            [float(w["doc_len"]) for w in self.windows], dtype=torch.float32, pin_memory=use_pin
        )
        self._cpu_staging_refs.extend([anchor_ks_cpu, doc_lens_cpu])

        step_mask_cpu: torch.Tensor | None = None
        if self.need_anchor_decay and self.t_max > 0:
            step_mask_cpu = torch.zeros((self.batch_size, self.t_max), dtype=torch.bool, pin_memory=use_pin)
            for i, t_i in enumerate(self.anchor_steps):
                if t_i > 0:
                    step_mask_cpu[i, self.t_max - t_i :] = True
            self._cpu_staging_refs.append(step_mask_cpu)

        hist_ssm_list = getattr(self.hist_state, self.ssm_attr)
        batch_ssm_list = getattr(self.batch_cache, self.ssm_attr)
        for l, kind in enumerate(self.layer_kinds):
            dev = self.layer_devices[l]
            if kind == "attn":
                self.batch_cache.key_cache[l] = self.hist_state.key_cache[l]
                self.batch_cache.value_cache[l] = self.hist_state.value_cache[l]
            elif kind == "ssm":
                hist_rec = hist_ssm_list[l]
                if hist_rec is not None and hist_rec.numel() > 0:
                    batch_ssm_list[l] = hist_rec[:1].clone().to(dev)
                else:
                    ref_sample = next(
                        (
                            w["ref_end_ssm_states"][l]
                            for w in self.windows
                            if w.get("ref_end_ssm_states") is not None and w["ref_end_ssm_states"][l] is not None
                        ),
                        None,
                    )
                    if ref_sample is not None:
                        batch_ssm_list[l] = torch.zeros(ref_sample.shape, dtype=ref_sample.dtype, device=dev)
                    else:
                        batch_ssm_list[l] = self.zero_ssm_fn(l, dev)

        seen_devices: set[torch.device] = set()
        for dev in self.layer_devices:
            if dev in seen_devices:
                continue
            seen_devices.add(dev)
            stream = self.copy_streams.get(dev)
            if stream is not None:
                init_ev = torch.cuda.Event()
                init_ev.record(torch.cuda.current_stream(dev))
                stream.wait_event(init_ev)
            ctx = torch.cuda.stream(stream) if stream is not None else nullcontext()
            with ctx:
                non_block = dev.type == "cuda"
                self._device_meta[dev] = {
                    "anchor_ks": anchor_ks_cpu.to(device=dev, non_blocking=non_block),
                    "doc_lens": doc_lens_cpu.to(device=dev, non_blocking=non_block),
                    "step_mask": (
                        step_mask_cpu.to(device=dev, non_blocking=non_block) if step_mask_cpu is not None else None
                    ),
                }

        self._advance_by(self.lookahead)

    def _advance_by(self, active_budget: int) -> None:
        enqueued_active = 0
        while self._cursor < self.num_layers and enqueued_active < active_budget:
            l = self._cursor
            self._cursor += 1
            if self.layer_kinds[l] == "other":
                continue
            self._enqueue_layer(l)
            enqueued_active += 1

    def _enqueue_layer(self, l: int) -> None:
        if l >= self.num_layers or l in self._enqueued or self.layer_kinds[l] == "other":
            return
        self._enqueued.add(l)
        dev = self.layer_devices[l]
        stream = self.copy_streams.get(dev)
        non_block = dev.type == "cuda"
        use_pin = non_block and torch.cuda.is_available()

        ctx = torch.cuda.stream(stream) if stream is not None else nullcontext()
        with ctx:
            if self.layer_kinds[l] == "ssm":
                B = self.batch_size
                hist_conv = self.hist_state.conv_states[l]
                if self.conv_is_tuple:
                    ref_tuple = next(
                        (
                            w["ref_end_conv_states"][l]
                            for w in self.windows
                            if w.get("ref_end_conv_states") is not None and w["ref_end_conv_states"][l] is not None
                        ),
                        None,
                    )
                    zero_tuple = (
                        self.zero_conv_fn(l, dev) if (hist_conv is None and ref_tuple is None) else None
                    )
                    conv_batches = []
                    for c_idx in range(3):
                        if hist_conv is not None:
                            sample_c = hist_conv[c_idx][0]
                        elif ref_tuple is not None:
                            sample_c = ref_tuple[c_idx][0]
                        else:
                            sample_c = zero_tuple[c_idx][0]  # type: ignore[index]
                        c_batch = torch.empty((B, *sample_c.shape), dtype=sample_c.dtype, device=dev)
                        if hist_conv is not None:
                            c_batch[0].copy_(hist_conv[c_idx][0], non_blocking=non_block)
                        else:
                            c_batch[0].zero_()
                        for i in range(1, B):
                            prev_dict = self.windows[i - 1].get("ref_end_conv_states")
                            prev_tuple = prev_dict[l] if prev_dict is not None else None
                            prev_c = prev_tuple[c_idx] if prev_tuple is not None else None
                            if prev_c is not None:
                                c_batch[i].copy_(prev_c[0], non_blocking=non_block)
                            else:
                                c_batch[i].zero_()
                        conv_batches.append(c_batch)
                    self.batch_cache.conv_states[l] = tuple(conv_batches)
                else:
                    has_hist = hist_conv is not None and hist_conv.numel() > 0
                    sample_c = hist_conv[0] if has_hist else self.zero_conv_fn(l, dev)[0]
                    c_batch = torch.empty((B, *sample_c.shape), dtype=sample_c.dtype, device=dev)
                    if has_hist:
                        c_batch[0].copy_(hist_conv[0], non_blocking=non_block)
                    else:
                        c_batch[0].zero_()
                    for i in range(1, B):
                        prev_dict = self.windows[i - 1].get("ref_end_conv_states")
                        prev_c = prev_dict[l] if prev_dict is not None else None
                        if prev_c is not None and prev_c.numel() > 0:
                            c_batch[i].copy_(prev_c[0], non_blocking=non_block)
                        else:
                            c_batch[i].zero_()
                    self.batch_cache.conv_states[l] = c_batch

                base_rec = getattr(self.batch_cache, self.ssm_attr)[l][0]
                h_k_refs = torch.empty((B, *base_rec.shape), dtype=base_rec.dtype, device=dev)
                h_end_refs = torch.empty((B, *base_rec.shape), dtype=base_rec.dtype, device=dev)
                for i, w in enumerate(self.windows):
                    k_dict = w.get("ref_k_ssm_states")
                    k_src = k_dict[l] if k_dict is not None else None
                    if k_src is not None:
                        h_k_refs[i].copy_(k_src[0], non_blocking=non_block)
                    else:
                        h_k_refs[i].zero_()

                    end_dict = w.get("ref_end_ssm_states")
                    end_src = end_dict[l] if end_dict is not None else None
                    if end_src is not None:
                        h_end_refs[i].copy_(end_src[0], non_blocking=non_block)
                    else:
                        h_end_refs[i].zero_()

                decay_shape = self.cum_decay_shape_fn(l)
                cum_cpu = torch.zeros((B, *decay_shape), dtype=torch.float32, pin_memory=use_pin)
                for i, w in enumerate(self.windows):
                    cd_dict = w.get("cum_decay")
                    cd = cd_dict[l] if cd_dict is not None else None
                    if cd is not None and cd.numel() > 0:
                        cum_cpu[i].copy_(cd.reshape(decay_shape))
                self._cpu_staging_refs.append(cum_cpu)
                cum_decay = cum_cpu.to(device=dev, non_blocking=non_block)

                step_o: torch.Tensor | None = None
                if self.need_anchor_decay and self.t_max > 0:
                    step_o_cpu = torch.zeros((B, self.t_max, *decay_shape), dtype=torch.float32, pin_memory=use_pin)
                    for i, t_i in enumerate(self.anchor_steps):
                        if t_i > 0:
                            step_o_cpu[i, self.t_max - t_i :].copy_(self.windows[i]["decay_anchor"][l])
                    self._cpu_staging_refs.append(step_o_cpu)
                    step_o = step_o_cpu.to(device=dev, non_blocking=non_block)

                last_end_conv: Any = None
                if self.need_last_end_conv:
                    last_dict = self.windows[-1].get("ref_end_conv_states")
                    last_c = last_dict[l] if last_dict is not None else None
                    if last_c is not None:
                        if self.conv_is_tuple:
                            last_end_conv = tuple(x.to(device=dev, non_blocking=non_block) for x in last_c)
                        else:
                            last_end_conv = last_c.to(device=dev, non_blocking=non_block)
                    else:
                        last_end_conv = self.zero_conv_fn(l, dev)

                meta = self._device_meta[dev]
                self._layer_data[l] = {
                    "anchor_ks": meta["anchor_ks"],
                    "doc_lens": meta["doc_lens"],
                    "step_mask": meta["step_mask"],
                    "t_max": self.t_max,
                    "h_k_refs": h_k_refs,
                    "h_end_refs": h_end_refs,
                    "cum_decay": cum_decay,
                    "step_o": step_o,
                    "last_end_conv": last_end_conv,
                }
            elif self.layer_kinds[l] == "attn":
                mid_kv: List[Tuple[torch.Tensor | None, torch.Tensor | None]] = []
                for w in self.windows:
                    k_dict = w.get("ref_mid_keys")
                    v_dict = w.get("ref_mid_values")
                    if k_dict is not None and v_dict is not None and k_dict[l].shape[2] > 0:
                        k_src = k_dict[l]
                        v_src = v_dict[l]
                        if not k_src.is_contiguous():
                            k_src = k_src.contiguous()
                        if not v_src.is_contiguous():
                            v_src = v_src.contiguous()
                        mid_kv.append(
                            (
                                k_src.to(device=dev, non_blocking=non_block and k_src.is_pinned()),
                                v_src.to(device=dev, non_blocking=non_block and v_src.is_pinned()),
                            )
                        )
                    else:
                        mid_kv.append((None, None))
                self._layer_data[l] = {"mid_kv": mid_kv}

            if stream is not None:
                ev = torch.cuda.Event()
                ev.record(stream)
                self._events[l] = ev

    def wait_and_advance(self, l: int) -> None:
        if self.layer_kinds[l] == "other":
            return
        if l not in self._enqueued:
            self._enqueue_layer(l)
        dev = self.layer_devices[l]
        ev = self._events.pop(l, None)
        if ev is not None:
            compute_stream = torch.cuda.current_stream(dev)
            compute_stream.wait_event(ev)
            if dev not in self._device_meta_recorded:
                _record_stream_recursive(self._device_meta[dev], compute_stream)
                self._device_meta_recorded.add(dev)
            _record_stream_recursive(self._layer_data.get(l), compute_stream)
            _record_stream_recursive(self.batch_cache.conv_states[l], compute_stream)
        self._advance_by(1)

    def get(self, l: int) -> Dict[str, Any] | None:
        return self._layer_data.get(l)

    def release(self, l: int) -> None:
        self._layer_data.pop(l, None)

