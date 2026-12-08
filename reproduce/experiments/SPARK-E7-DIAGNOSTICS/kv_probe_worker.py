"""Capture logical GPU KV block digests and logits for selected synthetic requests."""

import hashlib
import json
import os
import re
from pathlib import Path

import numpy as np
import torch
from vllm.v1.worker.gpu_worker import Worker

TARGET = re.compile(r"-probe-(compute|disk|memory)-(s\d{3})(?:-|$)")
BLOCK = 16
PROMPT = 2304
CANDIDATES = (16, 17, 198, 319)


def install_rowwise_residual_norm():
    """Exercise the batch-invariant row reduction on the FP32 residual sum."""
    from vllm.model_executor.layers import layernorm

    original = layernorm.rms_norm_batch_invariant

    def norm(hidden, weight, eps, residual=None):
        if residual is None:
            return original(hidden, weight, eps)
        merged = hidden.float() + residual.float()
        normalized = original(merged, None, eps)
        if weight is not None:
            normalized = normalized.to(weight.dtype) * weight
        hidden.copy_(normalized)
        residual.copy_(merged)
        return hidden, residual

    layernorm.rms_norm_batch_invariant = norm


class LayerProbe:
    """Capture the last scheduled query row at selected Qwen3 boundaries."""

    def __init__(self, model):
        self.index = None
        self.layer = None
        self.rows = {}
        layers = model.model.layers
        if len(layers) != 36:
            raise RuntimeError("unexpected Qwen3 layer count")
        rotary_modules = set()
        for index, layer in enumerate(layers):
            attention = layer.self_attn
            rotary_modules.add(attention.rotary_emb)
            layer.register_forward_pre_hook(self.select_layer(index))
            for module, fields in (
                (layer.input_layernorm, ("input_norm",)),
                (attention.qkv_proj, ("qkv",)),
                (attention.q_norm, ("q_norm",)),
                (attention.k_norm, ("k_norm",)),
                (attention.attn, ("attention",)),
                (attention.o_proj, ("output_projection",)),
                (layer.post_attention_layernorm, ("post_attention_norm", "post_attention_residual")),
                (layer, ("decoder", "residual")),
            ):
                module.register_forward_hook(self.capture(index, fields))
        # get_rope caches module instances across decoder layers.
        for module in rotary_modules:
            module.register_forward_hook(self.capture(None, ("q_rope", "k_rope")))

    def select_layer(self, layer):
        def hook(_module, _args):
            self.layer = layer

        return hook

    def capture(self, layer, fields):
        def hook(_module, _args, output):
            if self.index is None:
                return
            tensors = output if isinstance(output, tuple) else (output,)
            for field, value in zip(fields, tensors[:len(fields)], strict=True):
                index = self.layer if layer is None else layer
                key = f"{index:02d}.{field}"
                if key in self.rows:
                    raise RuntimeError(f"duplicate activation capture for {key}")
                if value.dtype not in (torch.bfloat16, torch.float32):
                    raise RuntimeError(f"unsupported activation dtype at {key}: {value.dtype}")
                self.rows[key] = value[self.index].detach().flatten().clone()

        return hook

    def finish(self, destination):
        if len(self.rows) != 36 * 12:
            raise RuntimeError(f"unexpected activation count: {len(self.rows)}")
        arrays = {}
        for dtype, bits in ((torch.bfloat16, torch.int16), (torch.float32, torch.int32)):
            selected = {key: row for key, row in self.rows.items() if row.dtype == dtype}
            if selected:
                values = torch.cat(tuple(selected.values())).view(bits).cpu().numpy()
                splits = np.cumsum([row.numel() for row in selected.values()])[:-1]
                arrays.update(zip(selected, np.split(values, splits), strict=True))
        np.savez_compressed(destination, **{key: arrays[key] for key in self.rows})
        self.index = None
        self.rows.clear()


class ProbeWorker(Worker):
    def init_device(self):
        super().init_device()
        if os.environ.get("KVSEC_ROW_RESIDUAL_NORM") == "1":
            if os.environ.get("VLLM_BATCH_INVARIANT") != "1":
                raise RuntimeError("rowwise residual normalization requires batch invariance")
            install_rowwise_residual_norm()
        if "KVSEC_GPU_PROBE" not in os.environ:
            return
        runner = self.model_runner
        if not self.use_v2_model_runner:
            raise RuntimeError("probe requires the archived V2 model runner")
        original = runner.sample
        steps = {}
        destination = Path(os.environ["KVSEC_GPU_PROBE"])
        before = {}
        layerwise = os.environ.get("KVSEC_PROBE_ACTIVATIONS") == "1"
        pre_forward = os.environ.get("KVSEC_PROBE_PRE_FORWARD") == "1"
        layer_probe = None
        candidates = (*CANDIDATES, 197, 2529) if layerwise else CANDIDATES
        if pre_forward or layerwise:
            original_attn = runner.prepare_attn
            pending = None
            hook = None

            def prepare_attn(batch):
                nonlocal pending, hook, layer_probe
                match = TARGET.search(batch.req_ids[0]) if batch.num_reqs == 1 else None
                step = steps.get(batch.req_ids[0], 0) if match else None
                wants_kv = match and pre_forward and match[1] == "disk" and step == 0
                wants_layers = match and layerwise and step in (0, 1)
                pending = (batch, wants_kv, wants_layers) if wants_kv or wants_layers else None
                if pending is not None and hook is None:
                    hook = runner.model.register_forward_pre_hook(before_forward)
                    if layerwise:
                        layer_probe = LayerProbe(runner.model)
                return original_attn(batch)

            def before_forward(_module, _args):
                nonlocal pending
                if pending is None:
                    return
                (batch, wants_kv, wants_layers), pending = pending, None
                if wants_kv:
                    if int(batch.num_scheduled_tokens[0]) != 1 or int(batch.positions[0]) != PROMPT - 1:
                        raise RuntimeError("expected one last-position query after promotion")
                    # The restored blocks must be admitted before this forward.
                    torch.cuda.synchronize()
                    before[batch.req_ids[0]] = digest_blocks(runner, batch)
                if wants_layers:
                    layer_probe.index = int(batch.num_scheduled_tokens[0]) - 1

            runner.prepare_attn = prepare_attn

        def sample(hidden, batch, grammar):
            match = TARGET.search(batch.req_ids[0]) if batch.num_reqs == 1 else None
            if not match:
                return original(hidden, batch, grammar)
            req = batch.req_ids[0]
            step = steps.get(req, 0)
            if batch.num_draft_tokens or grammar is not None:
                raise RuntimeError("unexpected grammar or speculative sampling")
            compute_logits = runner.model.compute_logits
            captured = {}

            def capture(states):
                logits = compute_logits(states)
                if logits is None or tuple(logits.shape[:1]) != (1,):
                    raise RuntimeError("expected one logit row")
                scores = logits[0].float()
                top = scores.topk(8)
                captured["top"] = list(zip(top.indices.tolist(), top.values.tolist(), strict=True))
                captured["candidates"] = {str(token): scores[token].item() for token in candidates}
                return logits

            runner.model.compute_logits = capture
            try:
                result = original(hidden, batch, grammar)
            finally:
                runner.model.compute_logits = compute_logits
            n = int(batch.num_scheduled_tokens[0])
            route, session = match.groups()
            event = {
                "request": req, "route": route, "session": session, "step": step,
                "chosen": int(result[0].sampled_token_ids.reshape(-1)[0].item()),
                "scheduled": n, "positions": [int(batch.positions[0]), int(batch.positions[n - 1])],
                "seq_len": int(batch.seq_lens[0]),
                "computed_before": int(batch.num_computed_tokens_np[0]),
                **captured,
            }
            if step == 0:
                event["kv"] = digest_blocks(runner, batch)
                if req in before:
                    event["kv_before_forward"] = before.pop(req)
            if layerwise and step in (0, 1):
                if layer_probe is None or layer_probe.index != n - 1:
                    raise RuntimeError("missing activation probe for sampled query")
                name = f"{destination.stem}-{session}-{step}.npz"
                layer_probe.finish(destination.with_name(name))
                event["activation_file"] = name
            with destination.open("a") as out:
                out.write(json.dumps(event, allow_nan=False) + "\n")
            steps[req] = step + 1
            return result

        runner.sample = sample


def digest_blocks(runner, batch):
    tables = runner.block_tables.input_block_tables
    if len(tables) != 1 or len(runner.kv_caches) != 36 or int(batch.seq_lens[0]) != PROMPT:
        raise RuntimeError("unexpected block geometry or prompt position")
    # Compare logical order, independent of physical block ID and strides.
    block_ids = tables[0][0, :PROMPT // BLOCK].to(torch.int64)
    if int(block_ids.min()) <= 0 or len(set(block_ids.tolist())) != PROMPT // BLOCK:
        raise RuntimeError("missing or aliased logical prompt block")
    results = []
    for cache in runner.kv_caches:
        if cache.ndim != 4 or tuple(cache.shape[1:]) != (8, BLOCK, 256) or cache.dtype != torch.bfloat16:
            raise RuntimeError(f"unexpected FlashAttention KV layout: {cache.shape} {cache.dtype}")
        raw = cache.index_select(0, block_ids).contiguous().view(torch.uint8).cpu().numpy()
        results.append([hashlib.sha256(block).hexdigest() for block in raw])
    return results
