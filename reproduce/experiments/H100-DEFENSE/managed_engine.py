"""Run the authorized filesystem checkpoint fixture in a local vLLM process."""

import argparse
import json
import os
import sys
from hashlib import sha256
from pathlib import Path
from random import Random
from time import perf_counter

from kvsec import KeyStore
from kvsec.session_crypto import write_private_file
from kvsec.session_storage import SessionStorage

_MODEL = "toy-llama-bf16:block16:tp1"
_PROMPT_TOKENS = 240
_BLOCK_TOKENS = 16


def model_identity(root):
    return _MODEL + ":" + sha256((root / "model/model.safetensors").read_bytes()).hexdigest()


def initialize(root, trust):
    import torch
    from transformers import LlamaConfig, LlamaForCausalLM

    torch.manual_seed(17)
    config = LlamaConfig(
        vocab_size=256, hidden_size=128, intermediate_size=256, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=4, max_position_embeddings=1024,
    )
    LlamaForCausalLM(config).save_pretrained(root / "model")
    write_private_file(trust / "authority", os.urandom(32))
    write_private_file(trust / "master", os.urandom(32))


def run_engine(phase, root, trust, session_id):
    from vllm import LLM, SamplingParams

    from kvsec.vllm_managed import admission_fields, read_checkpoint

    token, prefix_namespace = admission_fields(trust, session_id)
    engine = LLM(
        model=str(root / "model"), dtype="bfloat16", skip_tokenizer_init=True,
        attention_backend="FLASH_ATTN", enable_flashinfer_autotune=False, enforce_eager=True,
        max_model_len=512, max_num_seqs=1, block_size=_BLOCK_TOKENS,
        num_gpu_blocks_override=32, gpu_memory_utilization=0.05,
        enable_prefix_caching=True, disable_log_stats=False,
        kv_transfer_config={
            "kv_connector": "OffloadingConnector", "kv_role": "kv_both",
            "kv_connector_extra_config": {
                "spec_name": "ManagedCheckpointSpec",
                "spec_module_path": "kvsec.vllm_managed",
                "cpu_bytes_to_use": 8 << 20,
                "secondary_tiers": [{
                    "type": "kvsec-managed-fixture", "cache_root": str(root / "cache"),
                    "trust_root": str(trust), "model_identity": model_identity(root),
                    "session_id": session_id, "phase": phase,
                    "expected_blocks": _PROMPT_TOKENS // _BLOCK_TOKENS,
                }],
            },
        },
    )

    def generate(seed, authorized):
        rng = Random(seed)
        tokens = [rng.randrange(3, 256) for _ in range(_PROMPT_TOKENS)]
        sampling = SamplingParams(
            temperature=0, max_tokens=1, detokenize=False,
            extra_args={"kv_transfer_params": {"kvsec_admission": token}} if authorized else None,
        )
        prompt = {
            "prompt_token_ids": tokens,
            "cache_salt": prefix_namespace if authorized else f"other-fixture-scope-{seed}",
        }
        start = perf_counter()
        result = engine.generate([prompt], sampling, use_tqdm=False)[0]
        return {
            "elapsed_ms": (perf_counter() - start) * 1_000,
            "cached_tokens": result.num_cached_tokens,
            "output_token_ids": list(result.outputs[0].token_ids),
        }

    metadata = {"phase": phase, "driver_process": os.getpid()}
    if phase == "resume":
        metadata["outside_scope"] = generate(11, False)
    metadata["authorized"] = generate(11, True)
    if phase == "checkpoint":
        for seed in range(12, 17):
            if (trust / "checkpoint.json").exists():
                break
            generate(seed, False)
        _, keys = read_checkpoint(trust)
        metadata["stored_blocks"] = len(keys)
    else:
        metadata["promoted_blocks"] = int((trust / "promoted-blocks").read_text())
    metadata["sealed_snapshot_files"] = len(list((root / "cache").glob("*.kvs")))
    (root / f"{phase}.json").write_text(json.dumps(metadata, indent=2) + "\n")


def finalize(root, trust, session_id):
    checkpoint = json.loads((root / "checkpoint.json").read_text())
    resumed = json.loads((root / "resume.json").read_text())
    if (
        checkpoint["authorized"]["cached_tokens"] != 0
        or resumed["outside_scope"]["cached_tokens"] != 0
        or resumed["authorized"]["cached_tokens"] != _PROMPT_TOKENS
        or checkpoint["authorized"]["output_token_ids"] != resumed["authorized"]["output_token_ids"]
        or resumed["promoted_blocks"] != checkpoint["stored_blocks"]
        or checkpoint["driver_process"] == resumed["driver_process"]
        or resumed["sealed_snapshot_files"] != 1
    ):
        raise RuntimeError("managed checkpoint/resume evidence did not meet the fixture invariants")
    (trust / "checkpoint.json").unlink()
    keys = KeyStore(trust / "mirrors", master_key=(trust / "master").read_bytes())
    SessionStorage(root / "cache", model_identity(root), keys).delete(session_id)
    if list((root / "cache").glob("*.kvs")) or list((trust / "mirrors").glob("*.key")):
        raise RuntimeError("managed fixture did not delete its snapshot and key mirror")
    report = {
        "checkpoint": checkpoint, "resume": resumed, "revoked": True,
        "model_identity": model_identity(root), "prompt_tokens": _PROMPT_TOKENS,
    }
    (root / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=["initialize", "checkpoint", "resume", "finalize"])
    parser.add_argument("root", type=Path)
    parser.add_argument("trust", type=Path)
    parser.add_argument("session_id")
    args = parser.parse_args()
    if args.phase == "initialize":
        initialize(args.root, args.trust)
    elif args.phase == "finalize":
        finalize(args.root, args.trust, args.session_id)
    else:
        run_engine(args.phase, args.root, args.trust, args.session_id)


if __name__ == "__main__":
    main()
