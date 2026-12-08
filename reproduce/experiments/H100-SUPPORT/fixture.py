"""Compile stable prompt IDs from the public synthetic manual and scripted cases."""
import argparse
import hashlib
import itertools
import json
import string
from pathlib import Path

HERE = Path(__file__).resolve().parent
CONFIG = json.loads((HERE / "config.json").read_text())


def shared_prefix(first, second):
    return sum(1 for _ in itertools.takewhile(
        lambda pair: pair[0] == pair[1], zip(first, second)
    ))


def compile_requests(tokenizer):
    manual = (HERE / "manual.md").read_text().strip()
    brief = (HERE / "brief.txt").read_text().strip()
    cases = json.loads((HERE / "cases.json").read_text())
    markers = iter(string.ascii_uppercase)
    requests = []

    def prompt(mark, variant, case, turn):
        label = "Current case label: " + case["tag"] + "."
        sections = [brief, manual, label] if variant == "high" else [brief, label, manual]
        messages = [{"role": "system", "content": f"Edition code {mark}.\n\n" + "\n\n".join(sections)}]
        for previous, entry in enumerate(case["turns"][:turn]):
            messages.append({"role": "user", "content": entry["user"]})
            if previous + 1 < turn:
                messages.append({"role": "assistant", "content": entry["assistant"]})
        return tokenizer.apply_chat_template(messages, tokenize=True, return_dict=False,
                                             add_generation_prompt=True, enable_thinking=False)

    for variant in CONFIG["variants"]:
        for index, case in enumerate(cases):
            donor = cases[(index + 1) % len(cases)]
            for turn, entry in enumerate(case["turns"], start=1):
                marker = next(markers)
                target_ids = prompt(marker, variant, case, turn)
                donor_ids = prompt(marker, variant, donor, turn)
                total = len(target_ids)
                prefix = shared_prefix(target_ids, donor_ids)
                if total + CONFIG["max_generated_tokens"] > CONFIG["max_model_len"]:
                    raise ValueError("fixture exceeds configured model length")
                aligned = prefix // CONFIG["block_tokens"] * CONFIG["block_tokens"]
                shared_text = tokenizer.decode(target_ids[:aligned], skip_special_tokens=True)
                if any(item["tag"] in shared_text for item in cases):
                    raise ValueError("shared prefix contains a unique case label")
                requests.append({
                    "id": f"{variant}-{case['id']}-{turn}",
                    "variant": variant, "case": case["id"], "donor_case": donor["id"], "turn": turn,
                    "target_tokens": target_ids, "donor_tokens": donor_ids,
                    "target_length": total, "donor_length": len(donor_ids),
                    "exact_cross_case_prefix_tokens": prefix,
                    "aligned_cross_case_prefix_tokens": aligned,
                    "expected_action": entry["assistant"],
                })
    placement_lengths = {}
    for item in requests:
        key = item["case"], item["turn"]
        lengths = item["target_length"], item["donor_length"]
        if placement_lengths.setdefault(key, lengths) != lengths:
            raise ValueError(f"placement changes target or donor length for {key}")

    for left, right in itertools.combinations(requests, 2):
        if shared_prefix(left["target_tokens"], right["target_tokens"]) >= CONFIG["block_tokens"]:
            raise ValueError(f"unexpected cross-episode collision for {left['id']} and {right['id']}")
    return requests


def main():
    from transformers import AutoTokenizer

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tokenizer", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True)
    requests = compile_requests(tokenizer)
    content = json.dumps(requests, separators=(",", ":")).encode()
    args.output.write_bytes(content + b"\n")
    print(hashlib.sha256(content + b"\n").hexdigest())
    for item in requests:
        print(*(item[key] for key in ("id", "target_length", "donor_length",
                                     "exact_cross_case_prefix_tokens", "aligned_cross_case_prefix_tokens")))


if __name__ == "__main__":
    main()
