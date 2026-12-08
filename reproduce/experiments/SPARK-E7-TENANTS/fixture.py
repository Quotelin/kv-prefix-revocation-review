"""Build token-exact synthetic support tickets independently of assignment."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from random import Random

HERE = Path(__file__).resolve().parent
SUPPORT = HERE.parent / "H100-SUPPORT"
CONFIG = json.loads((HERE / "config.json").read_text())
PREFIX = CONFIG["approved_prefix_tokens"]
SUFFIX = CONFIG["private_tokens"]


def digest(value):
    return hashlib.sha256(json.dumps(value, separators=(",", ":")).encode()).hexdigest()


def build_tickets(tokenizer, seed, labels):
    manual = (SUPPORT / "manual.md").read_text()
    brief = (SUPPORT / "brief.txt").read_text()
    cases = json.loads((SUPPORT / "cases.json").read_text())
    support = brief + "\n\n" + manual
    extension = "\n\nUse only the reference manual to give the next single troubleshooting action."

    def tokens(system, user):
        return tokenizer.apply_chat_template(
            [{"role": "system", "content": system}, {"role": "user", "content": user}],
            tokenize=True, add_generation_prompt=True, enable_thinking=False, return_dict=False,
        )

    def system_prefix_length(system):
        alpha, beta = tokens(system, "Ticket alpha"), tokens(system, "Incident beta")
        return next(index for index, pair in enumerate(zip(alpha, beta)) if pair[0] != pair[1])

    while system_prefix_length(support) < PREFIX:
        support += extension
    inputs = {}
    for index, label in enumerate(labels):
        rng = Random(f"spark-support:{seed}:{label}")
        case = cases[(index + seed - 1) % len(cases)]
        serial = rng.randrange(100_000_000, 999_999_999)
        ticket = (f"Synthetic ticket {label}, reference {serial}.\n{case['turns'][0]['user']}"
                  "\nPrivate diagnostic history flags:")
        base = len(tokens(support, ticket))
        for adjustment in (0, *range(-16, 0), *range(1, 17)):
            padding = PREFIX + SUFFIX - base + adjustment
            if padding < 0:
                continue
            full = tokens(support, ticket + " pending" * padding)
            if len(full) == PREFIX + SUFFIX:
                inputs[label] = full
                break
        else:
            raise ValueError(f"ticket {label} could not be padded to the declared geometry")

    first = inputs[labels[0]][:PREFIX]
    if not all(row[:PREFIX] == first for row in inputs.values()):
        raise ValueError("the tokenized support tickets do not share the declared prefix")
    private = {label: tokens[PREFIX:] for label, tokens in inputs.items()}
    if len({tuple(row) for row in private.values()}) != len(labels):
        raise ValueError("synthetic tickets do not have distinct private suffixes")
    warm_rng = Random(f"spark-tenant-warmup:{seed}")
    warm = [42, *(warm_rng.randrange(1000, 10_000) for _ in range(255))]
    return {"common": first, "private": private, "warmup": warm,
            "input_sha256": digest(inputs), "prefix_sha256": digest(first)}


def prepare_fixture(inputs, study, count=None):
    labels = list(inputs["private"])
    if study == "isolation":
        tenants = (1, 1, 1, 2, 3)
        agents = ("agent-1", "agent-2", "agent-3", "agent-1", "agent-1")
        extra = {"retire": "A", "reader_sessions": labels[1:]}
    else:
        tenants = [index % count + 1 for index in range(len(labels))]
        agents = [f"agent-{index // 2 % 3 + 1}" for index in range(len(labels))]
        extra = {"reader_sessions": labels}
    return {
        **inputs, **extra,
        "assignments": {label: {"tenant": f"tenant-{tenant}", "agent": agent}
                        for label, tenant, agent in zip(labels, tenants, agents, strict=True)},
    }


def verify_inputs(fixture):
    inputs = {label: fixture["common"] + tail for label, tail in fixture["private"].items()}
    if (len(fixture["common"]) != PREFIX or any(len(tokens) != PREFIX + SUFFIX for tokens in inputs.values())
            or digest(inputs) != fixture["input_sha256"]
            or digest(fixture["common"]) != fixture["prefix_sha256"]):
        raise ValueError("retained fixture does not match the declared prompt tokens and order")
