"""Move a scoped KV snapshot between authenticated storage and CPU block slots."""

from __future__ import annotations

import json
import operator
from collections.abc import Iterable
from dataclasses import dataclass

from .session_crypto import IntegrityError
from .session_storage import SessionReference, SessionStorage

_KEY_TABLE = 0


@dataclass(frozen=True)
class SlotTransfer:
    """The ordered keys and CPU-buffer slots of one prepared transfer."""

    keys: tuple[bytes, ...]
    slot_ids: tuple[int, ...]
    block_bytes: int

    @classmethod
    def from_vectors(
        cls, keys: Iterable[bytes], slot_ids: Iterable[int], block_bytes: int
    ) -> SlotTransfer:
        """Normalize CPU transfer metadata, including NumPy integer slot IDs."""
        return cls(tuple(keys), tuple(operator.index(slot) for slot in slot_ids), block_bytes)

    def __post_init__(self) -> None:
        if len(self.keys) != len(self.slot_ids):
            raise ValueError("each block key must have a matching slot ID")
        if any(type(key) is not bytes or not key for key in self.keys):
            raise ValueError("block keys must be nonempty bytes")
        if any(type(slot) is not int or slot < 0 for slot in self.slot_ids):
            raise ValueError("slot IDs must be nonnegative integers")
        if len(set(self.keys)) != len(self.keys) or len(set(self.slot_ids)) != len(self.slot_ids):
            raise ValueError("each block key and slot ID must be unique")
        if type(self.block_bytes) is not int or self.block_bytes <= 0:
            raise ValueError("block size must be a positive integer")

    def views(self, primary: memoryview) -> tuple[memoryview, ...]:
        flat = primary.cast("B")
        if any((slot + 1) * self.block_bytes > flat.nbytes for slot in self.slot_ids):
            raise ValueError("block slot exceeds the CPU buffer size")
        return tuple(
            flat[slot * self.block_bytes : (slot + 1) * self.block_bytes] for slot in self.slot_ids
        )


def save_from_slots(
    storage: SessionStorage,
    session_id: str,
    primary: memoryview,
    transfer: SlotTransfer,
    *,
    expected_reference: SessionReference | None = None,
) -> SessionReference:
    """Save a complete snapshot from pinned CPU slots for an authorized session."""
    views = transfer.views(primary)
    chunks = {index: bytes(view) for index, view in enumerate(views, start=1)}
    chunks[_KEY_TABLE] = json.dumps([key.hex() for key in transfer.keys], separators=(",", ":")).encode()
    return storage.save(session_id, chunks, expected_reference=expected_reference)


def _read_key_table(chunks: dict[int, bytes]) -> dict[bytes, bytes]:
    try:
        table = json.loads(chunks[_KEY_TABLE])
        if not isinstance(table, list) or set(chunks) != set(range(len(table) + 1)):
            raise ValueError
        keys = [bytes.fromhex(key) for key in table]
        if any(not key for key in keys) or len(set(keys)) != len(keys):
            raise ValueError
        return {key: chunks[index] for index, key in enumerate(keys, start=1)}
    except (KeyError, TypeError, ValueError) as error:
        raise IntegrityError("invalid authenticated block key table") from error


def load_into_slots(
    storage: SessionStorage,
    session_id: str,
    primary: memoryview,
    transfer: SlotTransfer,
    *,
    reference: SessionReference | None = None,
) -> None:
    """Validate every requested block before modifying any destination slot."""
    if primary.readonly:
        raise ValueError("destination CPU buffer must be writable")
    views = transfer.views(primary)
    with storage.read_snapshot(session_id, reference=reference) as chunks:
        blocks = _read_key_table(chunks)
        selected = []
        for key in transfer.keys:
            block = blocks.get(key)
            if block is None or len(block) != transfer.block_bytes:
                raise IntegrityError("an authenticated block is missing or has the wrong size")
            selected.append(block)
        for view, block in zip(views, selected, strict=True):
            view[:] = block
