"""KVSec: per-session authenticated encryption and crypto-shredding for persisted KV-cache sessions."""

from .session_crypto import (
    IntegrityError,
    KeyStore,
    SessionSealer,
    write_private_file,
)

__all__ = ["IntegrityError", "KeyStore", "SessionSealer", "write_private_file"]
__version__ = "0.1.0"
