from __future__ import annotations

import json
from pathlib import Path
from typing import Callable


class BPETokenizer:

    def __init__(self, merges: list[tuple[int, int]]) -> None:
        self.merges = merges
        self.base_vocab_size = 256
        self.vocab_size = self.base_vocab_size + len(merges)

        # Map pair -> rank (merge order).
        self.merge_ranks: dict[tuple[int, int], int] = {
            pair: rank for rank, pair in enumerate(merges)
        }

        # Map token id -> raw bytes represented by that token.
        self.id_to_bytes: dict[int, bytes] = {
            i: bytes([i]) for i in range(self.base_vocab_size)
        }
        for idx, (left, right) in enumerate(merges, start=self.base_vocab_size):
            self.id_to_bytes[idx] = self.id_to_bytes[left] + self.id_to_bytes[right]

    @classmethod
    def train(
        cls,
        text: str,
        vocab_size: int,
        min_pair_freq: int = 2,
        progress_callback: Callable[[int, int, tuple[int, int], int], None] | None = None,
    ) -> "BPETokenizer":
        
        if vocab_size < 256:
            raise ValueError("vocab_size must be >= 256 for byte-level BPE.")

        token_ids = list(text.encode("utf-8"))
        merges: list[tuple[int, int]] = []
        next_id = 256
        total_possible_merges = max(0, vocab_size - 256)

        while next_id < vocab_size and len(token_ids) >= 2:
            # Count adjacent pair frequencies
            pair_counts: dict[tuple[int, int], int] = {}
            for i in range(len(token_ids) - 1):
                pair = (token_ids[i], token_ids[i + 1])
                pair_counts[pair] = pair_counts.get(pair, 0) + 1

            if not pair_counts:
                break

            # Pick best pair: highest frequency, then lexicographically smaller
            best_pair, best_count = min(
                pair_counts.items(), key=lambda item: (-item[1], item[0])
            )

            if best_count < min_pair_freq:
                break

            merges.append(best_pair)
            token_ids = cls._replace_pair(token_ids, best_pair, next_id)

            if progress_callback is not None:
                progress_callback(len(merges), total_possible_merges, best_pair, best_count)

            next_id += 1

        return cls(merges)

    def encode(self, text: str) -> list[int]:
        if not text:
            return []

        token_ids = list(text.encode("utf-8"))

        # Repeatedly apply the highest-priority merge present in the sequence
        for merge_rank, pair in enumerate(self.merges):
            merged_id = self.base_vocab_size + merge_rank
            token_ids = self._replace_pair(token_ids, pair, merged_id)

        return token_ids

    def decode(self, ids: list[int]) -> str:
        if not ids:
            return ""

        raw_bytes = b"".join(self.id_to_bytes[token_id] for token_id in ids)
        return raw_bytes.decode("utf-8", errors="replace")

    def save(self, path: str) -> None:
        output_path = Path(path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with output_path.open("w", encoding="utf-8") as f:
            json.dump({"merges": self.merges}, f)

    @classmethod
    def load(cls, path: str) -> "BPETokenizer":
        with Path(path).open("r", encoding="utf-8") as f:
            payload = json.load(f)
        merges_raw = payload.get("merges", [])
        merges = [tuple(pair) for pair in merges_raw]
        return cls(merges)

    @staticmethod
    def _replace_pair(
        token_ids: list[int],
        pair: tuple[int, int],
        new_token_id: int,
    ) -> list[int]:
        
        result: list[int] = []
        i = 0
        while i < len(token_ids):
            if (
                i + 1 < len(token_ids)
                and token_ids[i] == pair[0]
                and token_ids[i + 1] == pair[1]
            ):
                result.append(new_token_id)
                i += 2
            else:
                result.append(token_ids[i])
                i += 1
        return result
