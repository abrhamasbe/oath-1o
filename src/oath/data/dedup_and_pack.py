"""MinHash LSH (Jaccard >= 0.80) + AST Structural Dedup + Leak-Free Split + Parquet Packer.

Implements Section 2.2:
1. 128-permutation universal MinHash + 16-band LSH candidate index with exact MinHash Jaccard check.
2. Normalized Python AST / whitespace-canonical structural SHA-256 deduplication.
3. Ancestry-grouped split assignment (`source_repo`, `problem_family_id`, `template_id`) BEFORE
   multi-mode (`none`/`low`/`high`) variant emission so zero problem families leak across splits.
4. Writes Zstandard-compressed Apache Parquet shards + `SHA256SUMS`.
"""

from __future__ import annotations

import ast
import hashlib
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from oath.data.schemas import CURATED_PARQUET_SCHEMA, CuratedTrainingRecord
from oath.export.checksums import write_sha256_manifest


_MERSENNE_61 = (1 << 61) - 1


def compute_ast_structural_hash(text: str) -> str:
    """Compute identifier-alpha-normalized AST hash for Python code or token-normalized hash otherwise."""
    code_match = re.search(r"```python\n(.*?)```", text, re.DOTALL)
    candidate = code_match.group(1) if code_match else text
    try:
        tree = ast.parse(candidate)
        for node in ast.walk(tree):
            if isinstance(node, ast.Name):
                node.id = "_"
            elif isinstance(node, ast.arg):
                node.arg = "_"
        structural = ast.dump(tree, annotate_fields=True, include_attributes=False)
        return hashlib.sha256(structural.encode("utf-8")).hexdigest()
    except SyntaxError:
        normalized = re.sub(r"\s+", " ", candidate.strip().lower())
        return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


class MinHashLSHIndex:
    """Deterministic 128-permutation MinHash + Banded LSH near-duplicate detector."""

    def __init__(
        self,
        num_perm: int = 128,
        num_bands: int = 16,
        jaccard_threshold: float = 0.80,
        seed: int = 20261126,
    ) -> None:
        if num_perm % num_bands != 0:
            raise ValueError("num_perm must be divisible by num_bands")
        self.num_perm = num_perm
        self.num_bands = num_bands
        self.rows_per_band = num_perm // num_bands
        self.jaccard_threshold = jaccard_threshold

        rng = np.random.default_rng(seed)
        self._a = rng.integers(1, _MERSENNE_61 - 1, size=(1, num_perm), dtype=np.uint64)
        self._b = rng.integers(0, _MERSENNE_61 - 1, size=(1, num_perm), dtype=np.uint64)

        self._signatures: dict[str, np.ndarray] = {}
        self._buckets: list[dict[bytes, list[str]]] = [{} for _ in range(num_bands)]

    def compute_signature(self, text: str, shingle_k: int = 5) -> np.ndarray:
        norm = re.sub(r"\s+", " ", text.strip().lower())
        tokens = re.findall(r"[a-z0-9_]+|[^\s\w]", norm)
        if len(tokens) < shingle_k:
            shingles = [" ".join(tokens).encode("utf-8")]
        else:
            shingles = [
                " ".join(tokens[i : i + shingle_k]).encode("utf-8")
                for i in range(len(tokens) - shingle_k + 1)
            ]

        # Cap to 4096 evenly-spaced token 5-grams on very long 64K files for bounded O(1) speed
        if len(shingles) > 4096:
            step = len(shingles) // 4096
            shingles = shingles[::step][:4096]

        raw_hashes = np.array(
            [
                int.from_bytes(hashlib.blake2b(sh, digest_size=8).digest(), "little") & _MERSENNE_61
                for sh in set(shingles)
            ],
            dtype=np.uint64,
        )[:, None]

        permuted = (raw_hashes * self._a + self._b) % np.uint64(_MERSENNE_61)
        return permuted.min(axis=0)

    def check_and_insert(self, doc_id: str, text: str) -> tuple[bool, str | None]:
        """Return `(is_duplicate, matched_doc_id)` and insert `doc_id` if unique."""
        sig = self.compute_signature(text)
        candidates: set[str] = set()
        for band_idx in range(self.num_bands):
            start = band_idx * self.rows_per_band
            band_key = sig[start : start + self.rows_per_band].tobytes()
            for existing_id in self._buckets[band_idx].get(band_key, ()):
                candidates.add(existing_id)

        for cand_id in candidates:
            est_jaccard = float(np.mean(sig == self._signatures[cand_id]))
            if est_jaccard >= self.jaccard_threshold:
                return True, cand_id

        self._signatures[doc_id] = sig
        for band_idx in range(self.num_bands):
            start = band_idx * self.rows_per_band
            band_key = sig[start : start + self.rows_per_band].tobytes()
            self._buckets[band_idx].setdefault(band_key, []).append(doc_id)
        return False, None


def assign_ancestry_split(
    record: CuratedTrainingRecord,
    seed: int = 20261126,
    train_ratio: float = 0.94,
    dev_ratio: float = 0.03,
) -> str:
    """Assign `train` / `dev` / `test` deterministically from ancestry keys (`source_repo`, `problem_family_id`, `template_id`).

    For synthetic/counterfactual template corpora (`octanon/*`), groups strictly by `(source_repo, template_id)`
    so zero variants of the same template ever cross between `train`, `dev`, and `test`!
    """
    if record.locked_split in ("train", "dev", "test"):
        return record.locked_split

    if record.source_dataset.startswith("octanon/") or record.source_repo.startswith("octanon/"):
        ancestry_key = f"{seed}::{record.source_repo}::{record.template_id}"
    else:
        ancestry_key = f"{seed}::{record.source_repo}::{record.problem_family_id}::{record.template_id}"
    digest_int = int.from_bytes(hashlib.sha256(ancestry_key.encode("utf-8")).digest()[:8], "big")
    u = digest_int / float(1 << 64)
    if u < train_ratio:
        return "train"
    if u < (train_ratio + dev_ratio):
        return "dev"
    return "test"


@dataclass(frozen=True)
class PackManifestSummary:
    kept_records: int
    dropped_duplicates: int
    split_counts: dict[str, int]
    bucket_counts: dict[str, int]
    parquet_files: list[Path]


def deduplicate_and_pack_parquet(
    records: Iterable[CuratedTrainingRecord],
    output_dir: str | Path,
    jaccard_threshold: float = 0.80,
    seed: int = 20261126,
    train_ratio: float = 0.94,
    dev_ratio: float = 0.03,
) -> PackManifestSummary:
    """Deduplicate across problem families (preserving sibling mode triplets) and write Parquet splits."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    lsh = MinHashLSHIndex(jaccard_threshold=jaccard_threshold, seed=seed)
    ast_hashes: dict[str, str] = {}  # structural_hash -> problem_family_id
    accepted_families: set[str] = set()
    rejected_families: set[str] = set()

    split_buckets: dict[str, list[dict[str, object]]] = {"train": [], "dev": [], "test": []}
    bucket_counts: dict[str, int] = {}
    dropped_dups = 0

    for rec in records:
        fam_key = f"{rec.source_repo}::{rec.problem_family_id}"
        if fam_key in rejected_families:
            dropped_dups += 1
            continue

        if fam_key not in accepted_families:
            # Deduplicate at problem-family level so sibling `none`/`low`/`high` modes stay paired
            dedup_probe = f"{rec.prompt}\n{rec.final_answer}"
            struct_h = compute_ast_structural_hash(rec.final_answer)
            if struct_h in ast_hashes and ast_hashes[struct_h] != fam_key:
                rejected_families.add(fam_key)
                dropped_dups += 1
                continue

            is_dup, _ = lsh.check_and_insert(fam_key, dedup_probe)
            if is_dup:
                rejected_families.add(fam_key)
                dropped_dups += 1
                continue

            ast_hashes[struct_h] = fam_key
            accepted_families.add(fam_key)

        split = assign_ancestry_split(rec, seed=seed, train_ratio=train_ratio, dev_ratio=dev_ratio)
        row_dict = rec.to_arrow_dict()
        row_dict["locked_split"] = split
        split_buckets[split].append(row_dict)
        bucket_counts[rec.domain_bucket] = bucket_counts.get(rec.domain_bucket, 0) + 1

    written_files: list[Path] = []
    for split_name, rows in split_buckets.items():
        if not rows:
            continue
        table = pa.Table.from_pylist(rows, schema=CURATED_PARQUET_SCHEMA)
        out_pq = out_dir / f"{split_name}_00000.parquet"
        pq.write_table(table, out_pq, compression="zstd")
        written_files.append(out_pq)

    write_sha256_manifest(out_dir)

    return PackManifestSummary(
        kept_records=sum(len(v) for v in split_buckets.values()),
        dropped_duplicates=dropped_dups,
        split_counts={k: len(v) for k, v in split_buckets.items()},
        bucket_counts=bucket_counts,
        parquet_files=written_files,
    )
