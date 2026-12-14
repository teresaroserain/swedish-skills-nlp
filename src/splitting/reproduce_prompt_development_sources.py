from __future__ import annotations

import argparse
import csv
import io
import json
import logging
import random
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TypedDict

import numpy as np
import pandas as pd

LOGGER = logging.getLogger(__name__)
DATA_DIR = Path(__file__).resolve().parents[2] / "data"
SEED = 42
OCCUPATIONS = {"it": "IT", "journal": "journal"}
LABEL_FIELDS = {
    "hard_skills": "hard_skills_list",
    "soft_skills": "soft_skills_list",
    "distinct_skills": "distinct_skills_list",
    "must_have": "must_have_list",
    "nice_to_have": "nice_to_have_list",
}

Note = str | int | float | None


@dataclass(frozen=True)
class Advertisement:
    identifier: str
    headline: str
    description: str
    note: Note
    mentions: dict[str, tuple[str, ...]]


class PromptRecord(TypedDict):
    id: str
    headline: str
    description: str
    skills: str
    skill_count: int
    skills_len: int
    skill_type: str
    Note: Note


def read_advertisements(path: Path) -> list[Advertisement]:
    source: object = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(source, list):
        raise ValueError(f"Expected a JSON array in {path}")

    advertisements: list[Advertisement] = []
    for row_number, row in enumerate(source, start=1):
        if not isinstance(row, dict):
            raise ValueError(f"Expected an object in {path}, record {row_number}")
        identifier: object = row.get("id")
        note: object = row.get("Note")
        if identifier is None or note in (0, 1):
            continue
        if isinstance(note, str) and note.strip() in {"0", "1", "0.0", "1.0"}:
            continue

        headline: object = row.get("headline", "")
        description: object = row.get("description", "")
        if not (
            isinstance(identifier, str)
            and isinstance(headline, str)
            and isinstance(description, str)
            and (note is None or isinstance(note, str | int | float))
        ):
            raise ValueError(f"Invalid advertisement in {path}, record {row_number}")

        mentions: dict[str, tuple[str, ...]] = {}
        for field in LABEL_FIELDS.values():
            values: object = row.get(field)
            mentions[field] = (
                tuple(
                    value.strip()
                    for value in values
                    if isinstance(value, str) and value.strip()
                )
                if isinstance(values, list)
                else ()
            )

        advertisements.append(
            Advertisement(identifier, headline, description, note, mentions)
        )
    return advertisements


def records_for_label(ads: Sequence[Advertisement], field: str) -> list[PromptRecord]:
    records: list[PromptRecord] = []
    for ad in ads:
        mentions = ad.mentions[field]
        if mentions:
            serialized = " | ".join(mentions)
            records.append(
                PromptRecord(
                    id=ad.identifier,
                    headline=ad.headline,
                    description=ad.description,
                    skills=serialized,
                    skill_count=len(mentions),
                    skills_len=len(serialized),
                    skill_type=field,
                    Note=ad.note,
                )
            )
    return records


def legacy_shuffle(records: Sequence[PromptRecord]) -> list[PromptRecord]:
    order = np.random.RandomState(SEED).choice(
        len(records), len(records), replace=False
    )
    return [records[index] for index in order]


def sample_by_length(records: Sequence[PromptRecord], count: int) -> list[PromptRecord]:
    if len(records) < count:
        raise ValueError(f"Cannot sample {count} records from only {len(records)}")
    if len(records) == count:
        return list(records)

    lengths = [row["skills_len"] for row in records]
    if len(set(lengths)) == 1:
        shuffled = list(records)
        random.Random(SEED).shuffle(shuffled)
        return shuffled[:count]

    by_bin: dict[int, list[PromptRecord]] = {}
    for bin_id, row in zip(
        pd.qcut(lengths, q=5, labels=False, duplicates="drop"), records, strict=True
    ):
        by_bin.setdefault(int(bin_id), []).append(row)

    # Ascending bin order preserves the tie-breaking of the archived sampler.
    bins = sorted(by_bin)
    minimum = int(count >= len(bins))
    quotas = {
        key: min(
            len(by_bin[key]),
            max(minimum, round(count * (len(by_bin[key]) / len(records)))),
        )
        for key in bins
    }
    while sum(quotas.values()) > count:
        key = max(bins, key=quotas.__getitem__)
        quotas[key] -= 1
    while sum(quotas.values()) < count:
        key = max(bins, key=lambda key: len(by_bin[key]) - quotas[key])
        quotas[key] += 1

    selected = [
        row for key in bins for row in legacy_shuffle(by_bin[key])[: quotas[key]]
    ]
    return legacy_shuffle(selected)


def render_csv(records: Sequence[PromptRecord]) -> bytes:
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(
        stream, fieldnames=list(PromptRecord.__annotations__), lineterminator="\n"
    )
    writer.writeheader()
    writer.writerows(records)
    return stream.getvalue().encode("utf-8-sig")


def reproduce(output_dir: Path) -> None:
    snapshots: dict[Path, bytes] = {}
    for occupation, input_dir in OCCUPATIONS.items():
        ads = read_advertisements(
            DATA_DIR / "processed" / input_dir / "dataset_clean.json"
        )
        for label, field in LABEL_FIELDS.items():
            count = 30 if (occupation, label) == ("it", "distinct_skills") else 50
            relative_path = Path(occupation) / f"{label}.csv"
            result = render_csv(sample_by_length(records_for_label(ads, field), count))
            reference = DATA_DIR / "prompt_development_sources" / relative_path
            if result != reference.read_bytes():
                raise ValueError(
                    f"Reconstructed CSV differs from the released file: {reference}"
                )
            snapshots[relative_path] = result

    for relative_path, result in snapshots.items():
        destination = output_dir / relative_path
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(result)
    LOGGER.info(
        "Reproduced %d byte-identical prompt-development CSVs in %s",
        len(snapshots),
        output_dir,
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Reproduce the ten archived prompt-development CSVs."
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    reproduce(args.output_dir)


if __name__ == "__main__":
    main()
