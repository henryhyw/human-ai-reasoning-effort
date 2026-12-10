"""Print a model response using the numbering in its annotations."""

import argparse
import csv
import json
import re
import textwrap
from hashlib import sha256
from itertools import islice
from pathlib import Path
import sys

from source_files import MODEL_RESPONSES, fetch

INDEX = Path(__file__).resolve().parent / "data/process/model_trace_index.csv"


def numbered_lines(text, keep_whitespace=False):
    lines = (
        line
        for paragraph in text.split("\n")
        for line in (
            textwrap.wrap(
                paragraph,
                width=110,
                replace_whitespace=False,
                drop_whitespace=not keep_whitespace,
            )
            or [""]
        )
    )
    return "".join(f"L{number:04d}  {line}\n" for number, line in enumerate(lines, 1))


def numbered_units(text):
    """Number the sentences and list entries used for additional checks."""
    units = []
    for paragraph in re.finditer(r"\S[\s\S]*?(?=\n\s*\n|\Z)", text):
        start = paragraph.start()
        for boundary in re.finditer(
            r"(?<=[.!?])\s+(?=[A-Z])|\n(?=\s*[-*#])|\Z", paragraph.group()
        ):
            end = paragraph.start() + boundary.start()
            unit = " ".join(text[start:end].split())
            if unit:
                units.append(unit)
            start = paragraph.start() + boundary.end()
    return "".join(f"U{number:04d}  {unit}\n" for number, unit in enumerate(units, 1))


def source_record(identifier):
    with INDEX.open(newline="", encoding="utf-8") as file:
        source = next(
            (entry for entry in csv.DictReader(file) if entry["trace"] == identifier),
            None,
        )
    if source is None:
        raise ValueError(
            f"Unknown record {identifier}. See {INDEX.name} for record IDs."
        )
    file_path = fetch(source["file"], MODEL_RESPONSES)
    csv.field_size_limit(10_000_000)
    with file_path.open(newline="", encoding="utf-8") as file:
        row = int(source["row"])
        record = next(islice(csv.DictReader(file), row, row + 1))
    reasoning, answer = record["reasoning_trace"], record["final_response"]
    if source["sample"]:
        sample = int(source["sample"])
        reasoning = json.loads(reasoning)[sample] or ""
        answer = json.loads(answer)[sample] or ""
        text = (
            f"TRACE {identifier}\n=== REASONING (line-numbered) ===\n"
            + numbered_lines(reasoning)
            + f"\n=== FINAL RESPONSE ===\n{answer}\n"
        )
    elif source["numbered_sha256"]:
        text = numbered_lines(
            f"=== REASONING ===\n{reasoning}\n=== FINAL RESPONSE ===\n{answer}",
            keep_whitespace=True,
        )
    else:
        return numbered_units(reasoning)
    if sha256(text.encode()).hexdigest() != source["numbered_sha256"]:
        raise ValueError(
            f"The numbered text for {identifier} differs from the annotation source."
        )
    return text


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("record", help="An annotation record ID, such as T021")
    args = parser.parse_args()
    sys.stdout.write(source_record(args.record))


if __name__ == "__main__":
    main()
