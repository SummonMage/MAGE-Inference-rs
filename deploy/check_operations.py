#!/usr/bin/env python3
"""Check the known Arcana operation inventory against a source checkout."""

import argparse
import json
import re
import sys
import tomllib
from pathlib import Path


def compare(label, expected, actual, errors):
    for name in sorted(expected - actual):
        errors.append(f"{label}: missing {name}")
    for name in sorted(actual - expected):
        errors.append(f"{label}: unexpected {name}")


def public_operations(catalogue):
    # Internal stages and Agent providers aren't independently installable.
    return {row[0] for row in catalogue["ports"].values()} | {
        row["operations"][0] for row in catalogue["direct"]
        if row["operations"][0] not in {"qwen3-vl.auto-review", "mage.author"}
    }


def audit(catalogue, arcana, agent):
    studio = arcana / "apps/studio"
    source = studio / "src"
    ports = (source / "windowed/generation_ports.rs").read_text()
    variants = re.search(r"\benum Port \{([^}]+)\}", ports)
    if variants is None:
        raise ValueError("cannot locate Studio's Port enum")
    exposed = set(re.findall(r"^\s*(\w+),\s*$", variants[1], re.M))
    lock = {}
    for line in Path(__file__).with_name("packages.lock").read_text().splitlines():
        if line.strip() and not line.lstrip().startswith("#"):
            if line.startswith("MAGE-Inference-rs "):
                continue
            exe, owner, revision, manifest_hash, cargo_hash = line.split()
            if exe in lock or not re.fullmatch(r"[a-f0-9]{40}", revision):
                raise ValueError(f"invalid packages.lock entry: {exe}")
            if not all(re.fullmatch(r"[a-f0-9]{64}", h) for h in [manifest_hash, cargo_hash]):
                raise ValueError(f"invalid package hash: {exe}")
            lock[exe] = (owner, revision)

    errors = []
    rows = catalogue["ports"]
    compare("Port catalogue", exposed, set(rows), errors)
    # Inspect match arms, including aliases such as TripoSr | TripoBake.
    binary = re.search(r'fn binary\(self\)[^{]*\{\s*match self \{([^}]+)\}', ports)
    if binary is None:
        raise ValueError("cannot locate Studio's Port::binary mapping")
    mapped = set()
    for arm in binary[1].split(","):
        if not arm.strip():
            continue
        variants, executable = arm.split("=>")
        for variant in re.findall(r"Self::(\w+)", variants):
            mapped.add(variant)
            if variant in rows and executable.strip() != f'"{rows[variant][1]}"':
                errors.append(f"Port::{variant}: executable differs from catalogue")
    compare("Port::binary mapping", exposed, mapped, errors)

    operations = [row[0] for row in rows.values()]
    expected = public_operations(catalogue)
    provided = {}
    script = Path(__file__).with_name("install-packages.sh").read_text()
    for exe, repo, filename in re.findall(
        r"^([\w.-]+) ([\w.-]+-rs)(?: (mage-mesh.json))?$", script, re.M
    ):
        manifest = arcana.resolve().parent / repo / (filename or "mage-package.json")
        if lock.get(exe, (None,))[0] != repo:
            errors.append(f"Unpinned repository for {exe}")
        package = json.loads(manifest.read_text())
        if package["executable"] != exe or package["version"] != 1:
            errors.append(f"Incorrect package for {exe}")
        for op in package["operations"]:
            if op in provided:
                errors.append(f"Duplicate package for {op}")
            provided[op] = exe
    compare("installed operation schemas", expected, set(provided), errors)
    compare("installer catalogue", set(lock), set(provided.values()), errors)
    for name, (op, exe, _) in rows.items():
        if provided.get(op) != exe or f'Self::{name} => "{op}"' not in ports:
            errors.append(f"Incorrect dispatch for {name}")
    if not errors:
        print(f"{len(provided)} operations across {len(set(provided.values()))} package descriptors")
    for label, root, groups in (
        ("Studio direct path", source, catalogue["direct"]),
        ("MAGE Agent path", agent, catalogue["agent"]),
    ):
        for group in groups:
            path = root / group["path"]
            if not path.is_file() or group["anchor"] not in path.read_text():
                errors.append(f"{label} changed: {group['path']}: {group['anchor']}")
            operations.extend(group["operations"])
    for name in {"windowed/generation_ports.rs", *(g["path"] for g in catalogue["direct"])}:
        path = source / name
        if path.is_file() and re.search(
            r"\b(?:Command\s*::\s*new|(?:ort|candle_core|mistralrs)\s*::)", path.read_text()
        ):
            errors.append(f"direct worker or model runtime in {name}")
    if len(set(operations)) != len(operations):
        errors.append("duplicate operation ID")
    return sorted(operations), errors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arcana", type=Path)
    parser.add_argument("--agent", type=Path, help="MAGE Agent checkout (default: beside Arcana)")
    args = parser.parse_args()
    try:
        with Path(__file__).with_name("operations.toml").open("rb") as file:
            operations, errors = audit(
                tomllib.load(file), args.arcana, args.agent or args.arcana.parent / "mage"
            )
    except (KeyError, OSError, ValueError) as error:
        parser.exit(1, f"operation audit: {error}\n")
    print(f"{len(operations)} known operation IDs (inventory only)")
    for error in errors:
        print(error, file=sys.stderr)
    return bool(errors)


if __name__ == "__main__":
    sys.exit(main())
