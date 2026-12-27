#!/usr/bin/env python3
"""Offline checkpoint evidence. See VALIDATION.md for the fixture contract."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import statistics
import struct
import subprocess
import sys
import tomllib

from check_operations import public_operations

ROOT = Path(__file__).resolve().parents[1]
INVENTORY = tomllib.loads((ROOT / "deploy/operations.toml").read_text())
OPS = public_operations(INVENTORY)
FIELDS = ("peak_ram_bytes", "peak_vram_bytes", "cpu_fallbacks",
          "uploaded_bytes", "readback_bytes", "elapsed_ms")
BRIDGE = ["cargo", "test", "--locked", "--offline", "-p", "mage-inference-server",
          "--test", "catalogue", "checkpoint_matrix", "--", "--ignored", "--exact", "--nocapture"]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_bytes())


def write(path, data):
    path.write_text(json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + "\n")


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def files(folder):
    return {p.name: digest(p) for p in sorted(folder.iterdir()) if p.is_file()}


def mesh(vertices, faces):
    require(vertices and faces, "empty mesh")
    for v in vertices:
        require(len(v) == 3 and all(math.isfinite(x) for x in v), "invalid vertex")
    for f in faces:
        require(len(f) == 3 and len(set(f)) == 3 and
                all(type(i) is int and 0 <= i < len(vertices) for i in f), "invalid face")
    return {"vertices": len(vertices), "faces": len(faces)}


def glb(path):
    data = path.read_bytes()
    magic, version, total, size, kind = struct.unpack_from("<4sIII4s", data)
    require((magic, version, total, kind) == (b"glTF", 2, len(data), b"JSON"), "invalid GLB")
    doc = json.loads(data[20:20 + size])
    length, kind = struct.unpack_from("<I4s", data, 20 + size)
    blob = memoryview(data)[28 + size:]
    require(kind == b"BIN\0" and length == len(blob), "invalid binary chunk")

    def values(index, position):
        a = doc["accessors"][index]
        view = doc["bufferViews"][a["bufferView"]]
        require(a["type"] == ("VEC3" if position else "SCALAR"), "invalid accessor")
        fmt = ({5126: "<3f"} if position else {5121: "<B", 5123: "<H", 5125: "<I"})
        item = struct.Struct(fmt[a["componentType"]])
        step = view.get("byteStride", item.size)
        start = view.get("byteOffset", 0)
        offset = a.get("byteOffset", 0)
        end = offset + (a["count"] - 1) * step + item.size
        require(step >= item.size and start >= 0 and offset >= 0 and
                end <= view["byteLength"] <= length - start, "accessor outside buffer")
        return [item.unpack_from(blob, start + offset + i * step) for i in range(a["count"])]

    parts = []
    for obj in doc["meshes"]:
        for p in obj["primitives"]:
            require(p.get("mode", 4) == 4, "expected triangles")
            vertices = values(p["attributes"]["POSITION"], True)
            indices = ([v for v, in values(p["indices"], False)]
                       if "indices" in p else range(len(vertices)))
            parts.append(mesh(vertices, [indices[i:i+3] for i in range(0, len(indices), 3)]))
    require(parts, "no primitives")
    return {"parts": parts}


def inspect(op, folder):
    if op == "minilm.embed":
        rows = read(folder / "embeddings.json")
        require(rows and all(len(row) == 384 and all(math.isfinite(x) for x in row)
                             and any(row) for row in rows), "invalid MiniLM vectors")
        return {"vectors": len(rows)}
    if op == "qwen3-vl.review":
        review = read(folder / "stdout")
        require(type(review["score"]) is int and 0 <= review["score"] <= 100
                and type(review["accepted"]) is bool
                and isinstance(review["reason"], str) and review["reason"].strip(),
                "invalid review")
        return {"score": review["score"]}
    if op == "hunyuan3d.mesh":
        obj = read(folder / "result.json")
        return mesh(obj["vertices"], obj["faces"])
    if op.endswith((".mesh", ".bake", ".refine", ".texture")):
        return glb(folder / "result.glb")
    ext = {"wan22": "mp4", "ltx-video": "mp4", "dasheng-audiogen": "wav",
           "moss-soundeffect": "wav"}.get(op.split(".")[0], "png")
    path = folder / ("mask.png" if op == "u2netp.segment" else f"result.{ext}")
    stream = "a:0" if ext == "wav" else "v:0"
    info = json.loads(subprocess.check_output([
        "ffprobe", "-v", "error", "-select_streams", stream, "-show_entries",
        "stream=width,height,sample_rate,channels,duration", "-of", "json", path]))["streams"][0]
    subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-xerror", "-i", path,
                    "-map", "0:" + stream, "-f", "null", "-"], check=True)
    if ext != "png":
        require(float(info["duration"]) > 0, "empty media")
    return info


def collect(case, op, modes, runs, strict, expected, backend="auto"):
    capabilities = read(case / "capabilities.json")
    samples = []
    for n in range(runs):
        for mode in modes:
            require(op in capabilities[mode], f"{op} not advertised by {mode}")
            tag = f"{mode}-{n}"
            folder = case / tag
            output = files(folder)
            require(output and (not samples or output == samples[0]["sha256"]),
                    f"{tag} output differs from first run")
            if expected is not None:
                require(expected == output, f"{tag} differs from golden")
            trace_path = case / f"{tag}.trace.json"
            trace = read(trace_path) if trace_path.exists() else {}
            if mode == "local" and backend != "auto":
                require(trace.get("backend") == backend, f"expected local backend {backend}")
            metrics = {key: trace.get(key) for key in FIELDS}
            for key, value in metrics.items():
                require((value is None and not strict) or (type(value) is int and value >= 0),
                        f"{tag}: missing or invalid {key}")
            wall = float((case / f"{tag}.seconds").read_text()) * 1000
            require(math.isfinite(wall) and wall > 0, "invalid wall time")
            samples.append({"mode": mode, "run": n, "phase": "cold" if not n else "repeat",
                            "wall_ms": wall,
                            "sha256": output, "quality": inspect(op, folder),
                            "backend": trace.get("backend"), **metrics})
    summary = {}
    for mode in modes:
        cold, *repeats = [s["wall_ms"] for s in samples if s["mode"] == mode]
        summary[mode] = {"first_ms": cold,
                         "repeat_median_ms": statistics.median(repeats) if repeats else None}
    return {"samples": samples, "timing": summary}


def run_case(args, op, case):
    source = args.fixtures / op
    case.mkdir()
    request = read(source / "request.json")
    require(request["operation"] == op and isinstance(request["params"], dict),
            "invalid fixture request")
    request.update(runs=args.runs, mode=args.mode)
    write(case / "request.json", request)
    shutil.copytree(source / "inputs", case / "inputs")
    write(case / "inputs.json", files(case / "inputs"))
    golden = source / "golden.json"
    expected = read(golden) if args.release or golden.exists() else None
    if args.release:
        require(isinstance(expected, dict) and expected, "missing golden output hashes")
    env = dict(os.environ, MAGE_CASE=str(case), MAGE_TRACE="1",
               MAGE_BACKEND=args.backend, MAGE_VRAM_GIB=str(args.vram_gib))
    if args.mode != "remote":
        env["MAGE_PACKAGES"] = str(args.packages.resolve())
    else:
        env.pop("MAGE_PACKAGES", None)
    with (case / "bridge.log").open("w") as log:
        subprocess.run(BRIDGE, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
    modes = ["local", "remote"] if args.mode == "both" else [args.mode]
    return collect(case, op, modes, args.runs, args.strict_trace, expected, args.backend)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixtures", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--packages", type=Path, default=os.getenv("MAGE_PACKAGES"))
    parser.add_argument("--mode", choices=["both", "local", "remote"], default="both")
    parser.add_argument("--operation", action="append", choices=sorted(OPS))
    parser.add_argument("--backend", choices=["auto", "cpu", "vulkan", "rocm", "cuda"],
                        default="auto")
    parser.add_argument("--vram-gib", type=int, default=16)
    parser.add_argument("--runs", type=int, default=4)
    parser.add_argument("--strict-trace", action="store_true")
    parser.add_argument("--release", action="store_true")
    args = parser.parse_args(argv)
    if args.release and (args.operation or args.mode != "both" or args.runs < 4):
        parser.error("release requires all operations, both paths and >=4 runs")
    if args.runs < 1 or args.vram_gib < 0:
        parser.error("invalid run count or VRAM budget")
    if args.backend == "cpu":
        args.vram_gib = 0
    if args.mode != "remote" and not (args.packages and args.packages.is_dir()):
        parser.error("local execution requires --packages")
    if args.mode == "remote" and not os.getenv("MAGE_MATRIX_URL"):
        parser.error("remote-only requires MAGE_MATRIX_URL")
    if args.mode != "local" and os.getenv("MAGE_MATRIX_URL") and not os.getenv("MAGE_MATRIX_TOKEN"):
        parser.error("external daemon requires MAGE_MATRIX_TOKEN")
    args.out = args.out.resolve()
    args.out.mkdir(parents=True, exist_ok=False)
    report = {"backend": args.backend, "vram_gib": args.vram_gib, "mode": args.mode,
              "runs": args.runs, "release": args.release, "operations": {}, "errors": {}}
    for op in sorted(set(args.operation or OPS)):
        try:
            report["operations"][op] = run_case(args, op, args.out / op)
            print(f"PASS {op}", flush=True)
        except (OSError, ValueError, TypeError, KeyError, IndexError, struct.error,
                subprocess.SubprocessError) as error:
            report["errors"][op] = str(error)
            print(f"FAIL {op}: {error}", file=sys.stderr)
        write(args.out / "report.json", report)
    return int(bool(report["errors"]))


if __name__ == "__main__":
    sys.exit(main())
