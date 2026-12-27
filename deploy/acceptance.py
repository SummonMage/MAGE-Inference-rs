#!/usr/bin/env python3
"""Run real Draft/Full acceptance against an already running v1 service.

Set MAGE_TOKEN, then pass the loopback HTTP or remote HTTPS origin and a new
private evidence directory. No weights are fetched and no jobs besides the
two requested here are submitted.
"""

import argparse
import hashlib
import json
import os
import pathlib
import struct
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid

PROMPT = "A red ceramic lighthouse beside a calm sea, watercolor"
LIMIT = 16 * 1024 * 1024


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("origin")
    parser.add_argument("evidence", type=pathlib.Path)
    parser.add_argument("--deadline-seconds", type=int, default=2400)
    parser.add_argument("--requests-from", type=pathlib.Path, help="reuse the exact request IDs and payloads from an earlier evidence directory")
    args = parser.parse_args()
    url = urllib.parse.urlsplit(args.origin)
    if (url.scheme != "https" and not (
            url.scheme == "http" and url.hostname in {"127.0.0.1", "::1"}
    )) or not url.hostname or url.username or url.password or url.query or url.fragment or url.path not in {"", "/"}:
        parser.error("use an HTTPS origin or a loopback HTTP origin")
    token = os.environ.get("MAGE_TOKEN")
    if not token:
        parser.error("set MAGE_TOKEN without putting the token on the command line")
    args.evidence.mkdir(mode=0o700)
    opener = urllib.request.build_opener(NoRedirect(), urllib.request.ProxyHandler({}))
    headers = {
        "Authorization": f"Bearer {token}",
        "X-MAGE-Protocol-Version": "1",
        "Content-Type": "application/json",
    }

    def call(path, body=None, media=False):
        data = None if body is None else json.dumps(body).encode()
        request = urllib.request.Request(args.origin.rstrip("/") + "/v1/" + path, data, headers)
        with opener.open(request, timeout=60) as response:
            if response.headers.get("X-MAGE-Protocol-Version") != "1":
                raise RuntimeError("protocol version mismatch")
            if not media:
                return json.load(response)
            return response.headers, response.read(LIMIT + 1)

    caps = call("capabilities")
    model = next(model for model in caps["models"] if model["id"] == "ideogram")
    if not model["ready"]:
        raise RuntimeError(model["not_ready"])
    for preset, side, steps in (("draft", 384, 4), ("full", 512, 12)):
        request = dict(
            request_id=str(uuid.uuid4()), model="ideogram", prompt=PROMPT, seed=2026, preset=preset,
        )
        if args.requests_from:
            request = json.loads((args.requests_from / (preset + ".json")).read_text())["request"]
        job = call("jobs", request)["job_id"]
        if call("jobs", request)["job_id"] != job:
            raise RuntimeError("identical submit returned a different job")
        deadline = time.monotonic() + args.deadline_seconds
        while True:
            status = call("jobs/" + job)
            if status["state"] not in {"queued", "running"}:
                break
            if time.monotonic() >= deadline:
                raise TimeoutError(f"job {job} is still active; cancel or query it explicitly")
            time.sleep(1)
        evidence = dict(request=request, job=status)
        path = args.evidence / (preset + ".json")
        path.write_text(json.dumps(evidence, indent=2) + "\n")
        if status["state"] != "succeeded":
            raise RuntimeError(f"{preset} failed: {status['failure']}")
        if status["parameters"] != dict(width=side, height=side, steps=steps, seed=2026):
            raise RuntimeError("effective parameters do not match the preset")
        start = time.monotonic()
        fields, png = call("jobs/" + job + "/result", media=True)
        evidence["transfer_ms"] = round((time.monotonic() - start) * 1000, 3)
        asset = status["result"]
        if not (
            fields.get("Content-Type") == asset["media_type"] == "image/png"
            and int(fields["Content-Length"]) == asset["byte_length"] == len(png) <= LIMIT
            and fields.get("X-MAGE-Sha256") == asset["sha256"] == hashlib.sha256(png).hexdigest()
            and png[:8] == b"\x89PNG\r\n\x1a\n"
            and struct.unpack(">II", png[16:24]) == (side, side)
        ):
            raise RuntimeError("result did not match the published metadata")
        (args.evidence / (preset + ".png")).write_bytes(png)
        path.write_text(json.dumps(evidence, indent=2) + "\n")
        print(json.dumps(evidence), flush=True)


if __name__ == "__main__":
    main()
