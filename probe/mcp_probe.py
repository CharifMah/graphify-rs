#!/usr/bin/env python3
"""Drive a graphify-rs MCP server over stdio and show what each tool answers.

Usage:
    python3 probe/mcp_probe.py [--bin PATH] [--graph PATH] [--max-chars N]

The server speaks newline-delimited JSON-RPC 2.0 (one request per line, one
response per line), so the probe writes a request, reads one line, and prints a
compact summary: how many nodes, which labels show up first, and how many
characters the answer takes.
"""

import argparse
import json
import subprocess
import sys

DEFAULT_BIN = "/mnt/genesia/Genesia2-outils/graphify-rs/bin/graphify-rs"
DEFAULT_GRAPH = "/mnt/genesia/Genesia2/graphify-out/rs/graph.json"


def call(process, name, arguments, request_id):
    request = {
        "jsonrpc": "2.0",
        "id": request_id,
        "method": "tools/call",
        "params": {"name": name, "arguments": arguments},
    }
    process.stdin.write(json.dumps(request) + "\n")
    process.stdin.flush()
    line = process.stdout.readline()
    if not line:
        raise RuntimeError(f"no answer for {name}")
    return json.loads(line)


def text_of(response):
    content = response.get("result", {}).get("content", [])
    return "\n".join(part.get("text", "") for part in content)


def summarize(name, response, max_chars):
    text = text_of(response)
    is_error = response.get("result", {}).get("isError", False)
    print(f"\n=== {name} ({len(text)} chars){'  [ERROR]' if is_error else ''}")
    lines = text.splitlines()
    print("\n".join(lines[:24]))
    if len(lines) > 24 and max_chars:
        print(f"... ({len(lines) - 24} more lines)")
    return text


PROBES = [
    ("graph_stats", {}),
    ("query_graph", {"question": "Where is the nanite visible resolution code?", "budget": 800}),
    ("query_graph", {"question": "ou est la resolution des pages visibles nanite", "budget": 800}),
    ("explore", {"task": "resolution des pages visibles nanite (indirection visibles)", "budget": 1200, "max_files": 4}),
    ("get_node", {"node_id": "crates_jeu_genesia_rendu_src_nanite_rendering_passes_rs"}),
    ("smart_summary", {"level": "architecture", "budget": 900}),
    ("detect_cycles", {"max_cycles": 2}),
    ("find_similar", {"top_n": 5}),
    ("community_bridges", {"top_n": 3}),
]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--bin", default=DEFAULT_BIN)
    parser.add_argument("--graph", default=DEFAULT_GRAPH)
    parser.add_argument("--max-chars", type=int, default=1)
    options = parser.parse_args()

    process = subprocess.Popen(
        [options.bin, "serve", "--graph", options.graph],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        text=True,
    )
    try:
        for request_id, (name, arguments) in enumerate(PROBES, start=1):
            response = call(process, name, arguments, request_id)
            summarize(f"{name} {json.dumps(arguments)[:70]}", response, options.max_chars)
    finally:
        process.stdin.close()
        process.wait(timeout=10)
    return 0


if __name__ == "__main__":
    sys.exit(main())
