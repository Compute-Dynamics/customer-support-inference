"""Scan staged Git blobs and explicit publication paths without printing matches."""

import argparse
import json
import re
import subprocess
from collections import Counter
from pathlib import Path

RULES = {
    "private_key": rb"-----BEGIN (?:[A-Z0-9]+ )*PRIVATE KEY(?: BLOCK)?-----",
    "provider_token": rb"\b(?:gh[pousr]_[A-Za-z0-9]{28,}|github_pat_[A-Za-z0-9_]{35,}|hf_[A-Za-z0-9]{29,}|(?:AKIA|ASIA)[A-Z0-9]{16}|sk-(?:proj-|ant-|live-|test-)?[A-Za-z0-9_-]{30,}|xox[baprs]-[A-Za-z0-9-]{15,}|AIza[A-Za-z0-9_-]{35}|glpat-[A-Za-z0-9_-]{20,}|pypi-[A-Za-z0-9_-]{35,})\b",
    "literal_credential": rb"""(?i)\b(?:api[_-]?key|access[_-]?token|auth[_-]?token|client[_-]?secret|secret[_-]?key|password)\b["']?\s*[:=]\s*["'][A-Za-z0-9_/+=.!@#$%^&*-]{12,}["']""",
    "url_credentials": rb"\b(?:https?|postgres(?:ql)?|mysql|redis|amqps?|mongodb(?:\+srv)?)://[^\s/@:]+:[^\s/@]+@",
    "bearer_or_jwt": rb"(?i)\bBearer\s+[A-Za-z0-9_.-]{24,}|\beyJ[A-Za-z0-9_-]{8,}\.eyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{12,}",
    "home_path": rb"/(?:Users|home)/[A-Za-z0-9_.-]+/",
    "email": rb"(?i)\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b",
}
SENSITIVE_PATH = re.compile(
    r"(?i)(?:^|/)(?:\.env(?:\.|$)|\.aws(?:/|$)|\.ssh(?:/|$)|credentials(?:\.|/|$)|"
    r"secrets?(?:\.|/|$)|id_(?:ed25519|rsa)(?:\.|/|$))|\.(?:pem|p12|pfx|key)$"
)


def git(*args):
    return subprocess.check_output(["git", *args])


def nul_paths(result):
    return [path for path in result.decode(errors="surrogateescape").split("\0") if path]


def scan(scope, path, body):
    findings = []
    masked_path = path.encode(errors="surrogateescape")
    for pattern in RULES.values():
        masked_path = re.sub(pattern, b"[redacted]", masked_path)
    display_path = masked_path.decode(errors="surrogateescape")
    if SENSITIVE_PATH.search(path):
        findings.append({"scope": scope, "path": display_path, "rule": "sensitive_filename"})
    if display_path != path:
        findings.append({"scope": scope, "path": display_path, "rule": "sensitive_path_value"})
    binary = b"\0" in body[:4096]
    for name, pattern in RULES.items():
        matches = list(re.finditer(pattern, body))
        if matches:
            findings.append({
                "scope": scope, "path": display_path, "rule": name,
                "count": len(matches),
                "lines": [] if binary else sorted({body.count(b"\n", 0, match.start()) + 1 for match in matches}),
            })
    return findings, binary


def audit(includes):
    index = nul_paths(git("diff", "--cached", "--name-only", "--diff-filter=ACMR", "-z"))
    working = nul_paths(git("ls-files", "-z", "--cached", "--others", "--exclude-standard", "--", *includes)) if includes else []
    counts = Counter(index=len(index), working=len(set(working)))
    findings = []
    for scope, paths in (("index", index), ("working", sorted(set(working)))):
        for path in paths:
            location = Path(path)
            if scope == "working" and location.is_symlink():
                body = str(location.readlink()).encode()
            else:
                body = git("show", f":{path}") if scope == "index" else location.read_bytes()
            matches, binary = scan(scope, path, body)
            counts[f"{scope}_binary"] += binary
            findings.extend(matches)
    return {"scanned": counts, "findings": findings}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs="*", help="additional working-tree paths to scan")
    args = parser.parse_args()
    result = audit(args.paths)
    print(json.dumps(result, indent=2))
    raise SystemExit(1 if result["findings"] else 0)


if __name__ == "__main__":
    main()
