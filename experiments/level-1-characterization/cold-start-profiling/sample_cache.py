"""Sample the observable Metal cache metadata until a campaign completes."""

import argparse
import json
import subprocess
import time
from pathlib import Path

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("campaign", type=Path)
run = parser.parse_args().campaign
root = Path(subprocess.check_output(["getconf", "DARWIN_USER_CACHE_DIR"], text=True).strip())
paths = [owner / cache for owner in (root, root / "org.python.python")
         for cache in ("com.apple.metal", "com.apple.metalfe")]

deadline = time.monotonic() + 1200
with (run / "metal-cache-samples.jsonl").open("a") as out:
    while time.monotonic() < deadline:
        entries = {}
        for folder in paths:
            files = {}
            try:
                for p in (folder, *folder.rglob("*")):
                    s = p.stat()
                    files[str(p.relative_to(root))] = [s.st_size, s.st_mtime_ns]
            except OSError as error:
                files["error"] = type(error).__name__
            entries[str(folder.relative_to(root))] = files
        sample = {"wall_ns": time.time_ns(), "monotonic_ns": time.perf_counter_ns(), "caches": entries}
        out.write(json.dumps(sample) + "\n")
        out.flush()
        if (run / "summary.json").exists():
            break
        time.sleep(5)
