"""Log server-side MLX batch events in a separate diagnostic run."""

import json
import os
import time
from pathlib import Path
from unittest.mock import patch

from mlx_lm import server


def main():
    with Path(os.environ["BATCH_EVENTS_PATH"]).open("w") as stream:
        original = server.BatchGenerator.next
        insert = server.BatchGenerator.insert_segments

        def emit(event):
            stream.write(json.dumps(event) + "\n")
            stream.flush()

        def observed_next(batch):
            start = time.perf_counter_ns()
            prompts, outputs = original(batch)
            if prompts or outputs:
                emit({
                    "event": "step", "start_ns": start, "end_ns": time.perf_counter_ns(),
                    "prompt_uids": [item.uid for item in prompts],
                    "decode_uids": [item.uid for item in outputs],
                })
            return prompts, outputs

        def observed_insert(batch, *args, **kwargs):
            result = insert(batch, *args, **kwargs)
            emit({"event": "admit", "at_ns": time.perf_counter_ns(), "uids": result})
            return result

        with (
            patch.object(server.BatchGenerator, "next", observed_next),
            patch.object(server.BatchGenerator, "insert_segments", observed_insert),
        ):
            server.main()


if __name__ == "__main__":
    main()
