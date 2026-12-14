"""Summarize correlated STOP request acknowledgements from the Qt JSONL log."""
import argparse
import json
import math
from collections import defaultdict
from statistics import median


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("jsonl", help="path to logs/reaction.jsonl")
    args = parser.parse_args()
    groups = defaultdict(list)
    with open(args.jsonl, encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                sample = json.loads(line)
                groups[sample["pane"]].append(sample)
    metrics = ("first_detect_ms", "debounce_ms", "decision_to_enqueue_ms", "queue_ms", "transaction_ms", "total_ms")
    print("Publish frame -> PLC STOP request ACK; not physical stop. Successful samples only.")
    for pane, samples in sorted(groups.items()):
        print(f"Camera {pane + 1}: {len(samples)} samples")
        for key in metrics:
            values = sorted(float(s[key]) for s in samples)
            print(f"  {key}: p50={median(values):.2f} p95={values[math.ceil(len(values)*.95)-1]:.2f} max={values[-1]:.2f} ms")
    if not groups:
        print("No successful correlated samples.")


if __name__ == "__main__":
    main()
