#!/usr/bin/env python3
"""Compare two poses written by --headless-detect --json.

    detect_compare.py EXPECTED.json GOT.json [--tol 0.015] [--score-margin 0.1]

The two agree when they have the same number of people and, person by person:
  - every joint that is clearly seen in the expected pose (score at least the
    visibility threshold plus the margin) is seen in the other, no further than
    --tol away (a fraction of the image: 0.015 is 15 pixels on 1024);
  - no joint clearly unseen in the expected pose (score under the threshold
    minus the margin) is seen in the other.
Joints near the threshold are not compared: a detector's output moves a little
between machines and ONNX Runtime versions, and they are the ones that flip.
Exit code 0 when they agree, 1 when not, 2 on a file that is not a pose.
"""
import argparse
import json
import sys

VISIBLE = 0.3   # detect::kVisibleScore
GROUPS = ("body", "leftHand", "rightHand", "face", "feet")


def load(path):
    try:
        with open(path, encoding="utf-8") as f:
            pose = json.load(f)
        people = pose["people"]
        for person in people:
            for group in GROUPS:
                for point in person[group]:
                    if len(point) != 3:
                        raise ValueError(group)
        return pose
    except (OSError, ValueError, KeyError, TypeError) as e:
        print(f"{path}: not a pose ({e})", file=sys.stderr)
        sys.exit(2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("expected")
    ap.add_argument("got")
    ap.add_argument("--tol", type=float, default=0.015)
    ap.add_argument("--score-margin", type=float, default=0.1)
    args = ap.parse_args()
    expected, got = load(args.expected), load(args.got)

    problems = []
    if expected.get("personFound", True) != got.get("personFound", True):
        problems.append("personFound differs")
    if len(expected["people"]) != len(got["people"]):
        problems.append(f"{len(expected['people'])} people expected, {len(got['people'])} found")
    compared, worst = 0, 0.0
    for n, (e, g) in enumerate(zip(expected["people"], got["people"])):
        for group in GROUPS:
            for i, (pe, pg) in enumerate(zip(e[group], g[group])):
                if pe[2] >= VISIBLE + args.score_margin:
                    compared += 1
                    if pg[2] < VISIBLE:
                        problems.append(f"person {n} {group}[{i}]: expected seen ({pe[2]:.2f}), got {pg[2]:.2f}")
                        continue
                    d = max(abs(pe[0] - pg[0]), abs(pe[1] - pg[1]))
                    worst = max(worst, d)
                    if d > args.tol:
                        problems.append(f"person {n} {group}[{i}]: {d:.4f} away (tolerance {args.tol})")
                elif pe[2] < VISIBLE - args.score_margin and pg[2] >= VISIBLE:
                    problems.append(f"person {n} {group}[{i}]: expected unseen ({pe[2]:.2f}), got {pg[2]:.2f}")

    for p in problems[:20]:
        print("  " + p)
    if len(problems) > 20:
        print(f"  ... and {len(problems) - 20} more")
    print(f"{compared} joints compared, furthest {worst:.4f} of the image"
          f" -> {'DIFFERENT' if problems else 'same'}")
    sys.exit(1 if problems else 0)


if __name__ == "__main__":
    main()
