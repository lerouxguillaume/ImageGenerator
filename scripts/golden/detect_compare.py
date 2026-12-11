#!/usr/bin/env python3
"""Compare what the detect command gave with what is expected.

    detect_compare.py EXPECTED.json GOT.json [--tol 0.015] [--score-margin 0.1]
    detect_compare.py --image EXPECTED.png GOT.png [--grey-tol 8] [--max-frac 0.01]

Two images (a depth map) agree when they have the same size and no more than
--max-frac of their pixels differ by more than --grey-tol grey levels. Needs
Pillow, nothing else.

Two poses (the first form):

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


def compare_images(args):
    from PIL import Image, ImageChops
    try:
        a = Image.open(args.expected).convert("L")
        b = Image.open(args.got).convert("L")
    except OSError as e:
        print(f"not an image ({e})", file=sys.stderr)
        sys.exit(2)
    if a.size != b.size:
        print(f"sizes differ: {a.size} expected, {b.size} got -> DIFFERENT")
        sys.exit(1)
    histogram = ImageChops.difference(a, b).histogram()
    over = sum(histogram[args.grey_tol + 1:]) / (a.size[0] * a.size[1])
    worst = max(i for i, n in enumerate(histogram) if n)
    same = over <= args.max_frac
    print(f"{over:.4%} of the pixels over {args.grey_tol} grey levels, furthest {worst}"
          f" -> {'same' if same else 'DIFFERENT'}")
    sys.exit(0 if same else 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("expected")
    ap.add_argument("got")
    ap.add_argument("--tol", type=float, default=0.015)
    ap.add_argument("--score-margin", type=float, default=0.1)
    ap.add_argument("--image", action="store_true")
    ap.add_argument("--grey-tol", type=int, default=8)
    ap.add_argument("--max-frac", type=float, default=0.01)
    args = ap.parse_args()
    if args.image:
        compare_images(args)
    expected, got = load(args.expected), load(args.got)

    problems = []
    if expected.get("personFound", True) != got.get("personFound", True):
        problems.append("personFound differs")
    if len(expected["people"]) != len(got["people"]):
        problems.append(f"{len(expected['people'])} people expected, {len(got['people'])} found")
    compared, worst = 0, 0.0
    for n, (e, g) in enumerate(zip(expected["people"], got["people"], strict=False)):
        for group in GROUPS:
            for i, (pe, pg) in enumerate(zip(e[group], g[group], strict=False)):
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
