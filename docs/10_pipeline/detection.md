# Detection

A detector is a small model that reads an image and finds something in it. There
are two tasks: `pose` (the joints of the people in an image) and `depth` (how
near each part of the image is). Face and hand boxes and masks are meant to use
the same layer later.

Since 2026-12-05 a pose or a depth map can be the control image of a ControlNet:
the run finds it in a photo and draws it (docs/10_pipeline/controlnet.md, `PoseOf`
and `DepthOf`). The card has a "Photo: detect the pose" and a "Photo: estimate its
depth" choice, shows the result before the run, and lets the user choose the
detector when several of the task are installed (docs/10_pipeline/controlnet.md,
"The preview"). `--headless-detect` runs a detector alone.

## Where the code is

| What | Where | Needs |
|---|---|---|
| Which detectors are installed, what each says about itself | `src/detect/DetectorCatalog` | nothing |
| What a detector finds (`Keypoint`, `Box`, `Person`, `Pose`, `DepthMap`) | `src/detect/DetectTypes.hpp` | nothing |
| Depth: the size the model is given, its output as 0 to 1 | `src/detect/DepthFit` | nothing |
| Image to model input and back (letterbox, crop around a person) | `src/detect/ImageFit` | nothing |
| Person boxes from a YOLOX output | `src/detect/YoloxDecode` | nothing |
| Joints from a SimCC output | `src/detect/SimccDecode` | nothing |
| The model's 133 points as a person | `src/detect/PoseLayout` | nothing |
| What to draw of a pose, and where | `src/detect/PoseDrawing` | nothing |
| A pose as JSON | `src/detect/PoseJson` | nlohmann json |
| Running a small model | `src/sd/SmallModel` | ONNX Runtime, OpenCV |
| Running the two models of a pose detector | `src/sd/PoseDetector` | ONNX Runtime, OpenCV |
| Drawing a pose | `sd::drawPose` in `src/sd/ControlImage` | OpenCV |
| Running a depth model, drawing a depth map | `src/sd/DepthDetector` | ONNX Runtime, OpenCV |

Everything in `src/detect/` is headless and covered by `domain_tests`
(`testDetection`). The rules live there; `src/sd/` only runs models and draws.

## A detector on disk

A detector is a folder: `detectors/<id>/detector.json` and the `.onnx` files it
names. The folder name is the id. The description files are in git; the model
files are not (`scripts/fetch_detectors.sh` downloads the default ones, 450 MB).
A build copies `detectors/` next to the binary.

`task` says what the detector finds, and with it which stages the description
holds (`DetectorInfo::models`, read with `poseModels()` or `depthModel()`).
`detect::select()` chooses among the detectors of one task only.

`detectors/dwpose/detector.json` is the example to copy. A pose detector has two
stages:

- `person`: where the people are. `format` is `yolox`.
- `keypoints`: the joints of each person. `format` is `simcc`, and `layout` names
  the order of the points (`coco-wholebody-133` is the only one known).

Each stage says the model file, the size of image the model reads, the order of
the colours (`rgb` or `bgr`), and `mean` and `scale` (value = (pixel - mean) /
scale). These four have no default: a wrong one gives joints in the wrong places
with no error, so a description without them is refused.

A depth detector (`detectors/depth_anything_v2_small/detector.json`) has one
stage, `depth`, with `format` `depth-map`: one image in, one grid of values out,
higher = nearer. It has no fixed `size`. `side` is the length the short side of
the image is brought to, `multiple` what both sides are rounded to, and `maxSide`
the most the long side may be (absent = twice `side`). `side` and `multiple`
have no default either. Only the small Depth Anything V2 is offered: it is
Apache-2.0, the larger ones are not for commercial use.

`detect::scan()` lists the detectors that can be used and, apart, the folders
that cannot, each with the reason (unknown format or layout, a missing value, a
model file that is not there). The app only reads formats it has a decoder for:
a new kind of model means a new decoder in `src/detect/`, not only a new JSON.

DWPose reads its joint model in BGR in its own code. Here it is given RGB: the
scores are the same on photos and better on drawn images (trial of 2026-12-05).

## Running a small model

`sd::SmallModel` opens one model for one use and gives its outputs back as
float, whatever the model's own float type. `sd::imageToPlanes()` turns a region
of an 8-bit image into the model's input. The upscaler uses the same two
(docs/10_pipeline/upscaler.md).

Detectors run on the CPU. The two sessions of a pose detector are opened for the call and released
before it returns, the first before the second is opened. Measured on the Linux
box, 512 px image, files already read once: 0.8 s for the whole call (0.6 s for
the people, 0.2 s for the joints), about 530 MB of RAM. Depth: 0.45 s, about
350 MB. Nothing is taken from the graphics card.

## What `detectPose()` does

1. The image is fitted in the person model's input (top left, grey around it).
   Boxes of class "person" over the score threshold are kept, overlaps removed.
   At most `sd::kMaxPeople` (8) people, best first.
2. No person found: the whole image is read as one person and
   `Pose::personFound` is false. This is usual on drawn characters. It is right
   when one figure fills the frame and wrong otherwise.
3. For each person the box is enlarged, given the shape of the joint model's
   input, cut out and read. Each joint is the best bin along the width and along
   the height; its score is the lower of the two.
4. The 133 points become a `Person` in the OpenPose order. The neck is the
   middle of the two shoulders and is seen only when both are.

Positions in a `Pose` are fractions of the image (0 to 1), so a pose can be
drawn at any size. A joint with a score under 0.3 (`detect::kVisibleScore`) is
not drawn, and neither are the limbs that end on it.

## What `detectDepth()` does

1. The image is resized to `detect::depthInputSize()`: short side at `side`,
   both sides the nearest multiple of `multiple` (never under one), long side
   held at `maxSide`. The shape of the image is kept as far as the rounding
   allows; nothing is padded.
2. The model gives one value per pixel of that size. `normalizeNearness()` makes
   them 0 (the farthest of this image) to 1 (the nearest). Values that are not
   numbers become 0; an image where everything is as far gives all 0.
3. `sd::drawDepth()` stretches the map to the size asked and writes it in greys,
   white for the nearest: what a depth ControlNet reads.

A `DepthMap` is relative to its image: two maps cannot be compared.

## The drawing

`detect::layoutPose()` gives the list of limbs and dots for a size;
`sd::drawPose()` paints them on black. Colours and order are those of OpenPose:
17 limbs as ellipses at 60 % of their colour, then 18 joints. The thickness
follows the size of the image the way the SDXL pose ControlNet in use was
trained (`detect::thicknessFor()`: x1 under 500 pixels on the long side, x2
under 1000, x3 under 2000, x4 from there). Hands and face are drawn only when
asked for.

## From the command line

```bash
./image_generator --headless-detect --in photo.png --out skeleton.png \
    [--json joints.json] [--detector dwpose] [--detector-dir detectors] \
    [--hands] [--face] [--width W --height H]

./image_generator --headless-detect --task depth --in photo.png --out depth.png \
    [--detector depth_anything_v2_small] [--detector-dir detectors] [--width W --height H]
```

The first writes the skeleton at the image's size (or the one given) and prints
how many people and body joints were seen; `--json` also writes the joints. The
second writes the depth in greys. Without `--task` the task is `pose`, or the
task of the detector named with `--detector`.

## Checking a detector

`scripts/golden/golden_harness.sh detect` runs the detectors on
`scripts/golden/detect/*.png`. It compares the joints with the `.pose.json`
beside each image, and the depth image with `expected/<name>.depth.png`: same
when no more than 1 % of the pixels differ by more than 8 grey levels
(`scripts/golden/detect_compare.py` for both; it needs Pillow only). It needs no SD model and
no graphics card. The comparison is within a tolerance (1.5 % of the image for
joints clearly seen), never by hash, and joints whose score is near the
threshold are left out: the output moves a little between machines.

The expected joints and depth image were written by the app itself on
2026-12-05 (Linux, CPU). The depth was looked at by eye on a photo-like image and
on two anime panels: the figures stand out from the ground in all three. It was
not compared with another implementation.
The same code was compared that day with an independent numpy implementation on
nine images: joints seen by both are within one or two steps of the model.

## Known limits

- On drawn characters the person model often finds nobody (it found one on 1 of
  7 anime panels), and legs under a cloak come out wrong. A detector trained on
  drawings has not been looked for yet.
- A person score near the threshold can fall on either side depending on how the
  image is shrunk. One panel is "found" at 0.31 with a smoothed shrink and "not
  found" at 0.25 with the plain one the app uses (the one DWPose itself uses).
- Hands: the dots hide most of the lines at x3. Not looked at, as hands are not
  used in a generation yet.
- Depth is estimated at about 518 pixels on the short side whatever the size of
  the run, then stretched: at 1024 the edges of the map are soft.
- Not tried on Windows.

## Rules

- Never guess a model's input size, colour order or normalisation: they come
  from `detector.json`.
- Never keep a detector session open after the call.
- Never call `detectPose()`, `detectDepth()` or a `makeControlImage()` that runs
  a detector on the UI thread.
- Keep rules (geometry, decoding, layout, what is drawn) in `src/detect/`, with
  a check in `domain_tests`. `src/sd/` only runs models and draws.
- Never compare a detector's output by hash.
