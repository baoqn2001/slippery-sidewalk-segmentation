---
license: cc-by-4.0
pretty_name: Slippery Sidewalk Segmentation (Moscow, winter 2026)
task_categories:
- image-segmentation
task_ids:
- semantic-segmentation
size_categories:
- 1K<n<10K
tags:
- winter
- sidewalk
- ice
- slush
- snow
- specular-reflection
- pedestrian-safety
- video-frames
configs:
- config_name: default
  data_files:
  - split: train
    path: preview/train-*.parquet
  - split: validation
    path: preview/validation-*.parquet
  - split: test
    path: preview/test-*.parquet
---

# Slippery Sidewalk Segmentation

Semantic segmentation of winter sidewalk surfaces in Moscow: **glossy surface** (ice or water), **slush**, **snow** and **bare pavement**. The images are frames of walking videos taken with a handheld smartphone in daylight, at twilight and in the evening under street lighting. Each key frame comes with four neighbouring frames and a **specular reflection map S** computed from them.

The dataset accompanies the article «Сегментация скользких участков и снежной каши на тротуарах с использованием признака зеркального отражения» (*Segmentation of slippery areas and slush on sidewalks using a specular reflection feature*, NUST MISIS, 2026). Code and article: <https://github.com/baoqn2001/slippery-sidewalk-segmentation>.

## Contents

| | train | validation | test | total |
|---|---|---|---|---|
| Video groups | 3 | 2 | 3 | 8 |
| Videos | 8 | 3 | 6 | 17 |
| Duration, min | 13.5 | 2.9 | 7.8 | 24.2 |
| Key frames | 228 | 51 | 142 | 421 |
| Images (key frames and 4 neighbours each) | 1140 | 255 | 710 | 2105 |
| Labelled key frames | 196 | 30 | 79 | 305 |
| … day | 65 | 12 | 37 | 114 |
| … twilight | 57 | 0 | 14 | 71 |
| … evening | 74 | 18 | 28 | 120 |

All images are 1920×1080 JPEG. Day, twilight and evening are set by the sun elevation at recording time: above the horizon, 0 to 6° below it, and lower.

## Classes

Masks are single-channel PNG files whose pixel values are class codes. Share of pixels in labelled key frames, %:

| Value | Class | Russian name in the article | train | validation | test |
|---|---|---|---|---|---|
| 0 | background | фон | 57.4 | 44.8 | 53.6 |
| 1 | bare pavement | открытое покрытие | 21.9 | 34.4 | 29.4 |
| 2 | glossy surface (ice or water) | блестящее покрытие | 7.1 | 3.6 | 7.5 |
| 3 | snow | снег | 10.0 | 17.2 | 6.9 |
| 4 | slush | снежная каша | 3.3 | 0.0 | 2.5 |
| 255 | ignore | исключённые пиксели | 0.3 | 0.0 | 0.1 |

- Classes 1–4 and `ignore` are used only on the walkable surface: sidewalks, crossings, yard paths, step treads, yard parking lots. Everything else is background: the roadway, lawns, roadside snow banks, walls, kerb faces, cars, people, trees, poles, sky.
- **Glossy** is any surface with mirror-like reflection: puddles, water films, wet shiny pavement, ice, frozen puddles, polished packed snow. Ice and water are merged because they cannot be told apart reliably in a single frame. The labels do not separate ice from water.
- **Bare** is asphalt, tiles or concrete, dry or damp but matte, including thin patchy snow. **Snow** is loose or packed matte snow fully covering the surface. **Slush** is a thick, churned, wet mix of snow and water.
- **Ignore** marks pixels whose class cannot be established: too dark, overexposed or blurred areas, distant surface, uncertain borders.

## Files

The layout follows the `data/` folder read by the code, so a download can be passed to it as `--data-root`.

```
frames/<frame_id>.jpg                 key frame
frames/<frame_id>_n-6.jpg, _n-3, _n+3, _n+6   neighbours, 6 and 3 frames (0.2 s, 0.1 s) away
labels/<frame_id>.png                 mask, 305 files
labels/json/<split>/<frame_id>.json   labelme polygons; 310 files, 5 flagged "bad" (strong blur)
labels/label_source.csv               how each mask was made (see Labelling)
specular/<frame_id>_S.png             S map, 1024×576, 16-bit
specular/frames.csv                   per-map status and normalisation percentiles
specular/alignment.csv                homographies neighbour → key frame (at 1024×576)
specular/params.json                  parameters of S
specular_noalign/<frame_id>_S.png     S computed without alignment (H = I), for ablation
splits/train.txt, val.txt, test.txt   key frames of each split
splits/to_label_*.txt                 key frames selected for labelling
splits/segments.csv                   60 s segments used for frame names
splits/phash_cross_split.csv          near-duplicates across splits (empty)
keyframes.csv                         all 484 candidates: video, group, time, split, status, quality measures
walks.csv                             video groups: split, date, time, weather, temperature
videos.csv                            videos: group, duration, frame rate, resolution
preview/*.parquet                     Dataset Viewer preview (below)
```

Frame ids read `V05_S000_K16`: video 05, 60-second segment 000, key frame 16. Images exist for the 421 candidates with `status = ok` in `keyframes.csv`.

## Collection

The videos were recorded by the author with a smartphone camera in Moscow on 16 and 19 December 2026, in cloudy weather at −9 to −1 °C, during ordinary walking. The camera was held at chest height and tilted forward and down, so the lower part of the frame shows the pavement. There are 17 videos of 24.2 min in total at 1920×1080 and 30 frames per second.

Key frames were selected automatically. Candidates were taken every 3 s in each video, each with its neighbours 6 and 3 frames before and after. A candidate was dropped if a neighbour fell outside the video or if the frame was blurred, too dark, taken with a static camera or nearly repeated the previous key frame. 421 of 484 candidates were kept.

Videos close in time and place form groups: a video joins a group if it starts no later than 10 min after one of the group's videos or within 300 m of the start of one of them. Each of the 8 groups belongs entirely to one split. The evening validation and test groups were recorded on one evening on different parts of the same avenue; the rule would have merged them, and they were separated by hand. No validation or test key frame is within Hamming distance 6 of a key frame of another split by perceptual hash; between the two evening groups the minimum distance is 16.

## Labelling

310 key frames spread evenly in time were selected for labelling; 5 were excluded for strong blur, and 305 were labelled. Labelling had two stages. Draft masks were produced programmatically: regions were given as polygons or outlined by the segmentation model SAM 2 from point and box prompts, region classes were assigned from the appearance of the frame, and in some frames the border between two surface types was drawn by a brightness threshold. Each draft was then checked by the author and corrected where necessary (302 frames, `label_source = prelabel_corrected`). Three test frames were labelled by the author by hand with interactive SAM 2 (`label_source = manual`).

| Source | train | validation | test |
|---|---|---|---|
| `prelabel_corrected` | 196 | 30 | 76 |
| `manual` | 0 | 0 | 3 |

Overlapping polygons are resolved by class priority `ignore > glossy > slush > snow > bare`, not by drawing order.

## Specular reflection map S

The map uses a known property of reflection: the brightness of a diffuse surface hardly depends on the viewing direction, while highlights on ice and water move and change brightness when the viewpoint changes. A walking person moves the camera between the neighbouring frames, so after the neighbours are aligned to the key frame by the pavement plane, brightness on snow and matte pavement nearly coincides while brightness on glossy surfaces differs.

- Frames are reduced to 1024×576; luminance is the Y channel of YCbCr.
- The homography of each neighbour is estimated from SIFT matches in the lower 60 % of the frame with RANSAC, with ECC as a fallback, and is accepted only if optical-flow tracks of pavement points confirm it. 15 of 1684 neighbour–key pairs were rejected; no key frame was left without a map.
- With gain compensation for automatic exposure, S′ = d / (m + α‖∇L‖ + ε), where m and d are the mean and standard deviation of the aligned luminances at a pixel, α = 2 and ε = 1. The map is smoothed with a Gaussian of 2 px and mapped to [0, 1] by its 1st and 99th percentiles over the lower 60 % of the frame.
- PNG value / 65535 gives S in [0, 1]. The unnormalised value is S·(s_p99 − s_p01) + s_p01 with the percentiles in `specular/frames.csv` (values above the 99th percentile are clipped).

S is not a glossy-surface detector by itself. It is also high on vertical objects (poles, people, cars), which are off the pavement plane and shift by parallax, and per-frame normalisation raises the background level on frames without glossy areas.

## Anonymisation

Faces and licence plates were detected automatically in all 2105 images (faces: YuNet and YOLOv8n-face; plates: YOLOv9-s) and irreversibly blurred; detections were made consistent across the five frames of each key frame. EXIF metadata was removed. All key frames were inspected visually after blurring.

Before publication a further step was added:

- a face or plate box found in one frame of a five-frame chain but not in another frame of the same chain was blurred in that other frame too, with a margin for camera motion. This changed {{extra_key_frames}} key frames and {{extra_neighbour_frames}} neighbour frames; {{road_changed_pct}} % of labelled walkable-surface pixels of the key frames were affected;
- S maps were computed from frames before anonymisation and can retain the outline of nearby faces, so both S maps were flattened inside all face and plate boxes of {{s_maps_changed}} key frames ({{s_road_changed_pct}} % of labelled walkable-surface pixels).

The models in the article were trained and evaluated on the data before this step; the difference concerns almost only background pixels. The original videos, location coordinates and place names are not published. If you find an identifiable person or licence plate, please open a discussion on this page and the image will be blurred or removed.

## Dataset Viewer preview

`preview/*.parquet` repeats the labelled key frames for the Dataset Viewer: `image` (key frame), `mask` (palette PNG: pixel values are class codes, colours are orange bare, blue glossy, green snow, purple slush, grey ignore) and metadata (`frame_id`, `video_id`, `group_id`, `time_of_day`, `label_source`). Neighbours and S maps are only in the folders above.

```python
from datasets import load_dataset

test = load_dataset("{{repo_id}}", split="test")  # preview of the 79 labelled test key frames
```

To use the full data with the code of the article:

```bash
hf download {{repo_id}} --repo-type dataset --local-dir data
git clone https://github.com/baoqn2001/slippery-sidewalk-segmentation
cd slippery-sidewalk-segmentation/code
python -m train --model segformer_b2 --variant rgb_s --data-root ../../data
```

## Limitations

- Small: 305 labelled frames from one city, one phone and two days of cloudy weather.
- Glossy merges ice and water. The validation split has no slush; in train, slush comes almost only from one video.
- Glossy pixels of the test split are concentrated in a few videos: V05 holds 77.7 % of them, V14 12.7 %, V13 8.6 %. Scores on this class depend strongly on these videos.
- Most masks come from checked drafts rather than drawing from scratch (see Labelling).
- Not suitable as the only basis for safety-critical decisions.

## Licence

Creative Commons Attribution 4.0 International (CC BY 4.0).

## Citation

```bibtex
@misc{nguyen2026slippery,
  author       = {Nguyen, Quoc Bao},
  title        = {Slippery Sidewalk Segmentation: winter sidewalk frames with specular reflection maps},
  year         = {2026},
  publisher    = {Hugging Face},
  howpublished = {https://huggingface.co/datasets/{{repo_id}}}
}
```
