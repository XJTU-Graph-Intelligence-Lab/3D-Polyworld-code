import argparse
import json
from pathlib import Path

import numpy as np
from pycocotools.coco import COCO


def clean_roof(indices):
    cleaned_indices = {}
    k = 0
    for x, y in indices:
        if (x, y) not in cleaned_indices:
            cleaned_indices[(x, y)] = k
            k += 1
    for key, value in cleaned_indices.items():
        indices[value] = list(key)
    indices = indices[: len(cleaned_indices)]
    indices = np.append(indices, indices[0])
    return np.array(indices).reshape(-1, 2)


def clean_foot(indices):
    cleaned_indices = {}
    k = 0
    for x, y in indices:
        if (x, y) not in cleaned_indices:
            cleaned_indices[(x, y)] = k
            k += 1
    for key, value in cleaned_indices.items():
        indices[value] = list(key)
    indices = indices[: len(cleaned_indices)]
    return np.array(indices).reshape(-1, 2)


def scan_bad_ids(annotation_path, img_size=512, max_corner_points=320):
    coco = COCO(str(annotation_path))
    img_ids = coco.getImgIds(catIds=coco.getCatIds())

    bad_empty_vertices = []
    bad_transform_keypoints = []
    stats = {
        "total_images": len(img_ids),
        "bad_empty_vertices": 0,
        "bad_transform_keypoints": 0,
    }

    for idx in img_ids:
        ann_ids = coco.getAnnIds(imgIds=idx)
        coco_annotations = coco.loadAnns(ann_ids)

        roof_gt_index = {}
        foot_gt_index = {}
        roof_gt_indices = []
        foot_gt_indices = []
        r_k = 0
        f_k = 0

        for ann in coco_annotations:
            skip = False
            roof_corner_points = np.flip(
                np.array(ann["segmentation"][0]).reshape(-1, 2), 1
            ).astype(int)
            foot_corner_points = np.flip(
                np.array(ann["footprint_mask"]).reshape(-1, 2), 1
            ).astype(int)

            roof_corner_points = np.clip(roof_corner_points, 0, img_size - 1)
            foot_corner_points = np.clip(foot_corner_points, 0, img_size - 1)
            roof_indices = clean_roof(roof_corner_points)
            foot_indices = clean_foot(foot_corner_points)

            if len(roof_indices) - 1 != len(foot_indices):
                continue
            if roof_indices.shape[0] - 1 < 3:
                continue
            if roof_indices.shape[0] + len(roof_gt_index) > max_corner_points:
                continue

            for x, y in roof_indices[:-1]:
                if (x, y) in roof_gt_index:
                    skip = True
                    break
            for x, y in foot_indices:
                if (x, y) in foot_gt_index:
                    skip = True
                    break
            if skip:
                continue

            for x, y in roof_indices[:-1]:
                roof_gt_index[(x, y)] = r_k
                r_k += 1
            for x, y in foot_indices:
                foot_gt_index[(x, y)] = f_k
                f_k += 1
            roof_gt_indices.append(roof_indices.tolist())
            foot_gt_indices.append(foot_indices.tolist())

        roof_vertices = [v for polygon in roof_gt_indices for v in polygon[:-1]]
        foot_vertices = [v for polygon in foot_gt_indices for v in polygon]

        if len(roof_vertices) == 0 or len(foot_vertices) == 0:
            bad_empty_vertices.append(idx)
            stats["bad_empty_vertices"] += 1
            stats["bad_transform_keypoints"] += 1
            bad_transform_keypoints.append(idx)
            continue

        r_f_vertices = np.vstack((np.array(roof_vertices), np.array(foot_vertices)))
        # Albumentations keypoint preprocess crashes when the input becomes shape (0,)
        # or otherwise not [N, 2]. For our current failure mode, empty vertices already
        # capture the issue.
        if r_f_vertices.ndim != 2 or r_f_vertices.shape[1] != 2 or r_f_vertices.shape[0] == 0:
            bad_transform_keypoints.append(idx)
            stats["bad_transform_keypoints"] += 1

    return {
        "bad_ids": sorted(set(bad_transform_keypoints)),
        "bad_empty_vertices": sorted(set(bad_empty_vertices)),
        "stats": stats,
    }


def read_existing_ids(path):
    if not path.exists():
        return set()
    text = path.read_text().strip()
    if not text:
        return set()
    return {int(line.strip()) for line in text.splitlines() if line.strip()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--annotation", required=True)
    parser.add_argument("--output_bad_ids", required=True)
    parser.add_argument("--output_summary", required=True)
    parser.add_argument("--img_size", type=int, default=512)
    parser.add_argument("--max_corner_points", type=int, default=320)
    args = parser.parse_args()

    result = scan_bad_ids(
        annotation_path=Path(args.annotation),
        img_size=args.img_size,
        max_corner_points=args.max_corner_points,
    )

    bad_path = Path(args.output_bad_ids)
    bad_path.parent.mkdir(parents=True, exist_ok=True)

    existing = read_existing_ids(bad_path)
    merged = sorted(existing.union(set(result["bad_ids"])))
    bad_path.write_text("\n".join(str(x) for x in merged) + ("\n" if merged else ""))

    summary = {
        "annotation": args.annotation,
        "output_bad_ids": str(bad_path),
        "existing_bad_ids_count": len(existing),
        "new_bad_ids_count": len(result["bad_ids"]),
        "merged_bad_ids_count": len(merged),
        "new_bad_ids": result["bad_ids"],
        "bad_empty_vertices": result["bad_empty_vertices"],
        "stats": result["stats"],
    }
    Path(args.output_summary).write_text(json.dumps(summary, ensure_ascii=False, indent=2))
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
