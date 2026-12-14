import numpy as np
from pycocotools.coco import COCO
from pycocotools import mask as cocomask
import json
from tqdm import tqdm


def AP(tp, fp):
    recall = tp
    precision = tp / np.maximum(tp + fp, 1e-9)

    recall = np.concatenate(([0.0], recall, [1.0]))
    precision = np.concatenate(([0.0], precision, [0.0]))

    for i in range(precision.size - 1, 0, -1):
        precision[i - 1] = max(precision[i - 1], precision[i])
    i = np.where(recall[1:] != recall[:-1])[0]
    return np.sum((recall[i + 1] - recall[i]) * precision[i + 1])


def calc_IoU(a, b):
    i = np.logical_and(a, b)
    u = np.logical_or(a, b)
    I = np.sum(i)
    U = np.sum(u)

    if U == 0:
        return 0.0
    else:
        return I / U


def TPFP(seg_pred, seg_gt, threshold):

    IoU = np.zeros((len(seg_pred), len(seg_gt)), dtype=np.float32)
    for i in range(len(seg_pred)):
        for j in range(len(seg_gt)):
            IoU[i, j] = calc_IoU(seg_pred[i], seg_gt[j])
    # IoU # ndarray(pred,gt)

    choice = np.argmax(IoU, 1)
    min_IoU = np.max(IoU, 1)

    hit = np.zeros(len(seg_gt), np.bool_)
    tp = np.zeros(len(seg_pred), np.float32)
    fp = np.zeros(len(seg_pred), np.float32)
    for i in range(len(seg_pred)):
        if min_IoU[i] > threshold and not hit[choice[i]]:
            hit[choice[i]] = True
            tp[i] = 1
        else:
            fp[i] = 1

    return tp, fp


def compute_AP(input_json, gt_annotations, threshold=0.5):
    # Ground truth annotations
    coco_gt = COCO(gt_annotations)
    W, H = (
        coco_gt.imgs[coco_gt.getImgIds()[-1]]["width"],
        coco_gt.imgs[coco_gt.getImgIds()[-1]]["height"],
    )
    # Predictions annotations
    submission_file = json.loads(open(input_json).read())
    coco = COCO(gt_annotations)
    try:
        coco = coco.loadRes(submission_file)
    except:
        print("predictions file is not in the correct format")
        return 0

    image_ids = coco.getImgIds(catIds=coco.getCatIds())
    # bar = tqdm(image_ids)
    tp_list, fp_list, scores_list = [], [], []
    n_gt = 0

    # for image_id in bar:
    for image_id in image_ids:
        img = coco.loadImgs(image_id)[0]

        annotation_ids = coco.getAnnIds(imgIds=img["id"])
        pred_annotations = coco.loadAnns(annotation_ids)
        segs_pred, segs_gt, score_pred = [], [], []
        for _idx, annotation in enumerate(pred_annotations):
            rle = cocomask.frPyObjects(annotation["segmentation"], H, W)
            m = cocomask.decode(rle)
            mask = m.reshape((H, W))

            segs_pred.append(mask)

            score_pred.append(annotation["score"])

        scores_list.append(np.array(score_pred, dtype=np.float32))
        annotation_ids = coco_gt.getAnnIds(imgIds=img["id"])
        gt_annotations = coco_gt.loadAnns(annotation_ids)

        for _idx, annotation in enumerate(gt_annotations):
            rle = cocomask.frPyObjects([annotation["segmentation1"]], H, W)
            # rle = cocomask.frPyObjects(annotation["segmentation"], H, W)
            # rle = cocomask.frPyObjects([annotation["roof"]], H, W)
            # rle = cocomask.frPyObjects([[x for point in annotation["roof"] for x in point]], H, W)
            m = cocomask.decode(rle)
            mask = m.reshape((H, W))

            segs_gt.append(mask)
            n_gt += 1

        tp, fp = TPFP(segs_pred, segs_gt, threshold)
        # print(tp.shape)
        # print(fp.shape)

        tp_list.append(tp)
        fp_list.append(fp)

    tp_list = np.concatenate(tp_list)
    fp_list = np.concatenate(fp_list)

    scores_list = np.concatenate(scores_list)

    idx = np.argsort(scores_list)[::-1]

    tp = np.cumsum(tp_list[idx]) / n_gt
    fp = np.cumsum(fp_list[idx]) / n_gt
    rcs = tp
    pcs = tp / np.maximum(tp + fp, 1e-9)

    F_list = np.where((rcs + pcs) == 0, 0, 2 * rcs * pcs / (rcs + pcs + 1e-9))

    F = F_list.max()

    P = pcs[F_list.argmax()]
    R = rcs[F_list.argmax()]

    AP_50 = AP(tp, fp) * 100

    # bar.refresh()

    print("Compute AP Done!")
    print(f"R: {R.item():.4f}")
    print(f"P: {P.item():.4f}")
    print(f"F: {F.item():.4f}")
    print(f"AP_50: {AP_50:.4f}")

    return {
        "recall": rcs.tolist(),
        "precision": pcs.tolist(),
        "P": P.item(),
        "R": R.item(),
        "F": F.item(),
        "AP_50": AP_50,
    }


