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


def TPFP(line_pred, line_gt, threshold):
    line_pred = line_pred.reshape(-1, 2, 2)[:, :, ::-1]
    line_gt = line_gt.reshape(-1, 2, 2)[:, :, ::-1]

    diff = ((line_pred[:, None, :, None] - line_gt[:, None]) ** 2).sum(-1)

    diff = np.minimum(
        diff[:, :, 0, 0] + diff[:, :, 1, 1], diff[:, :, 0, 1] + diff[:, :, 1, 0]
    )  # ndarray(pred,gt)

    choice = np.argmin(diff, 1)
    dist = np.min(diff, 1)
    hit = np.zeros(len(line_gt), np.bool_)
    tp = np.zeros(len(line_pred), np.float32)
    fp = np.zeros(len(line_pred), np.float32)
    for i in range(len(line_pred)):
        if dist[i] < threshold and not hit[choice[i]]:
            hit[choice[i]] = True
            tp[i] = 1
        else:
            fp[i] = 1
    # print("1", tp, fp)
    return tp, fp,np.int32(hit)


def compute_sAP(input_json, gt_annotations, threshold=5):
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
        lines_pred, lines_gt = [], []
        index_pred, index_gt = [], []
        building_gt_list = []
        n_gt_buildings = 0
        n_pred_buildings = 0

        for _idx, annotation in enumerate(pred_annotations):
            segmentation = np.array(
                annotation["segmentation"][0], dtype=np.float32
            ).reshape(-1, 2)

            if np.any(segmentation[0] - segmentation[-1]) != 0:
                segmentation = np.concatenate(
                    [segmentation, segmentation[0].reshape(-1, 2)], axis=0
                )

            line_pred = np.concatenate(
                [segmentation[:-1, :], segmentation[1:, :]], axis=1
            )
            # score_pred = np.array(annotation["score"], dtype=np.float32).repeat(
            #     line_pred.shape[0]
            # )

            line_pred[:, 0] *= 128 / np.float64(W)
            line_pred[:, 1] *= 128 / np.float64(H)
            line_pred[:, 2] *= 128 / np.float64(W)
            line_pred[:, 3] *= 128 / np.float64(H)
            lines_pred.append(line_pred)
            # scores_list.append(score_pred)
            index_pred.append(n_pred_buildings)
            n_pred_buildings += len(line_pred)

        annotation_ids = coco_gt.getAnnIds(imgIds=img["id"])
        gt_annotations = coco_gt.loadAnns(annotation_ids)

        for _idx, annotation in enumerate(gt_annotations):
            # segmentation = np.array(
            #     annotation["segmentation1"], dtype=np.float32
            # ).reshape(-1, 2)
            segmentation = np.array(
                annotation["segmentation1"], dtype=np.float32
            ).reshape(-1, 2)
            # segmentation = np.array(annotation["roof"], dtype=np.float32)

            if np.any(segmentation[0] - segmentation[-1]) != 0:
                segmentation = np.concatenate(
                    [segmentation, segmentation[0].reshape(-1, 2)], axis=0
                )

            line_gt = np.concatenate(
                [segmentation[0:-1, :], segmentation[1:, :]], axis=1
            )
            line_gt[:, 0] *= 128 / np.float32(W)
            line_gt[:, 1] *= 128 / np.float32(H)
            line_gt[:, 2] *= 128 / np.float32(W)
            line_gt[:, 3] *= 128 / np.float32(H)
            lines_gt.append(line_gt)
            # n_gt += line_gt.shape[0]
            n_gt += 1
            index_gt.append(n_gt_buildings)
            n_gt_buildings += len(line_gt)

        lines_pred = np.concatenate(lines_pred, axis=0)
        lines_gt = np.concatenate(lines_gt, axis=0)

        tp, fp,hit = TPFP(lines_pred, lines_gt, threshold)
        # print(tp,fp,hit)
        # print(index_gt,index_pred)
        # print(np.logical_and.reduceat(tp, index_pred))
        # print(np.logical_and.reduceat(hit, index_gt))
        tp_list.append(np.int32(np.logical_and.reduceat(tp, index_pred)))
        fp_list.append(np.int32(np.logical_not(np.logical_and.reduceat(tp, index_pred))))
        building_gt_list.append(np.int32(np.logical_and.reduceat(hit, index_gt)))

    tp_list = np.concatenate(tp_list)
    fp_list = np.concatenate(fp_list)
    building_gt_list = np.concatenate(building_gt_list)


    # Precision = np.cumsum(tp_list) / np.maximum(np.cumsum(tp_list) + np.cumsum(fp_list), 1e-9)
    Precision = tp_list.sum() / (tp_list.sum() + fp_list.sum())
    Recall1 = tp_list.sum()/n_gt
    Recall2 = building_gt_list.sum() / n_gt
    print('Compute sAP Done!')
    print(f"Precision: {Precision.item():.4f}")
    print(f"Recall1: {Recall1.item():.4f}")
    print(f"Recall2: {Recall2.item():.4f}")
    return {Precision.item(), Recall1.item(), Recall2.item()}

    # # scores_list = np.concatenate(scores_list)
    # scores_list = np.ones_like(tp_list)

    # idx = np.argsort(scores_list)[::-1]

    # tp = np.cumsum(tp_list[idx]) / n_gt
    # fp = np.cumsum(fp_list[idx]) / n_gt
    # rcs = tp
    # pcs = tp / np.maximum(tp + fp, 1e-9)

    # F_list = np.where((rcs + pcs) == 0, 0, 2 * rcs * pcs / (rcs + pcs + 1e-9))

    # F = F_list.max()

    # P = pcs[F_list.argmax()]
    # R = rcs[F_list.argmax()]

    # sAP = AP(tp, fp) * 100

    # bar.refresh()

    # print("Done!")
    # print(f"R: {R.item():.4f}")
    # print(f"P: {P.item():.4f}")
    # print(f"F: {F.item():.4f}")
    # print(f"sAP: {sAP:.4f}")

    # return {
    #     "recall": rcs.tolist(),
    #     "precision": pcs.tolist(),
    #     "P": P.item(),
    #     "R": R.item(),
    #     "F": F.item(),
    #     "sAP": sAP,
    # }


