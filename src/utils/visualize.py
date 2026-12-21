from pathlib import Path
from typing import List, Dict
import cv2
import matplotlib.pyplot as plt


def draw_coco_comparison(
    img_path: Path,
    gt_anns: List[dict],
    pred_anns: List[dict],
    cat_map: Dict[int, str],
    score_thr: float = 0.25,
    out_path: Path = None,
) -> None:
    im = cv2.cvtColor(cv2.imread(str(img_path)), cv2.COLOR_BGR2RGB)
    im_gt, im_pr = im.copy(), im.copy()

    for a in gt_anns:
        x, y, w, h = [int(round(v)) for v in a["bbox"]]
        cv2.rectangle(im_gt, (x, y), (x + w, y + h), (0, 255, 0), 2)
        cv2.putText(im_gt, cat_map[a["category_id"]], (x, max(15, y - 5)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2)

    for a in pred_anns:
        if a.get("score", 1.0) < score_thr:
            continue
        x, y, w, h = [int(round(v)) for v in a["bbox"]]
        lbl = f"{cat_map[a['category_id']]} {a['score']:.2f}"
        cv2.rectangle(im_pr, (x, y), (x + w, y + h), (255, 60, 60), 2)
        cv2.putText(im_pr, lbl, (x, max(15, y - 5)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 0), 2)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    axes[0].imshow(im_gt); axes[0].set_title("Ground Truth")
    axes[1].imshow(im_pr); axes[1].set_title(f"Prediction (conf >= {score_thr})")
    for ax in axes:
        ax.axis("off")
    plt.tight_layout()
    if out_path:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(out_path, dpi=150)
        plt.close(fig)
    else:
        plt.show()
