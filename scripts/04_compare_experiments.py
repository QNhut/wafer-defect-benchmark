import argparse
import json
from pathlib import Path
import pandas as pd


def main():
    parser = argparse.ArgumentParser(description="Tổng hợp bảng so sánh tất cả thí nghiệm")
    parser.add_argument("--exp-dir", default="experiments")
    parser.add_argument("--split", default="test", choices=["valid", "test"])
    args = parser.parse_args()

    exp_dir = Path(args.exp_dir)
    rows = []
    for mp in sorted(exp_dir.glob(f"*/metrics_{args.split}.json")):
        with open(mp, encoding="utf-8") as f:
            m = json.load(f)
        bb = m.get("bbox", {})
        sg = m.get("segm", {})
        eff = m.get("efficiency", {})
        res_bb = m.get("bbox_by_res", {})

        rows.append({
            "run_name": m["run_name"],
            "model": m["model"],
            "family": m["family"],
            "task": m["task"],
            "aug": m["aug"],
            "bbox_mAP50": bb.get("mAP50", 0.0),
            "bbox_mAP50_95": bb.get("mAP50_95", 0.0),
            "segm_mAP50": sg.get("mAP50", None),
            "segm_mAP50_95": sg.get("mAP50_95", None),
            "SEZ_BURNT_AP50": bb.get("per_class_AP50", {}).get("SEZ BURNT", 0.0),
            "PARTICLE_AP50": bb.get("per_class_AP50", {}).get("PARTICLE", 0.0),
            "mAP50_224": res_bb.get("res_224x224", {}).get("mAP50", None),
            "mAP50_gt224": res_bb.get("res_gt_224", {}).get("mAP50", None),
            "params_M": eff.get("params_m", None),
            "size_MB": eff.get("size_mb", None),
            "FPS": eff.get("fps", None),
        })

    if not rows:
        print(f"Chưa tìm thấy file metrics_{args.split}.json nào trong {exp_dir}")
        return

    df = pd.DataFrame(rows).sort_values("bbox_mAP50_95", ascending=False).reset_index(drop=True)
    sum_dir = exp_dir / "summary"
    sum_dir.mkdir(parents=True, exist_ok=True)
    csv_path = sum_dir / f"benchmark_{args.split}.csv"
    md_path = sum_dir / f"benchmark_{args.split}.md"

    df.to_csv(csv_path, index=False)
    md_path.write_text(df.to_markdown(index=False), encoding="utf-8")
    print(df.to_string(index=False))
    print(f"\n[OK] Đã xuất bảng so sánh: {csv_path} và {md_path}")


if __name__ == "__main__":
    main()
