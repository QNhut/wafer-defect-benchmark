import argparse
import json
from pathlib import Path
from typing import Dict, List
import pandas as pd


def discover_metric_files(exp_dirs: List[Path], split: str) -> List[Path]:
    """Tìm toàn bộ metrics_{split}.json từ 1 hoặc nhiều thư mục nguồn (hỗ trợ lồng nhau trên Kaggle Input)."""
    by_run: Dict[str, Path] = {}
    filename = f"metrics_{split}.json"
    for root in exp_dirs:
        if not root.is_dir():
            print(f"[WARN] Bỏ qua thư mục không tồn tại: {root}")
            continue
        for mp in sorted(root.rglob(filename)):
            try:
                m = json.loads(mp.read_text(encoding="utf-8"))
                key = m.get("run_name") or mp.parent.name
            except Exception:
                key = mp.parent.name
            by_run[key] = mp
    return [by_run[k] for k in sorted(by_run.keys())]


def main():
    parser = argparse.ArgumentParser(description="Tổng hợp bảng so sánh tất cả thí nghiệm (hỗ trợ nhiều nguồn)")
    parser.add_argument("--exp-dir", default=None, help="1 thư mục thí nghiệm (tương thích ngược)")
    parser.add_argument("--exp-dirs", nargs="+", default=None, help="Danh sách nhiều thư mục thí nghiệm / Kaggle Notebook Output")
    parser.add_argument("--out-dir", default=None, help="Thư mục lưu bảng summary (mặc định: <exp_dir đầu tiên>/summary)")
    parser.add_argument("--split", default="test", choices=["valid", "test"])
    args = parser.parse_args()

    roots: List[Path] = []
    if args.exp_dirs:
        roots.extend(Path(p) for p in args.exp_dirs)
    if args.exp_dir:
        roots.append(Path(args.exp_dir))
    if not roots:
        roots = [Path("experiments")]

    metric_files = discover_metric_files(roots, args.split)
    rows = []
    for mp in metric_files:
        with open(mp, encoding="utf-8") as f:
            m = json.load(f)
        bb = m.get("bbox", {})
        sg = m.get("segm", {})
        eff = m.get("efficiency", {})
        res_bb = m.get("bbox_by_res", {})
        res_sg = m.get("segm_by_res", {})

        rows.append({
            "run_name": m["run_name"],
            "model": m["model"],
            "family": m["family"],
            "task": m["task"],
            "aug": m["aug"],
            "bbox_mAP50": bb.get("mAP50", 0.0),
            "bbox_mAP50_95": bb.get("mAP50_95", 0.0),
            "bbox_mAP75": bb.get("mAP75", 0.0),
            "bbox_AR100": bb.get("AR100", 0.0),
            "segm_mAP50": sg.get("mAP50", None),
            "segm_mAP50_95": sg.get("mAP50_95", None),
            "segm_mAP75": sg.get("mAP75", None),
            "segm_AR100": sg.get("AR100", None),
            "SEZ_BURNT_AP50": bb.get("per_class_AP50", {}).get("SEZ BURNT", 0.0),
            "PARTICLE_AP50": bb.get("per_class_AP50", {}).get("PARTICLE", 0.0),
            "SCRATCH_AP50": bb.get("per_class_AP50", {}).get("SCRATCH", 0.0),
            "segm_SEZ_BURNT_AP50": sg.get("per_class_AP50", {}).get("SEZ BURNT", None) if sg else None,
            "segm_SCRATCH_AP50": sg.get("per_class_AP50", {}).get("SCRATCH", None) if sg else None,
            "mAP50_224": res_bb.get("res_224x224", {}).get("mAP50", None),
            "mAP50_gt224": res_bb.get("res_gt_224", {}).get("mAP50", None),
            "segm_mAP50_224": res_sg.get("res_224x224", {}).get("mAP50", None) if res_sg else None,
            "segm_mAP50_gt224": res_sg.get("res_gt_224", {}).get("mAP50", None) if res_sg else None,
            "params_M": eff.get("params_m", None),
            "size_MB": eff.get("size_mb", None),
            "FPS": eff.get("fps", None),
        })

    if not rows:
        print(f"Chưa tìm thấy file metrics_{args.split}.json nào trong {[str(r) for r in roots]}")
        return

    df = pd.DataFrame(rows).sort_values("bbox_mAP50_95", ascending=False).reset_index(drop=True)
    sum_dir = Path(args.out_dir) if args.out_dir else (roots[0] / "summary")
    sum_dir.mkdir(parents=True, exist_ok=True)
    csv_path = sum_dir / f"benchmark_{args.split}.csv"
    md_path = sum_dir / f"benchmark_{args.split}.md"

    df.to_csv(csv_path, index=False)
    md_path.write_text(df.to_markdown(index=False), encoding="utf-8")
    print(df.to_string(index=False))
    print(f"\n[OK] Đã tổng hợp {len(df)} mô hình -> {csv_path} và {md_path}")

    df_seg = df[df["task"] == "segment"].sort_values("segm_mAP50_95", ascending=False).reset_index(drop=True)
    if not df_seg.empty:
        seg_csv = sum_dir / f"benchmark_segm_{args.split}.csv"
        seg_md = sum_dir / f"benchmark_segm_{args.split}.md"
        df_seg.to_csv(seg_csv, index=False)
        seg_md.write_text(df_seg.to_markdown(index=False), encoding="utf-8")
        print(f"[OK] Đã xuất bảng riêng cho {len(df_seg)} mô hình Segmentation (Mask) -> {seg_csv} và {seg_md}")


if __name__ == "__main__":
    main()
