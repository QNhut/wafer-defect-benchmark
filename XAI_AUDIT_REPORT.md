# XAI Audit & Integration Report — `notebooks/aug0_clean`

> **Phạm vi kiểm toán:** Toàn bộ 5 Jupyter Notebook trong `notebooks/aug0_clean/` và 9 checkpoint mô hình đã huấn luyện trên tập dữ liệu sạch `wafer_defect_clean_v3` (`aug0_none.yaml`, 7 lớp lỗi wafer: `BLOCK ETCH`, `COATING BAD`, `PARTICLE`, `PIQ PARTICLE`, `PO CONTAMINATION`, `SCRATCH`, `SEZ BURNT`).
> **Nguyên tắc thực hiện:** Kiểm tra thực tế cấu trúc layer, hàm `forward`, và luồng gradient trên từng checkpoint thật; chỉ tích hợp phương pháp XAI tương thích thực sự; không huấn luyện lại, không thay đổi kiến trúc/trọng số hay kết quả thực nghiệm cũ.

---

## Bảng tổng hợp cuối cùng

| Notebook | Model | XAI Existing | XAI Added | XAI Removed | Status |
|---|---|---|---|---|---|
| `01_kaggle_train_yolo_clean.ipynb` | `yolov11n_det` | Không có | Multi-Scale Grad-CAM++, EigenCAM, Feature Maps | SHAP, LIME (NOT_APPLICABLE); Attention (C2PSA class-agnostic — không dùng làm giải thích theo detection) | **VERIFIED (3/3 PASS)** |
| `01_kaggle_train_yolo_clean.ipynb` | `yolov11s_det` | Không có | Multi-Scale Grad-CAM++, EigenCAM, Feature Maps | SHAP, LIME (NOT_APPLICABLE) | **VERIFIED (3/3 PASS)** |
| `01_kaggle_train_yolo_clean.ipynb` | `yolov11n_seg` | Không có | Multi-Scale Grad-CAM++ (Box Class), Mask-Score Grad-CAM++ (`Segment.proto` + FPN), EigenCAM, Feature Maps | SHAP, LIME (NOT_APPLICABLE) | **VERIFIED (3/3 PASS)** |
| `01_kaggle_train_yolo_clean.ipynb` | `yolov11s_seg` | Không có | Multi-Scale Grad-CAM++ (Box Class), Mask-Score Grad-CAM++ (`Segment.proto` + FPN), EigenCAM, Feature Maps | SHAP, LIME (NOT_APPLICABLE) | **VERIFIED (3/3 PASS)** |
| `02_kaggle_train_rtdetr_clean.ipynb` | `rtdetr_l_det` | Không có | Multi-Scale CCFM Grad-CAM++, Deformable Cross-Attention (`MSDeformAttn`), Feature Maps | SHAP, LIME (NOT_APPLICABLE); Mask XAI (NOT_APPLICABLE) | **VERIFIED (3/3 PASS)** |
| `03_kaggle_train_rcnn_clean.ipynb` | `faster_rcnn_r50` | Không có | Multi-Scale FPN Grad-CAM++, EigenCAM, Feature Maps | Attention Visualization (INCOMPATIBLE — pure CNN+FPN); SHAP, LIME (NOT_APPLICABLE) | **VERIFIED (3/3 PASS)** |
| `03_kaggle_train_rcnn_clean.ipynb` | `mask_rcnn_r50` | Không có | Multi-Scale FPN Grad-CAM++ (Box Class), Mask-Score Grad-CAM++ (Instance Mask), EigenCAM, Feature Maps | Attention Visualization (INCOMPATIBLE — pure CNN+FPN); SHAP, LIME (NOT_APPLICABLE) | **VERIFIED (3/3 PASS)** |
| `04_kaggle_train_yolov8_v9_seg_clean.ipynb` | `yolov8n_seg` | Không có | Multi-Scale Grad-CAM++ (Box Class), Mask-Score Grad-CAM++ (`Segment.proto` + FPN), EigenCAM, Feature Maps | Attention Visualization (INCOMPATIBLE — pure CNN `C2f`+`SPPF`); SHAP, LIME (NOT_APPLICABLE) | **VERIFIED (3/3 PASS)** |
| `04_kaggle_train_yolov8_v9_seg_clean.ipynb` | `yolov8s_seg` | Không có | Multi-Scale Grad-CAM++ (Box Class), Mask-Score Grad-CAM++ (`Segment.proto` + FPN), EigenCAM, Feature Maps | Attention Visualization (INCOMPATIBLE — pure CNN `C2f`+`SPPF`); SHAP, LIME (NOT_APPLICABLE) | **VERIFIED (3/3 PASS)** |
| `04_kaggle_train_yolov8_v9_seg_clean.ipynb` | `yolov9c_seg` *(tùy chọn, `RUN_YOLOV9C_SEG=False`)* | Không có | Đã hỗ trợ tự động qua `YoloXAIExplainer` khi có checkpoint | Chưa có checkpoint huấn luyện | **PENDING_CHECKPOINT** |
| `05_kaggle_benchmark_summary.ipynb` | Tổng hợp 9 model (`01`–`04`) | Không có | Cell XAI tổng hợp tự động chạy `run_xai_for_experiment` cho toàn bộ `RUN_DIRS` | — | **INTEGRATED** |

---

## 1. Danh sách notebook và model đã kiểm tra

Toàn bộ 5 notebook trong `notebooks/aug0_clean/` và mã nguồn liên quan (`src/models/`, `src/utils/visualize.py`, `configs/models/`) đã được kiểm kê:

1. `notebooks/aug0_clean/01_kaggle_train_yolo_clean.ipynb`
   - `yolov11n_det` (`weights/best.pt`)
   - `yolov11n_seg` (`weights/best.pt`)
   - `yolov11s_det` (`weights/best.pt`)
   - `yolov11s_seg` (`weights/best.pt`)
2. `notebooks/aug0_clean/02_kaggle_train_rtdetr_clean.ipynb`
   - `rtdetr_l_det` (`weights/best.pt`)
3. `notebooks/aug0_clean/03_kaggle_train_rcnn_clean.ipynb`
   - `faster_rcnn_r50` (`weights/best.pth`)
   - `mask_rcnn_r50` (`weights/best.pth`)
4. `notebooks/aug0_clean/04_kaggle_train_yolov8_v9_seg_clean.ipynb`
   - `yolov8n_seg` (`weights/best.pt`)
   - `yolov8s_seg` (`weights/best.pt`)
   - `yolov9c_seg` *(cấu hình tùy chọn, mặc định `RUN_YOLOV9C_SEG = False`, chưa huấn luyện checkpoint)*
5. `notebooks/aug0_clean/05_kaggle_benchmark_summary.ipynb`
   - Notebook tổng hợp kết quả từ 4 notebook trên, tự động gom 9 `RUN_DIRS` từ `experiments/experiments_clean/`.

---

## 2. Kiến trúc, Framework, Tác vụ và Các Layer trích xuất đặc trưng

Tất cả các mô hình được kiểm tra thực tế bằng PyTorch (`torch 2.6.0`, `torchvision 0.21.0`, `ultralytics 8.3.114`) trên ảnh thật từ tập test:

| Model | Kiến trúc thực tế | Framework | Tác vụ | Layer trích xuất đặc trưng / Attention đã xác minh |
|---|---|---|---|---|
| `yolov11n_det`, `yolov11s_det` | 1-Stage Anchor-Free CNN + `C2PSA` self-attention (`C3k2` + `SPPF` + `C2PSA` + PANet Neck + `Detect`) | PyTorch / Ultralytics | Object Detection | Neck P3/P4/P5: `model.16` (80×80), `model.19` (40×40), `model.22` (20×20); Attention tại `model.10.m.0.attn` (20×20) |
| `yolov11n_seg`, `yolov11s_seg` | 1-Stage CNN + `C2PSA` + PANet Neck + `Segment` (`Proto` 32×160×160) | PyTorch / Ultralytics | Instance Segmentation | Neck P3/P4/P5: `model.16`, `model.19`, `model.22`; Mask prototypes: `model.23.proto` (32×160×160) |
| `yolov8n_seg`, `yolov8s_seg` | 1-Stage Pure CNN (`C2f` + `SPPF` + PANet Neck + `Segment`, **0 tầng Attention**) | PyTorch / Ultralytics | Instance Segmentation | Neck P3/P4/P5: `model.15` (80×80), `model.18` (40×40), `model.21` (20×20); Mask prototypes: `model.22.proto` (32×160×160) |
| `rtdetr_l_det` | Hybrid CNN (`HGNetv2`) + Transformer Encoder (`AIFI` tại `model.11`) + CCFM Neck + `RTDETRDecoder` (6 tầng `DeformableTransformerDecoderLayer`) | PyTorch / Ultralytics | Object Detection | CCFM Neck: `model.21` (80×80), `model.24` (40×40), `model.27` (20×20); Cross-Attention: `model.28.decoder.layers[-1].cross_attn` (`MSDeformAttn`) |
| `faster_rcnn_r50` | 2-Stage Pure CNN + FPN (`ResNet50` + `FPNv2` + `RPN` + `RoIAlign` + `FastRCNNPredictor`, **0 tầng Attention**) | PyTorch / Torchvision | Object Detection | `backbone.fpn` (`0`: 160×160, `1`: 80×80, `2`: 40×40, `3`: 20×20) & `backbone.body.layer4` |
| `mask_rcnn_r50` | 2-Stage Pure CNN + FPN + Mask Head (`ResNet50` + `FPNv2` + `RPN` + `FastRCNNPredictor` + `MaskRCNNPredictor`, **0 tầng Attention**) | PyTorch / Torchvision | Instance Segmentation | `backbone.fpn` (`0`..`3`), `backbone.body.layer4`, `roi_heads.mask_head` (256×14×14) |

### Đánh giá khả năng tương thích XAI theo từng nhóm mô hình

#### Nhóm 1: YOLOv11-Det (`yolov11n_det`, `yolov11s_det`)
| Model | Phương pháp XAI | Đã có? | Trạng thái | Tương thích? | Hành động |
|---|---|---|---|---|---|
| YOLOv11-Det | Multi-Scale Grad-CAM++ (`model.16/19/22`) | Chưa | `MISSING` | Có (luồng gradient đầy đủ khi hook cả 3 tầng FPN) | **Bổ sung (Chính)** |
| YOLOv11-Det | EigenCAM (Active Neck) | Chưa | `MISSING` | Có | **Bổ sung (Đối chiếu)** |
| YOLOv11-Det | Feature Map Visualization | Chưa | `MISSING` | Có | **Bổ sung (Hỗ trợ)** |
| YOLOv11-Det | C2PSA Self-Attention (`model.10`) | Chưa | `NOT_APPLICABLE` (cho giải thích từng detection) | Hạn chế (chỉ là global self-attention 20×20, không phân biệt class/detection) | Không dùng làm heatmap chính |
| YOLOv11-Det | SHAP / LIME | Chưa | `NOT_APPLICABLE` | Không phù hợp cho dense 8400-anchor detection 640×640 | **Loại bỏ** |

#### Nhóm 2: YOLOv11-Seg (`yolov11n_seg`, `yolov11s_seg`) & YOLOv8-Seg (`yolov8n_seg`, `yolov8s_seg`)
| Model | Phương pháp XAI | Đã có? | Trạng thái | Tương thích? | Hành động |
|---|---|---|---|---|---|
| YOLOv11-Seg / YOLOv8-Seg | Multi-Scale Grad-CAM++ (Box Class Score) | Chưa | `MISSING` | Có (hook toàn bộ 3 tầng neck `head.f`) | **Bổ sung (Chính — Detection)** |
| YOLOv11-Seg / YOLOv8-Seg | Mask-Score Grad-CAM++ (`Segment.proto` + Neck) | Chưa | `MISSING` | Có (gradient từ mask score đi ngược về `proto` 160×160 & neck) | **Bổ sung (Chính — Segmentation)** |
| YOLOv11-Seg / YOLOv8-Seg | EigenCAM & Feature Maps | Chưa | `MISSING` | Có | **Bổ sung (Đối chiếu)** |
| YOLOv8-Seg | Attention Visualization | Chưa | `INCOMPATIBLE` | **Không** (kiến trúc CNN thuần `C2f` + `SPPF`, 0 tầng attention) | **Loại bỏ** |
| YOLOv11-Seg / YOLOv8-Seg | SHAP / LIME | Chưa | `NOT_APPLICABLE` | Không phù hợp với instance segmentation pixel-level + 8400 anchors | **Loại bỏ** |

#### Nhóm 3: RT-DETR-L (`rtdetr_l_det`)
| Model | Phương pháp XAI | Đã có? | Trạng thái | Tương thích? | Hành động |
|---|---|---|---|---|---|
| RT-DETR-L | Deformable Cross-Attention (`MSDeformAttn`) | Chưa | `MISSING` | Có (trích xuất chính xác `sampling_locations` & `attention_weights` cho từng query `q_idx`) | **Bổ sung (Chính — Transformer XAI)** |
| RT-DETR-L | Multi-Scale CCFM Grad-CAM++ (`model.21/24/27`) | Chưa | `MISSING` | Có (cả 3 tầng neck đều nhận gradient khác 0 từ query score) | **Bổ sung (Chính — Gradient XAI)** |
| RT-DETR-L | Feature Map Visualization | Chưa | `MISSING` | Có | **Bổ sung (Hỗ trợ)** |
| RT-DETR-L | Mask-Score XAI | Chưa | `NOT_APPLICABLE` | Không (mô hình detection-only) | **Loại bỏ** |
| RT-DETR-L | SHAP / LIME | Chưa | `NOT_APPLICABLE` | Chi phí perturbation quá cao trên 300 queries 640×640 | **Loại bỏ** |

#### Nhóm 4: Faster R-CNN R50-FPNv2 (`faster_rcnn_r50`) & Mask R-CNN R50-FPNv2 (`mask_rcnn_r50`)
| Model | Phương pháp XAI | Đã có? | Trạng thái | Tương thích? | Hành động |
|---|---|---|---|---|---|
| Faster / Mask R-CNN | Multi-Scale FPN Grad-CAM++ (`fpn.0..3` + `layer4`) | Chưa | `MISSING` | Có (`out["scores"][k]` giữ `grad_fn` ngược về đúng tầng FPN mà `RoIAlign` chọn) | **Bổ sung (Chính — Detection)** |
| Mask R-CNN | Mask-Score Grad-CAM++ (Instance Mask) | Chưa | `MISSING` | Có (`out["masks"][k, 0]` giữ `grad_fn` ngược về `fpn` + `layer4` + `mask_head`) | **Bổ sung (Chính — Segmentation)** |
| Faster / Mask R-CNN | EigenCAM & Feature Maps | Chưa | `MISSING` | Có | **Bổ sung (Đối chiếu)** |
| Faster / Mask R-CNN | Attention Visualization | Chưa | `INCOMPATIBLE` | **Không** (2-stage CNN + FPN thuần túy, 0 tầng attention) | **Loại bỏ** |
| Faster / Mask R-CNN | SHAP / LIME | Chưa | `NOT_APPLICABLE` | Không ổn định với RPN proposal + NMS và quá chậm | **Loại bỏ** |

---

## 3. Danh sách XAI đã tồn tại trước khi kiểm toán

**Không có thành phần XAI nào tồn tại sẵn** trong toàn bộ 5 notebook hoặc trong `src/`. Các trực quan hóa hiện có trong `src/utils/visualize.py` chỉ dừng ở mức đánh giá hiệu năng:
- Bảng & biểu đồ so sánh mAP, Recall, Precision, F1, FPS (`plot_model_comparison`, `plot_segmentation_comparison`).
- Biểu đồ quá trình huấn luyện (`plot_training_curves`).
- Ma trận nhầm lẫn (`plot_confusion_matrix`).
- Ảnh so sánh Ground Truth vs Prediction (`draw_coco_comparison`).

---

## 4. Danh sách XAI được bổ sung

Xây dựng gói module tái sử dụng, không cần cài thêm thư viện ngoài (`torch`, `torchvision`, `ultralytics`, `cv2`, `matplotlib` có sẵn):

- `src/xai/core.py`: `compute_gradcam_pp` (tính ở `float64` chống underflow), `compute_eigencam` (căn dấu theo năng lượng kích hoạt trung bình để tránh đảo ngược màu), `fuse_multiscale_cams` (tổng hợp theo trọng số năng lượng gradient), `unpad_letterbox_heatmap` (khớp chính xác từng pixel với ảnh gốc sau letterbox), `check_heatmap_valid`, `model_weights_fingerprint`, và `render_xai_panel` (hiển thị chuẩn hóa 5 khung: Input+GT, Prediction từng đối tượng, Heatmap thuần, Overlay + viền vùng đóng góp chính, và Mask-Score Grad-CAM++ / Deformable Cross-Attention / EigenCAM).
- `src/xai/yolo_xai.py`: `YoloXAIExplainer` cho toàn bộ họ Ultralytics YOLO Detect & Segment (`yolov11n/s_det`, `yolov11n/s_seg`, `yolov8n/s_seg`, `yolov9c_seg`).
- `src/xai/rtdetr_xai.py`: `RtDetrXAIExplainer` cho `rtdetr_l_det` (CCFM Multi-Scale Grad-CAM++ + trích xuất chính xác `MSDeformAttn` sampling locations & attention weights theo từng query).
- `src/xai/rcnn_xai.py`: `RcnnXAIExplainer` cho `faster_rcnn_r50` & `mask_rcnn_r50` (Multi-Scale FPN Grad-CAM++ + Instance Mask-Score Grad-CAM++ + EigenCAM).
- `src/xai/runner.py`: `run_xai_for_experiment` tự động nhận diện kiến trúc/tác vụ, nạp `weights/best.pt` hoặc `weights/best.pth`, chọn mẫu đa dạng lớp lỗi trên tập test, chạy XAI, kiểm tra chất lượng heatmap và bảo toàn trọng số.
- **Tích hợp trực tiếp vào cuối cả 5 notebook** trong `notebooks/aug0_clean/` (không xóa/sửa cell training hay evaluation cũ, không ghi đè output cũ của notebook `05`).

---

## 5. Danh sách phương pháp bị loại bỏ và lý do

1. **Attention Visualization cho `yolov8n_seg`, `yolov8s_seg`, `faster_rcnn_r50`, `mask_rcnn_r50` (`INCOMPATIBLE`)**: Kiểm tra `named_modules()` xác nhận 0 module Attention/Transformer trong các kiến trúc CNN+FPN thuần này.
2. **SHAP & LIME cho toàn bộ 9 mô hình (`NOT_APPLICABLE`)**: Thứ nhất, cả hai thư viện không có trong môi trường benchmark chuẩn (`requirements.txt`). Quan trọng hơn về mặt kỹ thuật, perturbation theo superpixel trên ảnh wafer 640×640 với hàng nghìn anchor/proposal và bước lọc NMS không khả vi gây nhiễu phân bổ tín hiệu, chi phí tính toán quá lớn (hàng nghìn lần forward cho mỗi detection), kém chính xác về mặt định vị biên lỗi nhỏ (`PARTICLE`, `SCRATCH`) so với Multi-Scale Grad-CAM++ và Deformable Cross-Attention.
3. **Integrated Gradients (IG)**: Bị loại khỏi phạm vi chính vì bước `NMS` (YOLO, R-CNN) và ánh xạ query rời rạc (RT-DETR) làm đường tích phân từ ảnh baseline (ảnh đen) đến ảnh thật thay đổi tập anchor/query giữa các bước nội suy, vi phạm giả định tính liên tục của IG trên một detection cố định.

---

## 6. Những vấn đề kỹ thuật đã phát hiện và khắc phục

1. **Định tuyến gradient đa tầng (Multi-Scale FPN Routing)**:
   - *Vấn đề*: Khi kiểm tra thực tế trên YOLO (`model.16/19/22`) và R-CNN (`fpn.0..3`), một detection nhỏ (vd. `PARTICLE`) chỉ gửi gradient về tầng độ phân giải cao (`model.16` 80×80 hoặc `fpn.0` 160×160), còn tầng cuối (`model.22` hoặc `fpn.3`) nhận gradient **bằng 0**. Nếu cố định 1 target layer cuối như các hướng dẫn phân loại ảnh thông thường, heatmap sẽ bị rỗng.
   - *Khắc phục*: Hook đồng thời toàn bộ các tầng FPN/PAN (`head.f` với YOLO/RT-DETR; `fpn.0..3` + `backbone.body.layer4` với R-CNN), chỉ tính Grad-CAM++ trên các tầng có năng lượng gradient $> 10^{-10}$ và hợp nhất theo trọng số năng lượng gradient.
2. **Lỗi khớp ngược anchor sau NMS & bão hòa Sigmoid trên YOLO**:
   - *Vấn đề*: Ở lần chạy kiểm chứng đầu tiên, việc cộng trực tiếp khoảng cách bbox (thang `0..2000`) với `score_diff * 50` làm chọn nhầm anchor nền (`score ≈ 2.77e-7`) thay vì anchor thực của detection (`0.878`), khiến `PrimaryCAM` có `std = 0.0`. Ngoài ra, các dự đoán có độ tự tin rất cao (`0.96–0.99`) bị bão hòa đạo hàm sigmoid $\sigma'(z) = p(1-p) \to 0$.
   - *Khắc phục*: Lọc chính xác các anchor ứng viên có `|cls_score - det_conf| < 1e-4` trước khi tối thiểu hóa khoảng cách bbox, đồng thời backprop từ **pre-sigmoid class logit** (`torch.logit(prob.clamp(1e-6, 1-1e-6))`) và tính công thức Grad-CAM++ ở độ chính xác `float64`. Kết quả kiểm chứng sau khi sửa đạt **27/27 PASS (100%)**.
3. **Căn chỉnh hệ tọa độ Letterbox (YOLO) vs Resize trực tiếp (RT-DETR) vs Aspect-Preserving Resize (R-CNN)**:
   - *Khắc phục*: Áp dụng đúng hàm ngược `unpad_letterbox_heatmap` cho YOLO và resize theo đúng kích thước ảnh gốc `(H, W)` cho RT-DETR và R-CNN, đảm bảo heatmap, contour vùng đóng góp và mask khớp chính xác với ảnh gốc ở cả ảnh `224×224` lẫn ảnh độ phân giải cao.

---

## 7. Hình ảnh kết quả XAI thực tế (đã kiểm chứng)

Toàn bộ 27 ảnh XAI thực tế (9 mô hình × 3 mẫu kiểm thử đa dạng lớp lỗi) cùng log kiểm chứng chi tiết được lưu tại `experiments/experiments_clean/xai_audit/` và `experiments/experiments_clean/xai_audit/xai_verification_summary.json`. Mọi mẫu đều xác nhận: `PrimaryCAM=True`, `MaskCAM=True` (với 5 mô hình Segmentation), `SecondaryCAM/Attention=True`, và `weights_unchanged=True`.

### 7.1. YOLOv11s-Det (`01_kaggle_train_yolo_clean.ipynb`) — Multi-Scale Grad-CAM++ & EigenCAM
![YOLOv11s-Det XAI](experiments/experiments_clean/xai_audit/yolov11s_det/wafer_03214__det1.png)

### 7.2. YOLOv11s-Seg (`01_kaggle_train_yolo_clean.ipynb`) — Box Class Grad-CAM++ & Mask-Score Grad-CAM++
![YOLOv11s-Seg XAI](experiments/experiments_clean/xai_audit/yolov11s_seg/wafer_00073__det1.png)

### 7.3. RT-DETR-L (`02_kaggle_train_rtdetr_clean.ipynb`) — Multi-Scale CCFM Grad-CAM++ & Deformable Cross-Attention
![RT-DETR-L XAI](experiments/experiments_clean/xai_audit/rtdetr_l_det/wafer_00259__det1.png)

### 7.4. Faster R-CNN R50-FPNv2 (`03_kaggle_train_rcnn_clean.ipynb`) — Multi-Scale FPN Grad-CAM++ & EigenCAM
![Faster R-CNN XAI](experiments/experiments_clean/xai_audit/faster_rcnn_r50/wafer_00226__det1.png)

### 7.5. Mask R-CNN R50-FPNv2 (`03_kaggle_train_rcnn_clean.ipynb`) — Box FPN Grad-CAM++ & Instance Mask Grad-CAM++
![Mask R-CNN XAI](experiments/experiments_clean/xai_audit/mask_rcnn_r50/wafer_03866__det1.png)

### 7.6. YOLOv8s-Seg (`04_kaggle_train_yolov8_v9_seg_clean.ipynb`) — Box Class Grad-CAM++ & Mask-Score Grad-CAM++
![YOLOv8s-Seg XAI](experiments/experiments_clean/xai_audit/yolov8s_seg/wafer_00851__det1.png)

---

## 8. Các model chưa thể kiểm chứng XAI thực tế và nguyên nhân

- **`yolov9c_seg`** (tùy chọn trong `04_kaggle_train_yolov8_v9_seg_clean.ipynb`): Hiện chưa có checkpoint huấn luyện vì cờ `RUN_YOLOV9C_SEG = False` (Ultralytics không phát hành pretrained `yolov9c-seg.pt`). Tuy nhiên, kiến trúc Ultralytics `Segment` của `yolov9c_seg` tương thích trực tiếp với `YoloXAIExplainer` và sẽ tự động được giải thích ngay khi có `weights/best.pt`.

---

## 9. Hướng cải thiện tiếp theo

1. **Đánh giá định lượng XAI (Faithfulness Metrics)**: Bổ sung chỉ số **Insertion / Deletion AUC** hoặc **Pointing Game / Energy-Based Pointing Game (EBPG)** để đo tỷ lệ năng lượng heatmap rơi vào bên trong Ground Truth mask/bbox, giúp so sánh khách quan chất lượng giải thích giữa YOLO, RT-DETR và Mask R-CNN.
2. **XAI cho phân tích lỗi (Error-Driven XAI)**: Kết hợp trực tiếp `src/xai/runner.py` với danh sách `top_k_errors` (FP/FN/nhầm lớp như `BLOCK ETCH ↔ SCRATCH`) từ `analyze_model_run` để tự động sinh giải thích cho riêng các ca dự đoán sai.
3. **So sánh XAI xuyên tập dữ liệu tăng cường (`aug0` vs `aug1/aug2/aug3`)**: Áp dụng cùng bộ module `src/xai/` lên các checkpoint đã huấn luyện trên dữ liệu tăng cường để kiểm chứng xem augmentation có giúp mô hình tập trung tốt hơn vào đúng vùng lỗi wafer thay vì nền mạch hay không.
