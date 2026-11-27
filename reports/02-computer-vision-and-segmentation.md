# 2. Computer Vision, Detection & Segmentation

Covers Convolutional Neural Networks, real-time and two-stage object detectors, tracking + OCR pipelines, medical segmentation architectures, and Vision/Detection Transformers from Sessions 11–18, 22, 27, 31–33.

---

## 4. Convolutional Neural Networks (CNNs) & Transfer Learning (Sessions 11–12)
paper - https://proceedings.neurips.cc/paper/2012/file/c399862d3b9d6b76c8436e924a68c45b-Paper.pdf
### Architecture
- **Core Operations:**
  - **Convolutional Layers (`Conv2d`):** Shared small kernels (`3×3`, `5×5`) slide across the image to detect local patterns (edges → textures → parts → objects) with translation equivariance.
  - **Normalization & Activation:** `BatchNorm2d` + `ReLU`/`SiLU` stabilize gradient flow.
  - **Pooling (`MaxPool` / `AdaptiveAvgPool`):** Downsamples spatial dimensions and builds local translation invariance.
  - **Classification Head:** Flattened or pooled feature vector passed to linear layer(s).
- **Transfer Learning:** Reuse pretrained ImageNet backbone weights (`feature extractor`) and either freeze early layers (fine-tune final head) or unfreeze all layers with a lower learning rate on a custom dataset.

### Use Cases
- Industrial PPE / safety compliance classification (Session 11–12).
- Defect inspection in manufacturing, medical X-ray screening, and visual quality control.
- Feature extraction backbone inside larger detectors (YOLO, Faster R-CNN, U-Net, DETR).

### Limitations
- **Local receptive field:** Standard convolutions only see small neighborhoods per layer; capturing global whole-image relationships requires deep stacking.
- **Rotation/scale sensitivity:** CNNs are translation-equivariant, not rotation- or scale-invariant—requiring heavy data augmentation.
- **Data requirements when training from scratch:** Requires tens of thousands of labeled images unless transfer learning is used.

### Why It Is Very Important
- **Made deep vision practical:** Parameter sharing reduced vision weights by orders of magnitude compared to dense networks.
- **Transfer learning unlocks small-data AI:** Allows teams to build high-accuracy domain classifiers from hundreds—not millions—of labeled images.

---

## 5. YOLO (You Only Look Once) (Sessions 14, 17, 18)
paper - https://arxiv.org/abs/1506.02640
### Architecture
- **Single-Stage Unified Detector:** Predicts bounding boxes and class probabilities in **one forward pass** over the image grid (unlike two-stage region-proposal detectors).
- **Modern YOLO Pipeline (Backbone → Neck → Head):**
  - **Backbone:** CSP / C2f / efficient Conv blocks extract multi-scale feature maps (`P3`, `P4`, `P5`).
  - **Neck (PANet / FPN):** Fuses high-level semantic features with low-level spatial features for detecting small, medium, and large objects simultaneously.
  - **Detection Head:** Outputs bounding box coordinates `(x, y, w, h)`, objectness/confidence, and class probabilities (anchor-free in modern variants like YOLOv8+).
  - **Post-Processing:** Non-Maximum Suppression (`NMS`) removes duplicate overlapping boxes (with end-to-end NMS-free variants in newer versions).

### Use Cases
- **Intelligent Safety Compliance Assessment (Sessions 14–18):** Real-time detection of helmets, vests, harnesses, and PPE violations on industrial sites.
- Traffic monitoring, retail checkout, robotics perception, and autonomous edge cameras.
- High-throughput video analytics on NVIDIA DGX H200 / TensorRT deployments.

### Limitations
- **Tiny & densely packed objects:** Single-stage grid predictions can struggle on microscopic targets or heavily occluded crowds compared to specialized high-res or two-stage models.
- **Annotation sensitivity:** Label noise (inconsistent bounding box tightness or missed labels in YOLO `.txt` format) directly degrades `mAP@0.5:0.95`.
- **Domain shift:** Lighting, camera angle, and weather changes outside the training distribution quickly drop confidence scores.

### Why It Is Very Important
- **Industry standard for real-time vision:** Balances high accuracy (`mAP`) with real-time frame rates (`30–100+ FPS`), making live CCTV and edge AI economically viable.
- **Production ecosystem:** Clean dataset format, fast H200 fine-tuning, and seamless export to ONNX/TensorRT/Triton.

---

## 6. Object Detection + Object Tracking + OCR Pipeline (Session 22)
paper - https://arxiv.org/abs/1602.00763
### Architecture
A **multi-stage chained vision pipeline** built for the *Smart Lane Violation Detection and Recognition System*:
1. **Stage 1 — Object Detection (e.g., YOLO):** Locates vehicles, lanes, and license plates frame-by-frame.
2. **Stage 2 — Multi-Object Tracking (e.g., ByteTrack / SORT / DeepSORT):** Associates detections across consecutive video frames using Kalman filtering (motion prediction) + IoU/appearance matching (`Re-ID`), assigning persistent track IDs (`ID #14`) to measure trajectories and detect lane-crossing violations.
3. **Stage 3 — Optical Character Recognition (OCR, e.g., PaddleOCR / EasyOCR / CRNN + CTC or Vision-Encoder):** Crops the detected license plate region, deskews/enhances contrast, and decodes alphanumeric characters.

### Use Cases
- **Smart Lane Violation Detection & ANPR (Session 22):** Identifying vehicles crossing restricted lanes and automatically logging license plate numbers.
- Warehouse package tracking, toll automation, retail footfall analytics, and sports player tracking.

### Limitations
- **Error compounding:** If detection misses a plate or crops poorly, tracking drops IDs (`ID switches`) and OCR outputs garbled text—errors multiply across stages.
- **Motion blur & occlusion:** High-speed vehicles, night glare, and partial occlusions cause tracking fragmentation and unreadable plate crops.
- **Latency stacking:** Running 3 separate models per frame increases GPU memory and end-to-end pipeline latency unless batched/pipelined asynchronously.

### Why It Is Very Important
- **Real-world AI is rarely one model:** Almost every production video analytics product combines detection (where), tracking (when/how it moves), and recognition/OCR (what it says).
- **Bridges frames to business events:** Converts raw pixels into structured audit logs (violation event + vehicle ID + timestamp + plate string).

---

## 7. U-Net (Sessions 27, 33)
paper - https://arxiv.org/abs/1505.04597
### Architecture
- **Symmetric Encoder–Decoder with Skip Connections:**
  - **Contracting Path (Encoder):** Standard Conv + Pooling blocks capture *what* is in the image by progressively reducing spatial resolution and increasing channel depth.
  - **Bottleneck:** Deepest compressed semantic representation.
  - **Expanding Path (Decoder):** Transposed convolutions / bilinear upsampling restore full input spatial resolution to classify *every pixel* (*where* it is).
  - **Skip Connections:** Concatenate high-resolution feature maps from each encoder stage directly to the matching decoder stage, preserving sharp boundaries lost during downsampling.
- **Training Losses (Session 28):** Typically trained with **Dice Loss + Binary Cross-Entropy (BCE)** to handle severe foreground/background pixel imbalance.

### Use Cases
- **Automated Tumour Delineation System (Sessions 26–30):** Pixel-level segmentation of tumours in MRI/CT/medical scans.
- Satellite/aerial land-cover & road mapping, industrial surface crack segmentation, and cell-nuclei microscopy.
- Backbone architecture for modern Diffusion models (noise prediction networks).

### Limitations
- **Pure CNN receptive field limits:** Standard U-Net struggles to capture long-range global spatial context across distant parts of large medical scans (motivating hybrid ViT/UNETR variants).
- **Expensive pixel-level annotation:** Creating ground-truth segmentation masks takes 10–50× longer than bounding boxes.
- **Memory hungry on 3D volumes:** Full-resolution medical slices/volumes consume significant GPU VRAM during training.

### Why It Is Very Important
- **Gold standard for biomedical segmentation:** Designed specifically to achieve high pixel accuracy from relatively small annotated medical datasets.
- **Skip-connection blueprint:** Its encoder-decoder skip architecture became foundational across semantic segmentation, super-resolution, and generative diffusion models.

---

## 8. Vision Transformer (ViT) (Sessions 27, 31)
paper - https://arxiv.org/abs/2010.11929
### Architecture
- **Patch-Based Tokenization:** Splits an image `(H×W×C)` into fixed-size flattened patches (e.g., `16×16` pixels), linearly projects each patch into an embedding vector, and adds **positional embeddings** plus a `[CLS]` token.
- **Transformer Encoder Stack:** Applies **Multi-Head Self-Attention (MHSA)** + LayerNorm + MLP blocks identically across all patch tokens—allowing any patch to attend directly to every other patch from Layer 1.
- **Segmentation Variant (Session 27):** Combined with U-Net style decoders (e.g., TransUNet / UNETR / Swin-UNet) for dense tumour delineation.

### Use Cases
- High-accuracy medical image segmentation (Session 27 Tumour Delineation) and pathology classification.
- Large-scale visual pretraining (CLIP, DINOv2, SigLIP) and serving as the vision encoder inside VLMs (like Qwen3-VL).
- Satellite imagery and fine-grained classification where global context matters.

### Limitations
- **Weak inductive bias (data-hungry):** Lacks CNN's built-in translation/locality priors, so training from scratch on small datasets underperforms CNNs unless pretrained on massive corpora or strongly regularized.
- **Quadratic attention cost (`O(N²)`):** Doubling image resolution quadruples the number of patches and increases self-attention memory/compute by `16×`.
- **Coarse patch boundaries:** Fixed `16×16` patching loses fine sub-patch edge detail unless paired with hierarchical windows (Swin) or CNN skip connections.

### Why It Is Very Important
- **Unified vision and NLP under one architecture:** Proved Transformers work natively on images without convolutions, enabling today's multimodal foundation models (`VLMs`).
- **Global reasoning:** Captures long-range anatomical and structural relationships across the entire image in a single layer.

---

## 9. DETR (DEtection TRansformer) (Session 32)
paper - https://arxiv.org/abs/2005.12872
### Architecture
- **CNN Backbone + Transformer Encoder–Decoder:**
  1. A CNN backbone (typically `ResNet50`) extracts compact spatial feature maps.
  2. Positional encodings are added and flattened into tokens fed into a **Transformer Encoder** (global scene reasoning).
  3. A **Transformer Decoder** takes `N` learned **object queries** (e.g., 100 slots) and cross-attends to encoder features to predict all objects in parallel.
- **Bipartite Matching Loss (Hungarian Algorithm):** Matches predicted set to ground-truth boxes 1-to-1 during training—completely eliminating anchor boxes and hand-crafted `NMS` post-processing.

### Use Cases
- Complex cluttered scenes where NMS suppresses valid overlapping objects (crowded retail, dense traffic, overlapping medical structures).
- Foundation for modern real-time transformer detectors (RT-DETR, Deformable DETR) and unified panoptic segmentation.

### Limitations
- **Slow training convergence:** Original DETR requires ~500 epochs to converge (vs. 12–36 for Faster R-CNN) due to sparse cross-attention initialization.
- **Small object weakness:** Standard DETR operates on low-resolution final backbone maps (`32×` downsampled), hurting small-object detection (addressed in Deformable DETR).
- **Higher compute/memory:** Global attention over high-resolution feature maps is heavier than single-stage Conv detectors.

### Why It Is Very Important
- **Paradigm shift to end-to-end set prediction:** Removed brittle heuristic engineering (anchor tuning, IoU thresholds, Non-Maximum Suppression) from object detection.
- **Unified detection & segmentation:** Directly inspired modern open-vocabulary detectors (Grounding DINO) and real-time DETR variants.

---

## 10. ResNet50 (Session 32)
paper - https://arxiv.org/abs/1512.03385

### Architecture
- **50-Layer Deep Residual Network:** Organized into 4 stages using **Bottleneck Residual Blocks** (`1×1` Conv reduce → `3×3` Conv → `1×1` Conv expand).
- **Identity Skip Connections (`F(x) + x`):** Adds the block input directly to its output, letting gradients flow cleanly backward through 50+ layers without vanishing.
- **Output:** Global Average Pooling → `2048`-dim embedding → `1000`-class linear head (or stripped head as a multi-scale backbone).

### Use Cases
- Standard pretrained feature-extraction backbone inside **Faster R-CNN**, **Mask R-CNN**, **DETR**, and **DeepLab**.
- Image classification, similarity search embeddings, and transfer-learning baselines.

### Limitations
- **Superseded in efficiency:** Newer architectures (`ConvNeXt`, `EfficientNet`, `Swin`, `ViT`) achieve higher accuracy per FLOP/parameter.
- **Fixed `7×7` stem + local convolutions:** Lacks global attention unless paired with transformer blocks.

### Why It Is Very Important
- **Solved the "degradation problem" of deep networks:** Before residual connections (`F(x) + x`), making networks deeper actually *worsened* training accuracy due to vanishing gradients and optimization collapse.
- **Universal industrial baseline:** Still one of the most battle-tested, widely supported backbones across PyTorch, TensorFlow, ONNX, and Triton inference benchmarks.

---

## 11. Faster R-CNN (Session 33)
paper - https://arxiv.org/abs/1506.01497
### Architecture
- **Two-Stage Region-Based Detector:**
  1. **Backbone + FPN:** Extracts multi-scale spatial feature maps (`ResNet50-FPN`).
  2. **Stage 1 — Region Proposal Network (RPN):** Slides over feature maps to propose candidate object regions (`anchors`) with objectness scores.
  3. **RoIAlign / RoIPool:** Crops and warps each proposed region from the feature map into a fixed-size grid (e.g., `7×7`).
  4. **Stage 2 — Detection Head:** Classifies each proposal and refines bounding-box coordinates.

### Use Cases
- High-precision detection tasks where accuracy on small/medium objects outweighs FPS (aerial/satellite analysis, medical lesion localization, legal/document layout parsing).
- Foundation for **Mask R-CNN** (adding a parallel pixel mask branch for instance segmentation).

### Limitations
- **Lower inference speed:** Sequential two-stage proposal + per-RoI classification typically runs much slower than YOLO (`5–15 FPS` vs. `60+ FPS`), making it poorly suited for lightweight edge devices.
- **Architectural complexity:** Requires tuning anchor scales/ratios, RPN thresholds, and two-stage NMS.

### Why It Is Very Important
- **Benchmark for localization precision:** Introduced the learned **Region Proposal Network (RPN)**, turning slow CPU-bound region proposals (`Selective Search`) into an end-to-end GPU pipeline.
- **Reference standard for two-stage detection:** Understanding Faster R-CNN vs. YOLO vs. DETR gives AI engineers full mastery of the accuracy–latency–complexity trade-off in computer vision.
