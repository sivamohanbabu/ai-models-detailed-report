# AI Models Detailed Technical Report (AI-TRAINING-2026)

A comprehensive architectural, practical, and strategic reference covering every machine learning, deep learning, reinforcement learning, NLP, and multimodal model from the 45-session [AI-TRAINING-2026 Curriculum](https://sivamohanbabu.github.io/AI-TRAINING-2026/#curriculum-table).

For each of the **20 model topics (16 specifically named architectures/algorithms)**, this repository documents:
- **Architecture** — Core components, layer/data flow, and key design innovations
- **Use Cases** — Industry applications and curriculum capstone projects
- **Limitations** — Computational bottlenecks, failure modes, and trade-offs
- **Why It Is Very Important** — Historical impact, practical necessity, and how it connects to modern AI systems

---

## Report Structure

| Section | File | Models Covered |
| :--- | :--- | :--- |
| **1. Core ML & Neural Networks** | [reports/01-core-ml-and-neural-networks.md](./reports/01-core-ml-and-neural-networks.md) | `scikit-learn` ML Pipelines, Dense Neural Network (PyTorch/TF), Isolation Forest |
| **2. Computer Vision & Segmentation** | [reports/02-computer-vision-and-segmentation.md](./reports/02-computer-vision-and-segmentation.md) | CNNs & Transfer Learning, YOLO, Object Tracking + OCR, U-Net, Vision Transformer (ViT), DETR, ResNet50, Faster R-CNN |
| **3. Sequence, NLP & LLMs** | [reports/03-sequence-nlp-and-llms.md](./reports/03-sequence-nlp-and-llms.md) | LSTM, Transformers & Pretrained LLMs (Hugging Face & NVIDIA NIM) |
| **4. Reinforcement Learning** | [reports/04-reinforcement-learning.md](./reports/04-reinforcement-learning.md) | Q-Learning, SARSA, Deep Q-Networks (DQN), Proximal Policy Optimization (PPO), Soft Actor-Critic (SAC) |
| **5. Multimodal & Vision-Language Models** | [reports/05-multimodal-and-vlms.md](./reports/05-multimodal-and-vlms.md) | Multimodal Transformers / VLMs, Qwen3-VL |
| **6. arXiv Research Papers Summary** | [reports/arxiv-papers-summary-report.md](./reports/arxiv-papers-summary-report.md) | All models with direct arXiv.org links & breakthroughs |

---

## Master Quick-Reference Matrix

| # | Model / Topic | Sessions | Family | Key Paper | Primary Strength | Primary Limitation |
| :---: | :--- | :---: | :--- | :--- | :--- | :--- |
| 1 | **scikit-learn ML Pipeline** | S9 | Classical ML | [Pedregosa et al. (2011)](https://jmlr.org/papers/v12/pedregosa11a.html) | Reproducible baselines, zero data leakage | Limited on raw images, video, or unstructured text |
| 2 | **Dense Neural Network (MLP)** | S10 | Deep Learning | [Rumelhart et al. (1986)](https://www.nature.com/articles/323533a0) | Universal function approximator for tabular/vector data | Parameter explosion & no spatial/temporal invariance |
| 3 | **Isolation Forest** | S34 | Classical ML | [Liu et al. (2008)](https://ieeexplore.ieee.org/document/4781136) | Fast unsupervised anomaly detection (O(n log n)) | Struggles with high-dim raw pixels & local density shifts |
| 4 | **CNN & Transfer Learning** | S11–12 | Vision | [Krizhevsky et al. (2012)](https://proceedings.neurips.cc/paper/2012/file/c399862d3b9d6b76c8436e924a68c45b-Paper.pdf) | Spatial translation equivariance & data efficiency | Local receptive field without global context |
| 5 | **YOLO** | S14, S17–18 | Vision Detection | [Redmon et al. (2016)](https://arxiv.org/abs/1506.02640) | Real-time single-stage object detection | Historically weaker on tiny/heavily overlapping objects |
| 6 | **Object Tracking + OCR** | S22 | Vision Pipeline | [Bewley et al. (2016)](https://arxiv.org/abs/1602.00763) | Spatio-temporal ID persistence + text extraction | Error compounding across multi-stage pipelines |
| 7 | **U-Net** | S27, S33 | Vision Segmentation | [Ronneberger et al. (2015)](https://arxiv.org/abs/1505.04597) | High-res pixel masks from small medical datasets | Limited global long-range context in pure CNN form |
| 8 | **Vision Transformer (ViT)** | S27, S31 | Vision | [Dosovitskiy et al. (2020)](https://arxiv.org/abs/2010.11929) | Global self-attention across entire images | Data-hungry; quadratic attention cost on high-res inputs |
| 9 | **DETR** | S32 | Vision Detection | [Carion et al. (2020)](https://arxiv.org/abs/2005.12872) | End-to-end set prediction without NMS | Slow convergence; high compute for small objects |
| 10 | **ResNet50** | S32 | Vision Backbone | [He et al. (2015)](https://arxiv.org/abs/1512.03385) | Deep feature extraction solved via skip connections | Outpaced on efficiency/scale by ConvNeXt & ViTs |
| 11 | **Faster R-CNN** | S33 | Vision Detection | [Ren et al. (2015)](https://arxiv.org/abs/1506.01497) | High-precision two-stage localization (RPN + ROI) | Too slow for high-FPS edge video streams |
| 12 | **LSTM** | S32 | Sequence | [Hochreiter & Schmidhuber (1997)](https://dl.acm.org/doi/10.1162/neco.1997.9.8.1743) | Learns temporal dependencies via gated memory | Sequential computation blocks parallel GPU scaling |
| 13 | **Transformers & Pretrained LLMs** | S24–25, 27, 29, 42 | NLP / GenAI | [Vaswani et al. (2017)](https://arxiv.org/abs/1706.03762) | Parallel self-attention, zero/few-shot reasoning | Quadratic context cost, hallucinations, heavy VRAM |
| 14 | **Q-Learning** | S38 | Tabular RL | [Watkins & Dayan (1992)](https://link.springer.com/article/10.1007/BF00992698) | Simple off-policy optimal value convergence | Infeasible for large/continuous state spaces |
| 15 | **SARSA** | S38 | Tabular RL | [Rummery & Niranjan (1994)](https://citeseerx.ist.psu.edu/document?repid=rep1&type=pdf&doi=10.1.1.17.2539) | Safer on-policy exploration near risky states | Suboptimal if exploration policy remains noisy |
| 16 | **Deep Q-Networks (DQN)** | S38 | Deep RL | [Mnih et al. (2015)](https://www.nature.com/articles/nature14236) | Scales value-based RL to images via replay & target nets | Discrete actions only; Q-value overestimation |
| 17 | **PPO** | S39 | Policy RL | [Schulman et al. (2017)](https://arxiv.org/abs/1707.06347) | Stable clipped updates for discrete & continuous control | On-policy sample inefficiency |
| 18 | **SAC** | S39 | Actor-Critic RL | [Haarnoja et al. (2018)](https://arxiv.org/abs/1801.01290) | Sample-efficient off-policy continuous control | Sensitive to reward scaling & hyperparameter tuning |
| 19 | **Multimodal Transformers / VLMs** | S43 | Multimodal | [Radford et al. (2021)](https://arxiv.org/abs/2103.00020) | Unified cross-modal vision + text reasoning | Token explosion from high-res images/video |
| 20 | **Qwen3-VL** | S44 | Flagship VLM | [Qwen Team (2025)](https://arxiv.org/abs/2502.13923) | Long-context (256K–1M), DeepStack fusion, GUI/video agents | High VRAM for large variants; latency in Thinking mode |

---

## Why This Progression Matters

The curriculum is intentionally structured as an **architectural ladder**:
1. **Foundations (`S9–10`, `S34`)** build discipline in leak-free pipelines, tensor math, loss optimization, and low-cost classical baselines before touching heavy GPUs.
2. **Spatial & Real-Time Vision (`S11–22`, `S27–33`)** progresses from basic CNNs and ResNet backbones to real-time YOLO, multi-stage Faster R-CNN, pixel-accurate U-Net, and transformer-based ViT/DETR.
3. **Temporal, Language & Control (`S24–25`, `S32`, `S38–42`)** contrasts sequential gating (`LSTM`) with parallel self-attention (`Transformers/LLMs`), and links perception to decision-making (`Q-Learning` → `DQN` → `PPO`/`SAC`).
4. **Unified Multimodal Intelligence (`S43–44`)** merges vision encoders with LLMs (`VLMs` and `Qwen3-VL`), enabling systems that can see, read, reason, and act across documents, video, and UIs.

---

*Related repository: [sivamohanbabu/ml-research-datasets](https://github.com/sivamohanbabu/ml-research-datasets)*
