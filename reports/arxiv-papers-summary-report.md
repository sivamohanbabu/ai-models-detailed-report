# Summary Report: AI Models with arXiv Research Papers

A curated quick-reference summary tracking every model in the **AI-TRAINING-2026 Curriculum** whose foundational research is published on [arXiv.org](https://arxiv.org/).

---

## arXiv Research Papers Matrix

| # | Model / Topic | Category | Primary Architecture | arXiv Link | Paper Title & Key Breakthrough |
| :---: | :--- | :--- | :--- | :--- | :--- |
| **1** | **YOLO (You Only Look Once)** | Vision Detection | Single-stage grid detection, CSP/C2f/C3k2 backbones, anchor-free heads | [arXiv:1506.02640](https://arxiv.org/abs/1506.02640) | *You Only Look Once: Unified, Real-Time Object Detection* (Redmon et al., CVPR 2016)<br>→ Replaced slow multi-stage region proposal pipelines with a single unified neural forward pass. |
| **2** | **Object Tracking (SORT)** | Vision Pipeline | Kalman filtering + Hungarian data association | [arXiv:1602.00763](https://arxiv.org/abs/1602.00763) | *Simple Online and Realtime Tracking* (Bewley et al., ICIP 2016)<br>→ Demonstrated real-time online bounding box tracking and ID persistence using lightweight state estimation. |
| **3** | **U-Net** | Vision Segmentation | Symmetric contracting encoder, expanding decoder, cross-skip connections | [arXiv:1505.04597](https://arxiv.org/abs/1505.04597) | *U-Net: Convolutional Networks for Biomedical Image Segmentation* (Ronneberger et al., MICCAI 2015)<br>→ High-precision pixel-level semantic segmentation from small datasets using skip connections. |
| **4** | **Vision Transformer (ViT)** | Vision Transformer | Patch tokenization (16×16), Multi-Head Self-Attention (MHSA), [CLS] token | [arXiv:2010.11929](https://arxiv.org/abs/2010.11929) | *An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale* (Dosovitskiy et al., ICLR 2021)<br>→ Proved pure Transformer architectures directly replace convolutions for global visual representation. |
| **5** | **DETR** | Vision Detection | CNN backbone + Transformer Encoder-Decoder + Bipartite matching loss | [arXiv:2005.12872](https://arxiv.org/abs/2005.12872) | *End-to-End Object Detection with Transformers* (Carion et al., ECCV 2020)<br>→ Eliminated handcrafted components like Non-Maximum Suppression (NMS) and anchor generation. |
| **6** | **ResNet50** | Vision Backbone | 50-layer deep CNN, bottleneck residual blocks, identity skip connections (F(x) + x) | [arXiv:1512.03385](https://arxiv.org/abs/1512.03385) | *Deep Residual Learning for Image Recognition* (He et al., CVPR 2016)<br>→ Solved the vanishing gradient problem in very deep networks, enabling 50+ to 152+ layer backbones. |
| **7** | **Faster R-CNN** | Vision Detection | Two-stage detector: Region Proposal Network (RPN) + RoI Pooling/Align head | [arXiv:1506.01497](https://arxiv.org/abs/1506.01497) | *Faster R-CNN: Towards Real-Time Object Detection with Region Proposal Networks* (Ren et al., NeurIPS 2015)<br>→ Integrated region proposal generation directly into the neural network for near real-time two-stage detection. |
| **8** | **Transformers & Pretrained LLMs** | NLP / LLMs | Multi-Head Scaled Dot-Product Attention, causal/bidirectional masking, residual bus | [arXiv:1706.03762](https://arxiv.org/abs/1706.03762) | *Attention Is All You Need* (Vaswani et al., NeurIPS 2017)<br>→ Eliminated recurrent loops, enabling massive parallel GPU pretraining that underpins modern LLMs. |
| **9** | **PPO (Proximal Policy Optimization)** | Reinforcement Learning | Clipped surrogate policy objective, Actor-Critic on-policy advantage updates | [arXiv:1707.06347](https://arxiv.org/abs/1707.06347) | *Proximal Policy Optimization Algorithms* (Schulman et al., arXiv 2017)<br>→ Stable and scalable policy gradient algorithm; standard engine for RLHF in frontier language models. |
| **10** | **SAC (Soft Actor-Critic)** | Reinforcement Learning | Off-policy actor-critic, maximum entropy RL objective, twin Q-networks | [arXiv:1801.01290](https://arxiv.org/abs/1801.01290) | *Soft Actor-Critic: Off-Policy Maximum Entropy Deep Reinforcement Learning with a Stochastic Actor* (Haarnoja et al., ICML 2018)<br>→ Sample-efficient, stable continuous control by encouraging exploration via entropy maximization. |
| **11** | **Multimodal Transformers / VLMs (CLIP)** | Multimodal AI | Dual encoder (Vision Transformer + Text Transformer), symmetric contrastive loss | [arXiv:2103.00020](https://arxiv.org/abs/2103.00020) | *Learning Transferable Visual Models From Natural Language Supervision* (Radford et al., ICML 2021)<br>→ Connected vision and language into a shared embedding space, foundational for zero-shot VLMs and generative AI. |
| **12** | **Qwen-VL / Qwen2.5-VL / Qwen3-VL** | Flagship VLM | Vision-language foundation model, Interleaved-MRoPE, dynamic resolution, deep multimodal fusion | [arXiv:2502.13923](https://arxiv.org/abs/2502.13923) | *Qwen2.5-VL Technical Report* (Qwen Team, 2025)<br>→ Flagship multimodal architecture for dense document parsing, multi-hour video understanding, and GUI agent actions. |

---

## Non-arXiv Classical Foundations (Peer-Reviewed Journal & Conference Papers)

For reference, the earlier classical architectures in the curriculum originated in academic journals prior to widespread arXiv preprints:

- **Dense Neural Network (MLP):** [Nature 1986 Paper](https://www.nature.com/articles/323533a0) — *Learning representations by back-propagating errors* (Rumelhart, Hinton, & Williams)
- **LSTM (Long Short-Term Memory):** [Neural Computation 1997 Paper](https://dl.acm.org/doi/10.1162/neco.1997.9.8.1743) — *Long Short-Term Memory* (Hochreiter & Schmidhuber)
- **CNNs (AlexNet):** [NeurIPS 2012 Paper](https://proceedings.neurips.cc/paper/2012/file/c399862d3b9d6b76c8436e924a68c45b-Paper.pdf) — *ImageNet Classification with Deep Convolutional Neural Networks* (Krizhevsky, Sutskever, & Hinton)
- **DQN (Deep Q-Networks):** [Nature 2015 Paper](https://www.nature.com/articles/nature14236) — *Human-level control through deep reinforcement learning* (Mnih et al.)
- **Q-Learning:** [Machine Learning 1992 Paper](https://link.springer.com/article/10.1007/BF00992698) — *Q-learning* (Watkins & Dayan)
- **Isolation Forest:** [IEEE ICDM 2008 Paper](https://ieeexplore.ieee.org/document/4781136) — *Isolation Forest* (Liu, Ting, & Zhou)
- **scikit-learn:** [JMLR 2011 Paper](https://jmlr.org/papers/v12/pedregosa11a.html) — *Scikit-learn: Machine Learning in Python* (Pedregosa et al.)
