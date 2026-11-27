# 5. Multimodal & Vision-Language Models (VLMs)

Covers multimodal transformer architectures and flagship VLM fine-tuning (`Qwen3-VL`) from Sessions 43–44.

---

## 19. Vision-Language Models (VLMs) & Multimodal Transformers (Session 43)
paper - https://arxiv.org/abs/2103.00020
### Architecture
A **three-part bridge architecture** unifying visual perception and language reasoning:
1. **Vision Encoder (e.g., ViT / SigLIP / CLIP-ViT):** Converts images or video frames into sequences of spatial patch embeddings.
2. **Modality Connector / Projector (e.g., MLP Projector, Q-Former, or Cross-Attention):** Projects visual patch tokens into the exact embedding dimension and semantic space of the language model.
3. **LLM Backbone (Decoder Transformer):** Processes interleaved **visual tokens + text tokens** jointly via causal self-attention to generate grounded answers, descriptions, structured JSON, or tool actions.

### Use Cases
- Visual Question Answering (VQA), document & receipt understanding, and chart/diagram interpretation.
- Educational tutors analyzing handwritten math, textbook diagrams, and student worksheets.
- Industrial inspection & multimodal medical report generation (combining scan imagery + clinical history).

### Limitations
- **Visual token explosion:** High-resolution images and multi-frame videos generate thousands of visual tokens, sharply increasing KV-cache VRAM and prefill latency.
- **Object hallucination:** VLMs can still rely on strong LLM language priors over subtle visual evidence when asked leading questions.
- **Fine-grained spatial limits:** Older fixed-resolution encoders downsample large documents, blurring tiny text or dense tables unless dynamic/multi-crop tiling is used.

### Why It Is Very Important
- **Eliminates brittle modality silos:** Replaces separate OCR + detector + captioner + LLM glue scripts with a single unified model capable of joint visual-textual reasoning.
- **Foundation for embodied & computer-use AI:** Essential for agents that inspect screens, read PDFs, or navigate physical environments.

---

## 20. Qwen3-VL (Session 44)
paper - https://arxiv.org/abs/2502.13923
### Architecture
Flagship Vision-Language Model family from Alibaba Cloud's Qwen team, upgrading standard VLMs with specialized spatial, temporal, and multi-scale innovations:
- **Interleaved-MRoPE (Multimodal Rotary Position Embedding):** Allocates full-frequency positional encodings across **time, width, and height** axes simultaneously, stabilizing long-horizon video reasoning and multi-image spatial tracking.
- **DeepStack Feature Fusion:** Fuses multi-level Vision Transformer (`ViT`) representations (low-level fine visual detail + high-level semantics) to preserve small text, chart grids, and dense document layouts.
- **Text-Timestamp Alignment for Video:** Explicitly aligns language tokens to video timestamps for second-level event localization and temporal grounding.
- **Native Long-Context (256K → 1M tokens):** Supports native 256K context (scalable to 1M) across interleaved text, images, and hours-long video.
- **Variants & Editions:** Offered in **Dense (`2B, 4B, 8B, 32B`)** and **Mixture-of-Experts (`30B-A3B, 235B-A22B`)** sizes, with both **Instruct** (fast instruction/JSON adherence) and **Thinking** (step-by-step chain-of-thought reasoning) editions.

### Use Cases
- **Educational Chat Pipeline & Fine-Tuning (Session 44):** Domain-specific multimodal tutoring that reads student diagrams, textbook screenshots, and problem sheets to deliver guided explanations.
- **Visual Agents & GUI Automation:** Perceiving desktop/mobile UI elements and executing multi-step software tasks.
- **Advanced Document Intelligence & OCR:** Reading dense, tilted, blurred, or low-light text across **32 languages**.
- **Long-Form Video Indexing & 3D Spatial Grounding:** Searching hours of video or estimating object depth/occlusions for spatial computing and robotics.
- **Visual Coding:** Converting UI screenshots or diagrams into working HTML/CSS/JS.

### Limitations
- **Compute & VRAM footprint:** While `2B/4B/8B` variants run on single GPUs, utilizing `256K–1M` context windows or large MoE variants requires high-VRAM clusters (e.g., DGX H200).
- **Latency in Thinking mode:** Step-by-step internal reasoning tokens increase time-to-first-token (`TTFT`), making Thinking editions slower for real-time voice/chat UIs.
- **Dynamic UI agent fragility:** Rapid UI layout shifts, animations, or unexpected pop-ups can still disrupt multi-step GUI agent loops.
- **Dense-scene hallucinations:** Heavily overlapping tiny objects or highly abstract charts can still trigger localized misreadings.

### Why It Is Very Important
- **Unifies perception, long-context memory, and agentic action:** Demonstrates the 2025–2026 frontier where a single open-weights VLM handles OCR, long video, spatial grounding, coding from screenshots, and domain fine-tuning (`LoRA`/`QLoRA` or full fine-tuning on DGX H200).
- **Capstone synthesis of the entire curriculum:** Combines Vision Transformers (`S27`), Transformer LLMs (`S24–25`), fine-tuning on H200 (`S17`), and end-to-end chat application deployment (`S44–45`).
