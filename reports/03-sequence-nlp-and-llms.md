# 3. Sequence Modeling, NLP & Large Language Models

Covers recurrent sequence architectures (`LSTM`) and modern Transformer/LLM ecosystems (`Hugging Face`, `NVIDIA NIM`) from Sessions 24–25, 27, 29, 32, and 41–42.

---

## 12. LSTM (Long Short-Term Memory) (Session 32)
paper - https://dl.acm.org/doi/10.1162/neco.1997.9.8.1743
### Architecture
- **Recurrent Gated Memory Cell:** Processes sequences one timestep `t` at a time while maintaining both a **hidden state (`h_t`)** (short-term working memory) and a **cell state (`c_t`)** (long-term highway).
- **Three Multiplicative Gates:**
  1. **Forget Gate (`f_t`):** Decides what fraction of previous cell state `c_{t-1}` to discard.
  2. **Input Gate (`i_t`):** Decides what new candidate information `c̃_t` to write into memory.
  3. **Output Gate (`o_t`):** Controls how much of the updated cell state is exposed as `h_t`.
- **Constant Error Carousel:** Additive cell-state update (`c_t = f_t ⊙ c_{t-1} + i_t ⊙ c̃_t`) prevents gradients from vanishing exponentially over moderate sequence lengths.

### Use Cases
- Time-series forecasting (energy load, stock/sensor telemetry, predictive maintenance).
- Streaming sequential signals (ECG/EEG biosignals, audio/speech frames, video action trajectories over detected frames).
- Lightweight low-memory edge sequence classification where Transformers are overkill.

### Limitations
- **Sequential bottleneck:** Step `t` depends on `t-1`, preventing parallelization across timesteps during training and slowing scaling on GPUs/H200 clusters.
- **Long-range decay:** Beyond several hundred tokens, information compressed into a single fixed-size vector (`c_t`) still degrades compared to direct Transformer self-attention.
- **Superseded in NLP:** Modern text generation, QA, and summarization rely almost exclusively on Transformers.

### Why It Is Very Important
- **Solved vanilla RNN vanishing gradients:** Enabled practical sequence modeling across speech, handwriting, and early machine translation for over a decade.
- **Still relevant for streaming telemetry:** On compact multivariate sensor streams and edge time-series tasks, LSTMs remain fast, small, and easy to deploy.

---

## 13. Transformers & Pretrained LLMs (Hugging Face & NVIDIA NIM) (Sessions 24–25, 27, 29, 42)
paper - https://arxiv.org/abs/1706.03762
### Architecture
- **Core Self-Attention Mechanism:** Every token attends to every other token simultaneously via **Scaled Dot-Product Attention**:
  `Attention(Q, K, V) = softmax((Q K^T) / √d_k) V`
- **Model Variants:**
  - **Encoder-only (e.g., BERT/RoBERTa):** Bidirectional attention for classification, NER, embeddings.
  - **Decoder-only (e.g., Llama, Qwen, GPT-style):** Causal masked self-attention + KV-cache for autoregressive text generation and reasoning.
  - **Encoder–Decoder (e.g., T5/BART):** Sequence-to-sequence translation and summarization.
- **Curriculum Deployment Stack:**
  - **Hugging Face `pipelines` & `AutoClasses` (`AutoTokenizer`, `AutoModelForCausalLM`)** for local/hosted inference.
  - **NVIDIA Inference Microservices (NIM):** TensorRT-LLM / vLLM optimized containerized inference endpoints on DGX H200.
  - **Application Integration (Sessions 27 & 29):** Combining computer vision segmentation outputs (e.g., tumour metrics) with LLMs to generate automated clinical summaries and contextual reports.

### Use Cases
- Text classification, sentiment analysis, summarization, question answering, and code generation (Session 42).
-Automated report generation and RAG/contextual insights paired with CV pipelines (Sessions 27 & 29 — Tumour Delineation System).
- Enterprise AI microservices deployed via Docker/Kubernetes and NVIDIA NIM (Session 25).

### Limitations
- **Quadratic attention scaling (`O(n²)`):** Memory and compute grow quadratically with sequence length (mitigated via FlashAttention, GQA, and KV-cache quantization, but still VRAM-heavy).
- **Hallucinations & grounding failures:** Probabilistic next-token generation can produce fluent but factually wrong outputs—critical risk in medical/safety domains without RAG or verification.
- **Hardware & serving cost:** Large models (7B–70B+) require multi-GB GPU VRAM, quantized weights (`FP8`/`AWQ`/`GPTQ`), and optimized serving engines (`vLLM`/`TRT-LLM`).

### Why It Is Very Important
- **Foundation of modern AI:** Parallel self-attention unlocked web-scale pretraining, emergent reasoning, instruction following, and tool-using agents.
- **Unifies modalities and workflows:** Serves both as the core language engine and as the reasoning backbone inside modern Vision-Language Models (`VLMs`) and enterprise AI stacks.
