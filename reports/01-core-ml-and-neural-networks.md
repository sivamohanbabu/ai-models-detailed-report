# 1. Core ML & Neural Networks

Covers foundational supervised pipelines, dense deep learning classifiers, and classical unsupervised anomaly detection from Sessions 9, 10, and 34.

---

## 1. scikit-learn ML Pipeline (Session 9)
paper - https://jmlr.org/papers/v12/pedregosa11a.html
### Architecture
- **Structure:** Sequential directed acyclic workflow (`Transformer(s) → Estimator`) implemented via `sklearn.pipeline.Pipeline` and `ColumnTransformer`.
- **Flow:** Raw features pass through deterministic preprocessing steps (imputation, scaling, encoding, feature selection) fitted strictly on training folds, followed by a classical estimator (e.g., Logistic Regression, Random Forest, SVM, Gradient Boosting).
- **Execution:** `fit()` learns preprocessing statistics and model weights simultaneously; `predict()` applies identical transformations to unseen inputs.

### Use Cases
- Structured/tabular classification and regression baselines (fraud, churn, medical risk scoring, credit default).
- Fast feature-engineered visual/signal classification (e.g., HOG/color histograms or summary statistics extracted via OpenCV/NumPy).
- Production baseline benchmarking before deploying deep neural networks.

### Limitations
- **Unstructured data ceiling:** Cannot natively learn hierarchical representations from raw pixels, audio waveforms, or long text without manual feature engineering.
- **CPU/RAM bound:** Standard `scikit-learn` estimators do not run on GPUs or scale out-of-core easily to tens of millions of rows without specialized wrappers.
- **Static assumptions:** Assumes fixed tabular schema and independent rows unless explicitly engineered for sequences.

### Why It Is Very Important
- **Eliminates data leakage:** Guarantees scaling, imputation, and encoding parameters never leak validation/test distributions into training.
- **Fastest baseline standard:** A well-engineered classical pipeline often beats poorly tuned deep networks on small-to-medium tabular data at 1/100th the compute cost.
- **Production discipline:** Teaches the universal ML contract (`Input → Preprocessing → Model → Prediction → Metric`) used in every downstream deep learning system.

---

## 2. Dense Neural Network / Multi-Layer Perceptron (Session 10)
paper - https://www.nature.com/articles/323533a0
### Architecture
- **Structure:** Fully connected feedforward network (`Input Layer → [Linear (W·x + b) → Activation (ReLU/GELU)] × N → Output Head`).
- **Components:**
  - **Linear / Dense layers:** Every neuron connects to every neuron in the previous layer (`y = σ(Wx + b)`).
  - **Non-linear activations:** `ReLU`, `LeakyReLU`, `Sigmoid`, or `Softmax` allow the network to approximate non-linear decision boundaries.
  - **Optimization loop:** Forward pass → Loss (`CrossEntropyLoss` / `MSE`) → Backpropagation (`loss.backward()`) → Optimizer step (`SGD` / `Adam`).
- **Curriculum Implementation:** Built from scratch in both **PyTorch** (`nn.Module`, `DataLoader`) and **TensorFlow/Keras** (`tf.keras.Sequential`).

### Use Cases
- Tabular classification/regression when non-linear feature interactions matter.
- Classification and regression heads attached on top of frozen pretrained embeddings (CNN/ViT/LLM feature extractors).
- Embedding projection layers, recommender-system scoring towers, and RL policy/value networks.

### Limitations
- **Parameter explosion on images:** Flattening a `224×224×3` image (`150,528` inputs) into a 1,024-unit dense layer creates over 154 million parameters in the first layer alone.
- **No spatial or temporal inductive bias:** Destroys 2D pixel locality and 1D sequence ordering—shifting an object by 2 pixels changes every input index.
- **Prone to overfitting:** High parameter counts require dropout, weight decay, and batch/layer normalization on modest datasets.

### Why It Is Very Important
- **Universal building block:** Every modern architecture (CNNs, Transformers, VLMs, DQNs, PPO actors) relies on dense/linear projection heads and MLP blocks inside its layers.
- **Core training mechanics:** Mastering dense networks in PyTorch and TensorFlow teaches tensor shapes, autograd, batching, loss landscapes, and overfitting control—skills required for every subsequent session.

---

## 3. Isolation Forest (Session 34)
paper - https://ieeexplore.ieee.org/document/4781136
### Architecture
- **Core Principle:** Anomalies are *few and different*, so they require fewer random splits to isolate than normal points.
- **Structure:** Ensemble of **Isolation Trees (`iTrees`)**:
  1. Subsample a small batch of data (default `ψ = 256` points).
  2. Randomly select a feature and a random split value between its min and max.
  3. Recursively partition until each point is isolated or max tree depth is reached.
- **Scoring:** Points with **short average path length** across all trees receive high anomaly scores (near `1.0`); normal points buried deep in dense clusters have long path lengths.

### Use Cases
- **Manufacturing & Predictive Maintenance:** Detecting abnormal sensor vibrations, temperature spikes, or equipment wear without labeled failure examples.
- **Cybersecurity & Fraud:** Flagging anomalous network traffic, login bursts, or unusual financial transactions.
- **IoT & Data Quality Monitoring:** Detecting sensor drift or corrupted pipeline inputs in production ML systems.

### Limitations
- **Curse of dimensionality:** Random axis-aligned splits degrade when hundreds of irrelevant or noisy features dominate the feature space.
- **Local vs. global anomalies:** Struggles when normal data contains multiple clusters of very different densities (local density anomalies may blend in).
- **Axis-aligned bias:** Diagonal or non-linear manifold anomalies are harder to isolate cleanly without feature engineering or PCA/autoencoder embeddings.

### Why It Is Very Important
- **Solves the "zero-label" problem:** Real-world industrial failures and cyberattacks are rare and unlabelled—unsupervised anomaly detection works before failure labels exist.
- **Linear-time scalability:** Runs in `O(t · ψ log ψ)` training time with low memory, making it one of the most practical production baseline detectors in industry.
