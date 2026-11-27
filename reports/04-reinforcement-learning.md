# 4. Reinforcement Learning (RL)

Covers tabular temporal-difference control (`Q-Learning`, `SARSA`), deep value-based RL (`DQN`), and modern policy-gradient / actor-critic methods (`PPO`, `SAC`) from Sessions 38–39.

---

## 14. Q-Learning (Session 38)
paper - https://link.springer.com/article/10.1007/BF00992698
### Architecture
- **Model-Free, Off-Policy Value-Based RL:** Maintains a tabular action-value table `Q(s, a)` mapping every discrete `(state, action)` pair to expected cumulative discounted reward.
- **Bellman Optimality Update Rule:**
  `Q(s, a) ← Q(s, a) + α [ r + γ · max_{a'} Q(s', a') - Q(s, a) ]`
- **Off-Policy Nature:** Learns the optimal greedy policy (`max_{a'} Q(s', a')`) regardless of the exploratory behavior policy (typically `ε-greedy`) used to collect transitions.

### Use Cases
- Discrete grid-world navigation, maze routing, inventory replenishment, and simple discrete scheduling problems.
- Teaching RL fundamentals (Markov Decision Processes, exploration vs. exploitation, Bellman backups).

### Limitations
- **Curse of dimensionality:** Requires storing an explicit `|S| × |A|` table—completely infeasible for continuous states (robotics, HVAC sensors) or high-dimensional images.
- **Maximization bias:** Taking `max_{a'} Q(s', a')` systematically overestimates noisy Q-values early in training.

### Why It Is Very Important
- **Theoretical cornerstone of value-based RL:** Proved agents can learn optimal policies directly from environment rewards without knowing transition physics (`model-free`).
- **Direct ancestor of DQN and RLHF/value-based algorithms.**

---

## 15. SARSA (State–Action–Reward–State–Action) (Session 38)
paper - https://citeseerx.ist.psu.edu/document?repid=rep1&type=pdf&doi=10.1.1.17.2539
### Architecture
- **Model-Free, On-Policy Value-Based RL:** Updates `Q(s, a)` using the **actual next action `a'`** chosen by the agent's current policy (e.g., `ε-greedy`), rather than the greedy `max`:
  `Q(s, a) ← Q(s, a) + α [ r + γ · Q(s', a') - Q(s, a) ]`
- **Quintet Update:** Named for the 5-tuple `(S_t, A_t, R_{t+1}, S_{t+1}, A_{t+1})`.

### Use Cases
- **Safety-critical discrete control:** Robotics/navigation tasks near hazards ("cliff walking") where exploratory mistakes carry catastrophic penalties, so the agent learns a safer path away from high-risk boundaries.
- Online adaptive discrete controllers where the deployed policy and learning policy are identical.

### Limitations
- **Tabular scaling limit:** Like Q-Learning, cannot handle continuous or high-dimensional image states without function approximation.
- **Conservative suboptimality:** As long as `ε > 0` exploration remains active, SARSA converges to a safer but lower-reward policy than Q-Learning's theoretical optimum.

### Why It Is Very Important
- **Clarifies on-policy vs. off-policy behavior:** Demonstrates why evaluating the *actual* exploration trajectory produces fundamentally safer policies than assuming ideal future behavior.

---

## 16. Deep Q-Networks (DQN) (Session 38)
paper - https://www.nature.com/articles/nature14236
### Architecture
- **Neural Function Approximation:** Replaces the `Q(s, a)` table with a deep neural network `Q_θ(s, a)` (CNN for visual frames or MLP for state vectors) outputting Q-values for all discrete actions simultaneously.
- **Two Crucial Stabilizers:**
  1. **Experience Replay Buffer:** Stores `(s, a, r, s', done)` transitions and samples random mini-batches to break temporal correlation and reuse data efficiently.
  2. **Target Network (`Q_{θ^-}`):** A slowly updated copy of the online network used to compute stable TD targets (`r + γ max_{a'} Q_{θ^-}(s', a')`), preventing moving-target divergence.

### Use Cases
- Vision-based discrete game agents (Atari, discrete simulation environments).
- Discrete resource allocation, traffic signal phase control, and discrete recommendation ranking.

### Limitations
- **Discrete actions only:** Taking `argmax_a Q(s, a)` cannot naturally select continuous action vectors (e.g., motor torques, steering angles, HVAC valve percentages).
- **Q-value overestimation:** Vanilla DQN still overestimates action values (requiring Double DQN, Dueling DQN, or Rainbow extensions).
- **Sample hunger:** Requires hundreds of thousands to millions of environment frames for visual tasks.

### Why It Is Very Important
- **Launched the Deep RL era:** First algorithm to learn human-level control directly from raw high-dimensional pixels end-to-end.
- **Introduced Experience Replay & Target Networks:** Stability patterns still embedded across modern off-policy RL (`SAC`, `TD3`).

---

## 17. Proximal Policy Optimization (PPO) (Session 39)
paper - https://arxiv.org/abs/1707.06347
### Architecture
- **On-Policy Actor–Critic Policy Gradient:**
  - **Actor (`π_θ(a|s)`):** Outputs action probabilities (discrete) or Gaussian mean/std (continuous).
  - **Critic (`V_φ(s)`):** Estimates state value to compute **Generalized Advantage Estimation (`GAE`)**.
- **Clipped Surrogate Objective:**
  `L^{CLIP}(θ) = E_t [ min( r_t(θ) A_t, clip(r_t(θ), 1 - ε, 1 + ε) A_t ) ]`
  where `r_t(θ) = π_θ(a_t|s_t) / π_{θ_{old}}(a_t|s_t)`.
- **Mechanism:** Constrains how far a policy update can move in one step (`±ε`, typically `0.2`), giving trust-region stability without TRPO's expensive second-order Hessian math.

### Use Cases
- **LLM Alignment (RLHF):** Standard reinforcement learning optimizer for aligning chat/reasoning LLMs against reward models.
- **Sim-to-Real Robotics & Locomotion:** Quadruped/humanoid walking, drone control, and Isaac Gym massively parallel GPU simulations.
- **Complex Strategic Games & HVAC/Building Control:** Discrete and continuous multi-agent or physics control.

### Limitations
- **On-policy sample inefficiency:** Discards collected trajectories after every policy update—expensive when real-world or slow simulator rollouts cost time.
- **Reward hacking & sensitive tuning:** Without careful reward shaping, KL penalties, or advantage normalization, policies can exploit simulator loopholes.

### Why It Is Very Important
- **The default workhorse of modern RL:** Unifies simplicity, robustness, and support for both discrete and continuous action spaces—powering both robotics and frontier LLM post-training (`RLHF`).

---

## 18. Soft Actor-Critic (SAC) (Session 39)
paper - https://arxiv.org/abs/1801.01290
### Architecture
- **Off-Policy Maximum-Entropy Actor–Critic:** Maximizes **expected reward PLUS policy entropy**:
  `J(π) = Σ_t E [ r(s_t, a_t) + α · H(π(·|s_t)) ]`
- **Key Components:**
  - **Stochastic Actor:** Samples continuous actions via the **reparameterization trick** (`tanh`-squashed Gaussian) so gradients flow cleanly through action sampling.
  - **Twin Clipped Q-Networks (`Q_1, Q_2`):** Takes `min(Q_1, Q_2)` to suppress Q-value overestimation bias.
  - **Automatic Entropy Temperature (`α`):** Dynamically tunes exploration vs. exploitation during training, backed by an **Experience Replay Buffer**.

### Use Cases
- **Continuous robotic manipulation & locomotion:** Dexterous robotic arms, autonomous driving steering/throttle, and physical control where every real-world sample is costly.
- **Energy & industrial process control:** Continuous HVAC setpoint optimization, smart-grid battery dispatch, and chemical reactor control.

### Limitations
- **Continuous-first design:** Primarily built for continuous action spaces (discrete variants exist but are less standard than PPO/DQN).
- **Sensitivity to reward scale & replay memory:** Poorly scaled rewards or stale replay buffers can destabilize critic targets; maintaining twin Q-networks + target networks increases compute per step.

### Why It Is Very Important
- **Best-in-class sample efficiency for continuous control:** By combining off-policy replay with maximum-entropy exploration, SAC learns complex continuous behaviors in far fewer environment steps than on-policy PPO and generalizes more robustly to disturbances.
