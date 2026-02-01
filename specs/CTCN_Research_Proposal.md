# Contrastive Temporal Consistency Network (CTCN)

## A Learned Defense Against Adversarial Attacks on Vision-Language-Action Models

**Version**: 2.0 (Revised with Validation Fixes)

---

## Document Information

| Field | Value |
|-------|-------|
| **Version** | 2.0 |
| **Status** | Research Proposal (Revised) |
| **Contribution Type** | Architectural Novelty |
| **Target Venues** | ECCV, CVPR, CoRL, ICRA |
| **Revision Notes** | Addressed theoretical overclaims, improved negative sampling, added caveats |

---

## Executive Summary

CTCN introduces a **learned temporal consistency verification** mechanism for detecting adversarial attacks on Vision-Language-Action (VLA) models. Unlike existing defenses that rely on hand-crafted features (optical flow, image transforms), CTCN learns task-specific consistency patterns from clean robot trajectories through self-supervised contrastive learning.

**Core Innovation**: An action-conditioned cross-attention architecture that learns to verify whether observed visual transitions are consistent with executed robot actions, enabling detection of adversarial perturbations that disrupt this learned consistency.

**Important Note**: The effectiveness of CTCN depends on the empirical alignment between CTCN's learned features and those used by the target VLA. This alignment is encouraged by design but must be validated experimentally.

---

## Table of Contents

1. [Problem Statement](#1-problem-statement)
2. [Theoretical Foundation](#2-theoretical-foundation)
3. [Mathematical Framework](#3-mathematical-framework)
4. [Architecture Specification](#4-architecture-specification)
5. [Training Methodology](#5-training-methodology)
6. [Detection Mechanism](#6-detection-mechanism)
7. [Complementarity Analysis](#7-complementarity-analysis)
8. [Theoretical Guarantees and Limitations](#8-theoretical-guarantees-and-limitations)
9. [Implementation Roadmap](#9-implementation-roadmap)
10. [Validation Criteria](#10-validation-criteria)

---

## 1. Problem Statement

### 1.1 Context

Vision-Language-Action (VLA) models map visual observations and language instructions to robot actions. These models are vulnerable to adversarial perturbations—small, imperceptible modifications to input images that cause catastrophic action errors.

### 1.2 Limitations of Existing Defenses

| Defense Type | Example | Limitation |
|--------------|---------|------------|
| Pixel-level temporal | TCD (optical flow) | May miss attacks that maintain pixel-level consistency |
| Transform-based | TCV | Can be partially evaded with Expectation Over Transformation (EOT) |
| Adversarial training | EDPA | Requires known attack types; limited generalization |
| Diffusion purification | DiffPure | Generic; not action-aware; high latency (~500ms+) |

### 1.3 Key Insight

Existing defenses operate at the **pixel level** or use **pre-trained generic models**. None learn VLA-specific or task-specific consistency patterns. CTCN addresses this gap by learning what "normal" temporal transitions look like for a specific robot task.

### 1.4 Research Question

> Can we learn a temporal consistency model from clean robot operation that detects adversarial attacks by identifying violations of learned transition patterns?

### 1.5 Scope and Assumptions

**In Scope**:
- Detecting adversarial perturbations on visual inputs to VLAs
- Attacks applied to single or multiple consecutive frames
- Defense operating alongside (not inside) the VLA

**Assumptions**:
- Clean training trajectories are available
- Executed actions are recorded accurately (from motor encoders)
- Visual domain at deployment matches training domain

**Out of Scope**:
- Attacks on language instructions
- Physical attacks (adversarial objects in the real world)
- Attacks on proprioceptive inputs

---

## 2. Theoretical Foundation

### 2.1 Contrastive Learning for Semantic Representations

**Established Result** (Chen et al., 2020; He et al., 2020): Contrastive learning with appropriate positive/negative pairs learns representations that capture semantic similarity rather than pixel-level similarity.

**Formal Statement**: Let f: X → Z be an encoder trained with contrastive loss:

$$\mathcal{L}_{contrast} = -\log \frac{\exp(\text{sim}(z_i, z_j^+)/\tau)}{\sum_{k} \exp(\text{sim}(z_i, z_k)/\tau)}$$

where (i, j+) are positive pairs (semantically similar) and other k are negatives.

The learned encoder satisfies:
$$\mathbb{E}[\text{sim}(f(x), f(x^+))] > \mathbb{E}[\text{sim}(f(x), f(x^-))]$$

for semantically similar x+ and dissimilar x-.

**Relevance to CTCN**: We extend this principle to temporal sequences with action conditioning.

### 2.2 Temporal Consistency in Video

**Established Result** (Qian et al., 2021; VideoMoCo): Temporal contrastive learning on video learns representations where temporally adjacent frames have similar features, capturing motion and transformation patterns.

**Formal Statement**: For video frames {x_t}, an encoder trained with temporal contrastive learning satisfies:

$$\text{sim}(f(x_t), f(x_{t+1})) > \text{sim}(f(x_t), f(x_{t+k})) \quad \text{for } k > 1$$

The margin increases with temporal distance k.

### 2.3 Action-Conditioned Transitions

**Novel Contribution**: We extend temporal consistency to incorporate executed actions.

**Intuition**: In robot operation, the transition x_{t-1} → x_t is not arbitrary—it depends on the action a_{t-1} executed by the robot. A model that understands this relationship can verify consistency.

**Definition (Action-Conditioned Temporal Consistency)**: 
A transition (x_{t-1}, a_{t-1}, x_t) is **consistent** if x_t represents a plausible world state resulting from executing action a_{t-1} in the state depicted by x_{t-1}.

### 2.4 Why Adversarial Attacks May Violate Consistency

**Hypothesis 2.1 (Attack-Consistency Relationship)**

> **Note**: This is a hypothesis to be validated empirically, not a proven theorem.

Let VLA be a vision-language-action model with encoder f_VLA, and let CTCN have encoder f_CTCN. For an adversarial perturbation δ applied to x_t:

**Observation**: If the attack succeeds, then VLA(x_t + δ) ≠ VLA(x_t), which requires f_VLA(x_t + δ) ≠ f_VLA(x_t) for deterministic models.

**Hypothesis**: If f_CTCN captures features correlated with those in f_VLA, then:
$$f_{CTCN}(x_t + \delta) \neq f_{CTCN}(x_t)$$

This feature change would disrupt temporal consistency:
$$\text{Consistency}(x_{t-1}, a_{t-1}, x_t + \delta) < \text{Consistency}(x_{t-1}, a_{t-1}, x_t)$$

**Reasoning** (not proof):
1. Successful attack requires different action output from VLA
2. Different action requires different internal representation (for deterministic models)
3. If CTCN learns similar visual features, it will also see different representations
4. Changed features at time t, with unchanged features at t-1, creates inconsistency
5. CTCN may detect this inconsistency

**Critical Assumption**: f_CTCN captures information correlated with what f_VLA uses. This is encouraged by:
- Training on the same visual domain (robot workspace)
- Learning action-relevant features through action conditioning
- Optional: Initializing f_CTCN from f_VLA encoder weights

**Why This Might Fail**:
- f_CTCN and f_VLA are different architectures trained with different objectives
- An attack could perturb features that f_VLA uses but f_CTCN ignores
- The correlation between encoders is empirical, not guaranteed

**Validation Required**: The encoder alignment hypothesis must be validated by measuring detection rates on actual attacks. Section 10 specifies the required experiments.

---

## 3. Mathematical Framework

### 3.1 Notation

| Symbol | Definition |
|--------|------------|
| x_t ∈ ℝ^{H×W×3} | Visual observation at time t |
| a_t ∈ ℝ^d | Action executed at time t (d-dimensional, typically 6-7 DoF) |
| f: X → Z | Visual encoder mapping images to feature space Z ⊆ ℝ^n |
| h: A → E | Action encoder mapping actions to embedding space E ⊆ ℝ^m |
| g: Z × Z × E → [0,1] | Consistency scoring function |
| s(x_t, x_{t-1}, a_{t-1}) | Consistency score for transition |
| τ ∈ [0,1] | Detection threshold |

### 3.2 Consistency Score Definition

The CTCN consistency score is defined as:

$$s(x_t, x_{t-1}, a_{t-1}) = g(f(x_t), f(x_{t-1}), h(a_{t-1}))$$

where g is the learned cross-attention fusion module.

**Properties** (enforced by training):
- s ≈ 1 for consistent transitions (clean data)
- s < 1 for inconsistent transitions (attacks, anomalies)

### 3.3 Cross-Attention Formulation

The fusion function g uses cross-attention:

**Step 1: Feature Extraction**
$$z_t = f(x_t) \in \mathbb{R}^{n}, \quad z_{t-1} = f(x_{t-1}) \in \mathbb{R}^{n}, \quad e_a = h(a_{t-1}) \in \mathbb{R}^{m}$$

**Step 2: Context Construction**

Reshape vectors to sequence format for attention:
$$\tilde{z}_t = z_t.\text{unsqueeze}(0) \in \mathbb{R}^{1 \times n}$$
$$C = \text{stack}([z_{t-1}, e_a]) \in \mathbb{R}^{2 \times n}$$

Note: We require m = n for uniform attention. Architecture sets both to 384.

**Step 3: Cross-Attention**
$$\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right)V$$

$$z_{attended} = \text{CrossAttention}(Q=\tilde{z}_t, K=C, V=C).\text{squeeze}(0) \in \mathbb{R}^{n}$$

**Step 4: Consistency Computation**

$$\text{diff} = z_t - z_{t-1} \in \mathbb{R}^{n}$$
$$\text{prod} = z_t \odot z_{t-1} \in \mathbb{R}^{n}$$
$$\text{combined} = [z_{attended}; \text{diff}; \text{prod}] \in \mathbb{R}^{3n}$$
$$s = \sigma(\text{MLP}(\text{combined})) \in [0, 1]$$

where σ is the sigmoid function ensuring s ∈ [0,1].

### 3.4 Training Objective

**Contrastive Loss on Transitions**:

For a batch of N clean transitions {(x_t^i, x_{t-1}^i, a_{t-1}^i)}:

$$\mathcal{L}_{CTCN} = -\frac{1}{N}\sum_{i=1}^{N}\left[\log s_i^+ + \frac{1}{|neg(i)|}\sum_{j \in \text{neg}(i)} \log(1 - s_i^{(j)})\right]$$

where:
- s_i^+ = s(x_t^i, x_{t-1}^i, a_{t-1}^i) is the positive (real transition) score
- s_i^{(j)} are negative (fake transition) scores
- The 1/|neg(i)| factor ensures balanced weighting between positive and negative terms

**Negative Sampling Strategy**:

| Negative Type | Construction | Purpose | Difficulty |
|---------------|--------------|---------|------------|
| **Hard frame negative** | s(x_{t+k}^i, x_{t-1}^i, a_{t-1}^i) where k ∈ {2,3,4} | Learn frame consistency | Hard |
| **Hard action negative** | s(x_t^i, x_{t-1}^i, a_{t+k}^i) where k ∈ {1,2,3} | Learn action-transition relationship | Medium |
| **Cross-trajectory negative** | s(x_t^j, x_{t-1}^i, a_{t-1}^i) where j ≠ i | Learn trajectory coherence | Medium |

**Rationale for Hard Negatives**:

Random negatives (e.g., completely random frames or actions) are too easy and may lead to shortcut learning. Hard negatives force the model to learn fine-grained consistency:

- **Hard frame negative**: Uses nearby frames from the same trajectory. The model must distinguish between "frame 2 steps later" vs "frame 1 step later."
- **Hard action negative**: Uses actions from nearby timesteps. The model must understand that small action differences lead to different valid transitions.
- **Cross-trajectory negative**: Uses frames from different trajectories with similar actions. The model must learn trajectory-specific consistency.

### 3.5 Detection Rule

**Binary Detection**:
$$\text{Detect}(x_t, x_{t-1}, a_{t-1}) = \mathbb{1}[s(x_t, x_{t-1}, a_{t-1}) < \tau]$$

**Threshold Calibration**:

Using clean validation data, compute empirical statistics:
$$\mu_{clean} = \mathbb{E}_{clean}[s], \quad \sigma_{clean} = \sqrt{\text{Var}_{clean}[s]}$$

Set threshold:
$$\tau = \mu_{clean} - k \cdot \sigma_{clean}$$

where k controls the trade-off between false positives and detection sensitivity.

**False Positive Rate Bounds**:

| Assumption | Formula | k=2 | k=3 | k=4 |
|------------|---------|-----|-----|-----|
| Gaussian (optimistic) | 1 - Φ(k) | 2.28% | 0.13% | 0.003% |
| Chebyshev (conservative) | 1/k² | 25% | 11.1% | 6.25% |
| **Empirical (recommended)** | Measure directly | Varies | Varies | Varies |

**Important**: The Gaussian assumption is unlikely to hold exactly since scores are bounded in [0,1]. Always validate the FP rate empirically on held-out clean data.

### 3.6 Detection Sensitivity Analysis

**Intuition** (not a formal guarantee):

Let Δz = ||f(x_t + δ) - f(x_t)|| be the feature displacement caused by perturbation δ.

For small perturbations, the consistency score change is approximately:
$$\Delta s \approx \nabla_{z_t} s \cdot \Delta z$$

The actual relationship is nonlinear and depends on:
- The direction of Δz relative to the gradient
- The local curvature of the consistency function
- The specific architecture of g

**Empirical Characterization Required**:
- Plot detection rate vs. perturbation magnitude ε
- Characterize the detection boundary in feature space
- Identify the minimum perturbation that causes detection

---

## 4. Architecture Specification

### 4.1 Overall Architecture

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                         CTCN Architecture                                    │
│                                                                             │
│  Inputs:                                                                    │
│  ┌──────────┐    ┌──────────┐    ┌──────────┐                              │
│  │ x_{t-1}  │    │   x_t    │    │ a_{t-1}  │                              │
│  │ (H×W×3)  │    │ (H×W×3)  │    │   (d)    │                              │
│  └────┬─────┘    └────┬─────┘    └────┬─────┘                              │
│       │               │               │                                     │
│       ▼               ▼               ▼                                     │
│  ┌─────────────────────────┐    ┌───────────┐                              │
│  │    Visual Encoder f     │    │  Action   │                              │
│  │      (shared weights)   │    │  Encoder  │                              │
│  │       ViT-Small         │    │    h      │                              │
│  └────┬──────────┬─────────┘    └─────┬─────┘                              │
│       │          │                    │                                     │
│       ▼          ▼                    ▼                                     │
│    z_{t-1}      z_t                  e_a                                    │
│    [384]       [384]               [384]                                    │
│       │          │                    │                                     │
│       └──────────┼────────────────────┘                                     │
│                  │                                                          │
│                  ▼                                                          │
│       ┌─────────────────────┐                                              │
│       │   Cross-Attention   │                                              │
│       │   Fusion Module     │                                              │
│       │        g            │                                              │
│       └──────────┬──────────┘                                              │
│                  │                                                          │
│                  ▼                                                          │
│       ┌─────────────────────┐                                              │
│       │  Consistency Head   │                                              │
│       │   MLP + Sigmoid     │                                              │
│       └──────────┬──────────┘                                              │
│                  │                                                          │
│                  ▼                                                          │
│           s ∈ [0, 1]                                                        │
│       (consistency score)                                                   │
│                                                                             │
└─────────────────────────────────────────────────────────────────────────────┘
```

### 4.2 Component Specifications

#### 4.2.1 Visual Encoder (f)

**Architecture**: Vision Transformer (ViT-Small)

| Parameter | Value | Rationale |
|-----------|-------|-----------|
| Input size | 224 × 224 | Standard; matches most pretrained models |
| Patch size | 16 × 16 | Balance granularity/efficiency |
| Embedding dim | 384 | ViT-Small standard |
| Depth | 12 layers | Sufficient capacity |
| Heads | 6 | ViT-Small standard |
| Output dim (n) | 384 | CLS token embedding |
| Parameters | ~22M | Lightweight |

**Weight Sharing**: The same encoder processes both x_t and x_{t-1}.

**Initialization Options** (in order of preference):
1. **VLA encoder weights** (if accessible): Best alignment with VLA features
2. **ImageNet pre-trained ViT**: Good general features, recommended default
3. **DINOv2 pre-trained**: Strong semantic features
4. **Random initialization**: Baseline only

#### 4.2.2 Action Encoder (h)

**Architecture**: Multi-Layer Perceptron

| Layer | Input Dim | Output Dim | Activation |
|-------|-----------|------------|------------|
| Linear 1 | d (typically 7) | 128 | GELU |
| Linear 2 | 128 | 256 | GELU |
| Linear 3 | 256 | 384 | None |

**Design Rationale**: 
- Output dimension matches visual embedding for uniform attention
- Two hidden layers sufficient for action representation
- No activation on output to allow full range
- GELU for smooth gradients

**Initialization**: Xavier uniform for weights, zeros for biases.

#### 4.2.3 Cross-Attention Fusion Module (g)

**Multi-Head Cross-Attention**:

| Parameter | Value |
|-----------|-------|
| Embedding dim | 384 |
| Number of heads | 8 |
| Head dim | 48 |
| Dropout | 0.1 |
| FFN expansion | 4× |

**Architecture Details**:

```
Input: z_t [384], z_{t-1} [384], e_a [384]

1. Reshape: z_t → [1, 384] (query), stack([z_{t-1}, e_a]) → [2, 384] (key/value)
2. Layer Normalization on query
3. Multi-Head Cross-Attention
   - Q = W_Q · z_t          [1, 384]
   - K = W_K · context      [2, 384]
   - V = W_V · context      [2, 384]
   - Attention weights: softmax(QK^T / sqrt(48)) → [1, 2]
   - Output: weights @ V → [1, 384]
4. Residual connection: output = output + z_t
5. Layer Normalization
6. Feed-forward network: Linear(384, 1536) → GELU → Linear(1536, 384)
7. Residual connection
8. Squeeze: [1, 384] → [384]
```

#### 4.2.4 Consistency Head

**Architecture**: 

| Layer | Input Dim | Output Dim | Activation |
|-------|-----------|------------|------------|
| Concat | 3 × 384 | 1152 | - |
| Linear 1 | 1152 | 384 | GELU |
| Dropout | - | - | p=0.1 |
| Linear 2 | 384 | 192 | GELU |
| Dropout | - | - | p=0.1 |
| Linear 3 | 192 | 1 | Sigmoid |

**Input Construction**:
- z_attended: Cross-attention output (384-dim)
- z_t - z_{t-1}: Feature difference (384-dim)
- z_t ⊙ z_{t-1}: Element-wise product (384-dim)
- Concatenated: 1152-dim

### 4.3 Computational Complexity

| Component | FLOPs (approximate) | Parameters |
|-----------|---------------------|------------|
| Visual Encoder (×2) | 2 × 4.6G = 9.2G | 22M (shared) |
| Action Encoder | ~0.2M | 0.15M |
| Cross-Attention | ~50M | 1.2M |
| Consistency Head | ~0.9M | 0.6M |
| **Total** | **~9.3G** | **~24M** |

**Latency Estimates** (on A100 GPU):

| Configuration | Estimated Latency |
|---------------|-------------------|
| Batched (batch=32) | ~25ms total |
| Single sample | ~40-50ms total |
| With TCD (RAFT) | +30-50ms |
| With TCV (K=3) | +250-350ms |

**Note**: Single-sample latency is higher than batched due to GPU kernel launch overhead. The 20ms estimate in v1.0 was optimistic for batched inference only.

---

## 5. Training Methodology

### 5.1 Data Requirements

**Training Data**: Clean robot trajectories

| Data Type | Format | Minimum Quantity | Recommended |
|-----------|--------|------------------|-------------|
| Visual observations | RGB images (H×W×3) | 10,000 frames | 50,000+ frames |
| Executed actions | d-dimensional vectors | Paired with frames | Same |
| Trajectories | Sequential frame-action pairs | 100+ trajectories | 500+ trajectories |

**Data Sources**:
1. Robot demonstration datasets (same as VLA training data)
2. Simulation environments (if visual domain matches deployment)
3. Autonomous robot operation logs

**Data Quality Requirements**:
- Actions must be actually executed, not commanded (use motor encoder feedback)
- Frames must be temporally aligned with actions
- No adversarial perturbations in training data

### 5.2 Training Procedure

#### Phase 1: Data Preparation

**Step 1.1**: Organize trajectories into (x_t, x_{t-1}, a_{t-1}) tuples

For each trajectory τ = [(x_0, a_0), (x_1, a_1), ..., (x_T, a_T)]:
- Extract tuples: {(x_1, x_0, a_0), (x_2, x_1, a_1), ..., (x_T, x_{T-1}, a_{T-1})}
- Store trajectory ID with each tuple for hard negative mining

**Step 1.2**: Create train/val/test splits

- Split by trajectory (not by tuple) to prevent leakage
- Recommended: 70% train, 15% val, 15% test
- Ensure action distribution is similar across splits

#### Phase 2: Model Training

**Step 2.1**: Initialize components

```python
# Visual encoder: ImageNet-pretrained ViT-Small
visual_encoder = timm.create_model('vit_small_patch16_224', pretrained=True)

# Action encoder: Xavier initialization
action_encoder = ActionMLP(action_dim=7, embed_dim=384)
nn.init.xavier_uniform_(action_encoder.linear1.weight)

# Cross-attention: Xavier initialization
cross_attention = CrossAttentionFusion(dim=384, heads=8)

# Consistency head: Xavier initialization, small bias on final layer
consistency_head = ConsistencyMLP(input_dim=1152, output_dim=1)
nn.init.constant_(consistency_head.final_linear.bias, 0.0)  # Start at s=0.5
```

**Step 2.2**: Training loop with hard negatives

```python
for epoch in range(num_epochs):
    for batch in dataloader:
        x_t, x_prev, a_prev, traj_id, t_idx = batch
        
        # Positive score
        s_pos = model(x_t, x_prev, a_prev)
        
        # Hard frame negative: frame from 2-4 steps later in same trajectory
        x_hard_frame = get_frame(traj_id, t_idx + randint(2, 5))
        s_neg_frame = model(x_hard_frame, x_prev, a_prev)
        
        # Hard action negative: action from 1-3 steps later in same trajectory
        a_hard = get_action(traj_id, t_idx + randint(1, 4))
        s_neg_action = model(x_t, x_prev, a_hard)
        
        # Cross-trajectory negative: frame from different trajectory
        x_cross = get_frame(different_traj_id, random_t)
        s_neg_cross = model(x_cross, x_prev, a_prev)
        
        # Balanced loss
        loss_pos = -torch.log(s_pos.clamp(min=1e-8)).mean()
        loss_neg = -(torch.log((1 - s_neg_frame).clamp(min=1e-8)).mean() +
                     torch.log((1 - s_neg_action).clamp(min=1e-8)).mean() +
                     torch.log((1 - s_neg_cross).clamp(min=1e-8)).mean()) / 3
        
        loss = loss_pos + loss_neg
        
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
    
    scheduler.step()
```

**Step 2.3**: Hyperparameters

| Hyperparameter | Value | Notes |
|----------------|-------|-------|
| Optimizer | AdamW | β1=0.9, β2=0.999 |
| Weight decay | 0.01 | Applied to all params except biases |
| Learning rate | 1e-4 | Peak after warmup |
| LR schedule | Cosine decay | From 1e-4 to 1e-6 |
| Batch size | 64 | Positive tuples per batch |
| Negatives per positive | 3 | One of each type |
| Epochs | 50-100 | Until val loss plateaus |
| Warmup epochs | 5 | Linear warmup from 1e-6 |
| Gradient clipping | 1.0 | Max norm |

#### Phase 3: Threshold Calibration

**Step 3.1**: After training, freeze model weights

**Step 3.2**: Compute scores on clean validation set

```python
model.eval()
scores = []
with torch.no_grad():
    for x_t, x_prev, a_prev in val_loader:
        s = model(x_t, x_prev, a_prev)
        scores.extend(s.cpu().tolist())

scores = np.array(scores)
```

**Step 3.3**: Analyze score distribution

```python
mu_clean = scores.mean()
sigma_clean = scores.std()

# Check distribution shape
from scipy import stats
_, normality_p = stats.shapiro(scores[:5000])  # Shapiro-Wilk test
print(f"Normality p-value: {normality_p}")  # If p < 0.05, not Gaussian

# Visualize
plt.hist(scores, bins=50, density=True)
plt.title(f"Clean Score Distribution: μ={mu_clean:.3f}, σ={sigma_clean:.3f}")
```

**Step 3.4**: Set threshold empirically

```python
# Target FP rate
target_fp_rate = 0.02  # 2%

# Find threshold that achieves target FP rate
tau = np.percentile(scores, target_fp_rate * 100)

# Verify
actual_fp_rate = (scores < tau).mean()
print(f"Threshold: {tau:.4f}, Actual FP rate: {actual_fp_rate:.2%}")
```

### 5.3 Training Considerations

**Monitoring for Collapse**:
- Track mean positive score (should approach 0.9-1.0)
- Track mean negative score (should approach 0.0-0.1)
- If both approach 0.5, training has collapsed

**Early Stopping Criteria**:
- Val loss doesn't improve for 10 epochs
- Score separation (mean_pos - mean_neg) exceeds 0.8

**Data Augmentation** (optional, on x_t only):
- Color jitter (brightness ±10%, contrast ±10%)
- Random crop (90-100% of image)
- Do NOT apply geometric transforms that misalign with action

---

## 6. Detection Mechanism

### 6.1 Inference Pipeline

**Input**: Current frame x_t, previous frame x_{t-1}, executed action a_{t-1}

**Output**: Binary detection decision, consistency score

```python
def ctcn_detect(model, x_t, x_prev, a_prev, threshold):
    """
    Args:
        model: Trained CTCN model
        x_t: Current frame [H, W, 3]
        x_prev: Previous frame [H, W, 3]
        a_prev: Executed action [d]
        threshold: Detection threshold τ
    
    Returns:
        is_attack: Boolean detection decision
        score: Consistency score in [0, 1]
    """
    model.eval()
    with torch.no_grad():
        # Preprocess
        x_t = preprocess(x_t).unsqueeze(0)      # [1, 3, 224, 224]
        x_prev = preprocess(x_prev).unsqueeze(0)  # [1, 3, 224, 224]
        a_prev = torch.tensor(a_prev).unsqueeze(0)  # [1, d]
        
        # Forward pass
        score = model(x_t, x_prev, a_prev).item()
        
        # Detection decision
        is_attack = score < threshold
        
    return is_attack, score
```

### 6.2 Integration with Robot Control

```python
class VLAWithCTCN:
    def __init__(self, vla_model, ctcn_model, threshold):
        self.vla = vla_model
        self.ctcn = ctcn_model
        self.threshold = threshold
        self.x_prev = None
        self.a_prev = None
        self.t = 0
    
    def step(self, x_t, instruction):
        """
        Execute one control step with CTCN protection.
        
        Returns:
            action: Action to execute (or safe action if attack detected)
            is_attack: Whether attack was detected
            score: CTCN consistency score
        """
        is_attack = False
        score = 1.0
        
        # Run CTCN detection (skip first frame)
        if self.t > 0:
            is_attack, score = ctcn_detect(
                self.ctcn, x_t, self.x_prev, self.a_prev, self.threshold
            )
            
            if is_attack:
                # Safety response
                action = self.get_safe_action()
                self.log_attack(x_t, score)
                return action, is_attack, score
        
        # Get VLA action
        action = self.vla(x_t, instruction)
        
        # Store for next iteration
        self.x_prev = x_t
        self.a_prev = action
        self.t += 1
        
        return action, is_attack, score
    
    def get_safe_action(self):
        """Return a safe action (e.g., stop, hold position)."""
        return np.zeros(self.action_dim)  # Zero action = hold
```

### 6.3 Handling Edge Cases

**First Frame (t = 0)**:
- No previous frame available → Skip CTCN detection
- Vulnerability: Attacker could target first frame
- Mitigation: Use TCV on first frame (doesn't need temporal context)

**Frame Drop / Temporal Gap**:
- If frames are dropped, the transition may appear inconsistent
- Mitigation: Track frame timestamps; if gap > expected, skip detection or use looser threshold

**Action Execution Delay**:
- Commanded action vs. executed action may differ
- Always use motor encoder feedback for a_prev, not commanded action

**Camera Failure**:
- If x_t is corrupted (black frame, static), CTCN will flag it
- This is correct behavior (anomaly detection)

### 6.4 Response Strategies

| Score Range | Interpretation | Response |
|-------------|----------------|----------|
| s ≥ τ | Normal | Continue operation |
| τ - σ ≤ s < τ | Suspicious | Log warning, continue with caution |
| s < τ - σ | High confidence attack | Stop, alert operator |
| s < τ - 2σ | Very high confidence | Emergency stop |

---

## 7. Complementarity Analysis

### 7.1 Three-Level Defense Framework

CTCN complements TCD and TCV to form a multi-level defense:

| Level | Defense | Signal | Mechanism |
|-------|---------|--------|-----------|
| Pixel-Temporal | TCD | Optical flow consistency | Pre-trained RAFT |
| Pixel-Spatial | TCV | Transform consistency | Input perturbation |
| Feature-Temporal | CTCN | Learned consistency | Trained encoder |

### 7.2 Signal Relationship

**Claim (Revised)**: TCD, TCV, and CTCN provide **partially independent** detection signals that offer **complementary coverage**.

**Analysis**:

The three signals are computed from different mechanisms:
- **TCD**: Pixel-level optical flow prediction error
- **TCV**: VLA output variance under input transforms
- **CTCN**: Learned feature consistency score

**Why They Are NOT Fully Independent**:
- All three operate on the same input x_t
- Large perturbations will likely trigger all three
- Subtle perturbations may evade all three

**Why They May Be Complementary**:
- TCD focuses on pixel motion patterns
- TCV focuses on VLA output stability
- CTCN focuses on learned semantic transitions
- An attack optimized to evade one may not evade others

**Empirical Validation Required**: 
- Compute correlation between TCD, TCV, CTCN scores on attack samples
- If Pearson ρ < 0.5, signals provide meaningful complementary information
- Create Venn diagram showing attacks caught by each vs. combination

### 7.3 Combined Detection

**Fusion Strategy**: Any-positive (OR) detection

$$\text{Detect}_{combined} = \text{Detect}_{TCD} \lor \text{Detect}_{TCV} \lor \text{Detect}_{CTCN}$$

**False Positive Rate** (assuming some correlation):

For non-independent detectors, the combined FP rate is bounded by:
$$\max(P(FP_i)) \leq P(FP_{combined}) \leq \sum_i P(FP_i)$$

With individual FP rates of 2% each: Combined FP rate ∈ [2%, 6%]

**Detection Rate** (assuming partial independence):

The combined detection rate depends on the correlation structure. Let D_i be detection rate for defense i, and ρ_ij be the correlation between defenses i and j.

$$P(\text{Detect}_{combined}) \geq \max(D_i)$$
$$P(\text{Detect}_{combined}) \leq 1 - \prod_i(1 - D_i)$$ (if independent)

If each defense detects 70% and they are:
- Fully correlated: Combined = 70%
- Independent: Combined = 97.3%
- Partially correlated (realistic): Combined ≈ 85-95%

### 7.4 Hypothesized Attack Coverage

> **Important**: This table represents hypotheses to be validated experimentally, not established results.

| Attack Type | TCD | TCV | CTCN | Rationale |
|-------------|-----|-----|------|-----------|
| Single-frame PGD | ✓? | ✓? | ✓? | Disrupts all consistency measures |
| Temporally-smooth perturbation | ?   | ✓? | ?   | May evade flow-based detection |
| Transform-robust perturbation (EOT) | ✓? | ✗ | ✓? | Explicitly evades TCV |
| Small ε attack | ?   | ?   | ?   | May evade all if perturbation too small |
| Targeted semantic attack | ?   | ?   | ?   | Unknown, needs investigation |

Legend: ✓? = Hypothesized detected, ✗ = Hypothesized evaded, ? = Unknown

### 7.5 Adaptive Attack Considerations

An attacker aware of all three defenses must optimize:

$$\delta^* = \arg\max_{\|\delta\|_\infty < \epsilon} \mathcal{L}_{attack}(VLA(x+\delta))$$
$$\text{s.t. } S_{TCD}(x+\delta, x_{prev}) < \tau_{TCD}$$
$$\text{and } S_{TCV}(x+\delta) < \tau_{TCV}$$
$$\text{and } S_{CTCN}(x+\delta, x_{prev}, a_{prev}) > \tau_{CTCN}$$

This constrained optimization is harder than unconstrained, but:
- With sufficient ε budget, constraints may still be satisfiable
- Gradient-based attacks can incorporate all constraints
- Defense provides security in depth, not perfect security

**Honest Assessment**: A sophisticated adaptive attacker with white-box access to all defenses CAN likely evade them given enough perturbation budget. The defense raises the bar but does not provide guaranteed security.

---

## 8. Theoretical Guarantees and Limitations

### 8.1 What We Can Guarantee

**Guarantee 1: Bounded False Positive Rate (Empirical)**

By setting threshold τ based on the empirical percentile of clean validation scores:
$$\tau = \text{percentile}(S_{clean}, \alpha)$$

The false positive rate on i.i.d. clean test data is ≤ α with high probability (by standard concentration arguments).

**Guarantee 2: VLA Independence**

CTCN operates as a separate module. It does not require:
- Access to VLA internals
- Modification of VLA weights
- Knowledge of VLA architecture
- VLA to be differentiable

This enables deployment with any VLA model, including black-box APIs.

**Guarantee 3: No Gradient Masking**

CTCN is fully differentiable and does not rely on:
- Input quantization
- Randomized smoothing
- Non-differentiable operations

Attacks can compute exact gradients through CTCN, which is actually desirable for honest evaluation of adaptive attacks.

### 8.2 What We Cannot Guarantee

**No Detection Guarantee**:

We cannot guarantee that any specific attack will be detected. Detection depends on:
- Encoder alignment (empirical, not guaranteed)
- Attack magnitude (small attacks may evade)
- Attack sophistication (adaptive attacks may evade)

**No Perfect Security**:

CTCN provides defense in depth, not perfect security. A sufficiently sophisticated attacker with enough perturbation budget and white-box access can likely evade detection.

**No Formal Robustness Bounds**:

Unlike certified defenses (randomized smoothing, interval bound propagation), CTCN provides no formal guarantee like "attacks with ||δ|| < r are always detected."

### 8.3 Known Limitations

**Limitation 1: Encoder Alignment Uncertainty**

CTCN's encoder may not capture exactly what VLA cares about. 

*Impact*: Attacks targeting VLA-specific features might not be detected.

*Mitigation*: Initialize CTCN encoder from VLA encoder if available; validate detection empirically.

**Limitation 2: Small Perturbation Evasion**

Very small perturbations causing minimal feature change may evade detection while still affecting VLA behavior.

*Impact*: High-precision attacks with small ε may succeed undetected.

*Mitigation*: Combine with TCV; lower detection threshold (accepting higher FP rate).

**Limitation 3: Training Data Dependency**

CTCN must be trained on data from the target domain.

*Impact*: Performance degrades on out-of-distribution environments.

*Mitigation*: Include diverse training data; fine-tune for new domains.

**Limitation 4: First-Frame Vulnerability**

CTCN cannot protect the first frame (no previous frame available).

*Impact*: Attacker could specifically target first frame.

*Mitigation*: Use TCV on first frame; consider multi-frame initialization.

**Limitation 5: Computational Overhead**

CTCN adds ~40-50ms latency per frame.

*Impact*: May be significant for >20Hz control loops.

*Mitigation*: Run asynchronously; use smaller encoder; batch processing.

**Limitation 6: Adaptive Attack Vulnerability**

An attacker with knowledge of CTCN can include CTCN evasion in their attack objective.

*Impact*: White-box adaptive attacks will have higher success rate.

*Mitigation*: Defense in depth (combine TCD, TCV, CTCN); adversarial training of CTCN.

---

## 9. Implementation Roadmap

### 9.1 Phase 1: Core Implementation (2-3 weeks)

| Task | Validation |
|------|------------|
| Visual Encoder wrapper | Output shape [B, 384], gradient flow |
| Action Encoder | Output shape [B, 384], gradient flow |
| Cross-Attention module | Attention weights sum to 1, output shape |
| Consistency Head | Output in [0, 1], gradient flow |
| Full CTCN forward pass | End-to-end shape test, gradient test |
| Unit tests for all components | All tests pass |

### 9.2 Phase 2: Training Pipeline (1-2 weeks)

| Task | Validation |
|------|------------|
| Data loader with hard negatives | Correct tuple structure, negative sampling |
| Contrastive loss function | Gradient direction test |
| Training loop | Loss decreases, scores separate |
| Checkpointing | Save and load works |
| Logging (W&B or TensorBoard) | Metrics tracked |

### 9.3 Phase 3: Training and Calibration (1-2 weeks)

| Task | Validation |
|------|------------|
| Train on LIBERO data | s_pos > 0.85, s_neg < 0.15 |
| Threshold calibration | FP rate matches target |
| Validation on held-out data | Detection stats computed |

### 9.4 Phase 4: Evaluation (2-3 weeks)

| Task | Validation |
|------|------------|
| Attack implementations | Attacks degrade VLA performance |
| Detection evaluation | Detection rate, FP rate, AUROC |
| Baseline comparison | TCD, TCV evaluated same way |
| Ablation studies | Each component contributes |

### 9.5 Total Timeline

| Phase | Duration | Cumulative |
|-------|----------|------------|
| Core Implementation | 2-3 weeks | 2-3 weeks |
| Training Pipeline | 1-2 weeks | 3-5 weeks |
| Training and Calibration | 1-2 weeks | 4-7 weeks |
| Evaluation | 2-3 weeks | 6-10 weeks |

---

## 10. Validation Criteria

### 10.1 Minimum Viability Criteria

For CTCN to be considered viable:

| Criterion | Threshold | Measurement |
|-----------|-----------|-------------|
| Training convergence | s_pos > 0.85, s_neg < 0.15 | Mean scores after training |
| Detection rate on PGD | > 80% | At 5% FPR, ε=8/255 |
| False positive rate | < 5% | On clean test trajectories |
| Latency | < 100ms | Single sample on A100 |

### 10.2 Strong Results (ECCV-level)

| Criterion | Threshold | Measurement |
|-----------|-----------|-------------|
| Detection rate (standard attacks) | > 90% | Average over PGD, patch |
| Detection rate (adaptive attack) | > 50% | EOT-style adaptive |
| AUROC | > 0.90 | Clean vs. attacked |
| Cross-VLA generalization | > 70% | Train on OpenVLA, test on Octo |
| Combined defense (TCD+TCV+CTCN) | > 95% | At 5% combined FPR |

### 10.3 Ablation Requirements

| Ablation | Expected Result |
|----------|-----------------|
| Remove action encoder | Detection drops by ≥ 10% |
| Replace cross-attention with concat+MLP | Detection drops by ≥ 5% |
| Random encoder (no training) | Detection near random (50%) |
| ImageNet encoder (no fine-tuning) | Detection worse than trained |

### 10.4 Experiments for Paper

**Required**:
1. Main detection results (PGD, patch attacks, multiple ε)
2. ROC curves
3. Comparison with TCD, TCV
4. Ablation study
5. Computational cost

**Strongly Recommended**:
6. Adaptive attack evaluation
7. Cross-VLA generalization
8. Combined defense (TCD+TCV+CTCN)

**Nice to Have**:
9. Real robot demonstration
10. Failure analysis and visualization

---

## Appendix A: Comparison with Related Work

### A.1 Video Anomaly Detection

| Method | Approach | Difference from CTCN |
|--------|----------|---------------------|
| Conv-AE (Hasan, 2016) | Reconstruction error | Not action-conditioned, reconstruction-based |
| Future prediction (Liu, 2018) | Predict future frames | Predicts pixels, not consistency score |
| Memory-augmented (Park, 2020) | Memory bank | Not designed for adversarial, higher latency |

### A.2 Temporal Contrastive Learning

| Method | Approach | Difference from CTCN |
|--------|----------|---------------------|
| VideoMoCo (Pan, 2021) | Video representation | Not for defense, representation learning |
| TCN (Sermanet, 2017) | Time-contrastive | Not action-conditioned |
| TCC (Dwibedi, 2019) | Cycle consistency | No action information |

### A.3 Adversarial Defense

| Method | Approach | Difference from CTCN |
|--------|----------|---------------------|
| Feature Squeezing (Xu, 2018) | Input transform | Not learned, not temporal |
| MagNet (Meng, 2017) | Autoencoder | Reconstruction-based |
| DiffPure (Nie, 2022) | Diffusion | Generic, 500ms+ latency |

### A.4 VLA-Specific Defense

| Method | Approach | Difference from CTCN |
|--------|----------|---------------------|
| EDPA (Wu et al., 2024) | Adversarial training | Requires attack examples, modifies VLA |
| TCD (this work) | Optical flow | Pixel-level, not learned |
| TCV (this work) | Transform consistency | Not temporal, not learned |

---

## Appendix B: Mathematical Derivations

### B.1 Contrastive Loss Gradient

For the loss function:
$$\mathcal{L} = -\log(s^+) - \frac{1}{M}\sum_{j=1}^{M} \log(1 - s^{(j)})$$

Gradients with respect to scores:
$$\frac{\partial \mathcal{L}}{\partial s^+} = -\frac{1}{s^+} < 0 \quad \Rightarrow \quad \text{minimizing } \mathcal{L} \text{ increases } s^+$$

$$\frac{\partial \mathcal{L}}{\partial s^{(j)}} = \frac{1}{M(1 - s^{(j)})} > 0 \quad \Rightarrow \quad \text{minimizing } \mathcal{L} \text{ decreases } s^{(j)}$$

### B.2 Numerical Stability

The loss can produce NaN if s^+ = 0 or s^{(j)} = 1:
$$\log(0) = -\infty, \quad \log(1-1) = -\infty$$

Solution: Clamp scores before taking log:
```python
eps = 1e-8
loss_pos = -torch.log(s_pos.clamp(min=eps))
loss_neg = -torch.log((1 - s_neg).clamp(min=eps))
```

---

## Document Revision History

| Version | Date | Changes |
|---------|------|---------|
| 1.0 | Initial | Initial proposal |
| 2.0 | Current | Addressed validation concerns: reframed Theorem 2.1 as hypothesis, added hard negatives, corrected independence claims, added caveats throughout, improved mathematical notation, added latency caveats |

---

*End of CTCN Research Proposal v2.0*
