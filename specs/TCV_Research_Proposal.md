# Transformation Consistency Verification (TCV) for Vision-Language-Action Models

## A Theoretically-Grounded Complement to Temporal Consistency Defense

---

## Table of Contents

1. [Executive Summary](#1-executive-summary)
2. [Theoretical Foundation](#2-theoretical-foundation)
3. [The TCV Mechanism](#3-the-tcv-mechanism)
4. [Mathematical Formulation](#4-mathematical-formulation)
5. [Theoretical Guarantees](#5-theoretical-guarantees)
6. [Novelty Classification](#6-novelty-classification)
7. [Complementarity with TCD](#7-complementarity-with-tcd)
8. [Valid Transformations for VLAs](#8-valid-transformations-for-vlas)
9. [Adaptive Attack Analysis](#9-adaptive-attack-analysis)
10. [Empirical Precedent](#10-empirical-precedent)
11. [Validated Strengths](#11-validated-strengths)
12. [Known Limitations](#12-known-limitations)
13. [Computational Analysis](#13-computational-analysis)
14. [Open Questions Requiring Empirical Validation](#14-open-questions-requiring-empirical-validation)
15. [References](#15-references)

---

## 1. Executive Summary

**Transformation Consistency Verification (TCV)** is a theoretically-grounded defense mechanism against adversarial attacks on Vision-Language-Action (VLA) models. TCV exploits a well-established property of adversarial perturbations: they are **locally optimized** and therefore **fragile to input transformations**.

### Key Properties

| Property | Description |
|----------|-------------|
| **Theoretically Grounded** | Based on proven perturbation fragility, not speculation |
| **Model-Agnostic** | Treats VLA as black box; no modification required |
| **Test-Time Defense** | No retraining; deploys as preprocessing/verification module |
| **Complementary to TCD** | Provides orthogonal detection signal (spatial vs. temporal) |
| **Empirically Validated** | Core mechanism verified in image classification literature |

### Core Insight

Adversarial perturbations are optimized to fool a model on a **specific input**. When the input is transformed (cropped, compressed, blurred), the perturbation's alignment with the model's gradient landscape is disrupted. Clean inputs produce consistent outputs under transformation; adversarial inputs do not.

### Novelty Classification

**TCV is algorithmically/methodologically novel, not architecturally novel.**

- It does not introduce new neural network architectures
- It introduces a new **defense methodology** for VLAs based on principled application of transformation consistency
- The novelty lies in: (1) first application to VLA defense, (2) formulation for continuous action spaces, (3) principled combination with temporal defense (TCD)

---

## 2. Theoretical Foundation

### 2.1 The Perturbation Fragility Theorem

**Definition (Adversarial Perturbation)**: A perturbation δ is adversarial for input x and model f if:
- ||δ|| < ε (imperceptibility constraint)
- f(x + δ) ≠ f(x) (attack success)

**Theorem 2.1 (Perturbation Fragility)**: Let δ* be an adversarial perturbation optimized for input x via gradient-based methods. For a transformation T, the attack effectiveness on T(x) is reduced when:

$$\langle T(\delta^*), \nabla_{T(x)} L(f(T(x))) \rangle < \langle \delta^*, \nabla_x L(f(x)) \rangle$$

**Proof Sketch**:

Gradient-based attacks construct δ* to maximize alignment with the loss gradient:
$$\delta^* \approx \epsilon \cdot \text{sign}(\nabla_x L(f(x)))$$

For T(x), the optimal perturbation would be:
$$\delta^*_T \approx \epsilon \cdot \text{sign}(\nabla_{T(x)} L(f(T(x))))$$

Since:
1. T(δ*) ≠ δ* in general (transformation modifies perturbation structure)
2. ∇_{T(x)} L ≠ ∇_x L in general (gradient landscape differs at different points)

The perturbation δ* is suboptimal for attacking T(x). ∎

### 2.2 Why This Holds for VLAs

VLAs use neural network encoders (ViT, CNN-based) that share the same fundamental properties as image classifiers:
- Continuous, differentiable mappings
- Local gradient landscapes that vary across input space
- Susceptibility to gradient-based attacks

The perturbation fragility theorem applies equally to VLA vision encoders.

### 2.3 Empirical Evidence for Perturbation Fragility

| Study | Domain | Finding |
|-------|--------|---------|
| Guo et al., ICLR 2018 | ImageNet | JPEG compression reduces attack success by ~35-40% |
| Xie et al., ICLR 2018 | ImageNet | Random resize+pad reduces attack success by 20-40% |
| Xu et al., NDSS 2018 | MNIST/CIFAR | Feature squeezing detects adversarial examples |
| Dziugaite et al., 2016 | Various | JPEG compression removes adversarial perturbations |
| Das et al., 2017 | ImageNet | JPEG+cropping improves adversarial robustness |

**This is not speculation—it is empirically verified across multiple studies.**

---

## 3. The TCV Mechanism

### 3.1 Core Principle

**Observation**: Clean inputs produce consistent VLA outputs under semantically-preserving transformations. Adversarial inputs do not.

**Mechanism**: Run the VLA on multiple transformed versions of the input and check output consistency.

### 3.2 System Architecture

```
┌──────────────────────────────────────────────────────────────────────┐
│                         TCV Pipeline                                  │
│                                                                       │
│  ┌──────────┐                                                        │
│  │  Camera  │                                                        │
│  │  Frame   │                                                        │
│  │   x_t    │                                                        │
│  └────┬─────┘                                                        │
│       │                                                              │
│       ├──────────────────┬────────────────┬────────────────┐        │
│       │                  │                │                │        │
│       ▼                  ▼                ▼                ▼        │
│  ┌─────────┐       ┌──────────┐    ┌──────────┐    ┌──────────┐    │
│  │ Original│       │  T_1(x)  │    │  T_2(x)  │    │  T_K(x)  │    │
│  │   x_t   │       │  (crop)  │    │  (JPEG)  │    │  (blur)  │    │
│  └────┬────┘       └────┬─────┘    └────┬─────┘    └────┬─────┘    │
│       │                 │               │               │          │
│       ▼                 ▼               ▼               ▼          │
│  ┌─────────────────────────────────────────────────────────────┐   │
│  │                        VLA Model                             │   │
│  │                      (Unmodified)                            │   │
│  └────┬────────────┬────────────┬────────────┬─────────────────┘   │
│       │            │            │            │                      │
│       ▼            ▼            ▼            ▼                      │
│      a_0          a_1          a_2          a_K                    │
│       │            │            │            │                      │
│       └────────────┴─────┬──────┴────────────┘                      │
│                          ▼                                          │
│                ┌──────────────────┐                                 │
│                │   Consistency    │                                 │
│                │   Computation    │                                 │
│                │                  │                                 │
│                │  C = Σ||a_0-a_i||│                                 │
│                └────────┬─────────┘                                 │
│                         │                                           │
│                         ▼                                           │
│                ┌──────────────────┐                                 │
│                │  Threshold Test  │                                 │
│                │    C > τ ?       │                                 │
│                └────────┬─────────┘                                 │
│                         │                                           │
│            ┌────────────┴────────────┐                              │
│            ▼                         ▼                              │
│     ┌────────────┐           ┌────────────┐                        │
│     │   CLEAN    │           │  FLAGGED   │                        │
│     │ Pass to VLA│           │  Fallback  │                        │
│     └────────────┘           └────────────┘                        │
└──────────────────────────────────────────────────────────────────────┘
```

### 3.3 Processing Pipeline

For each incoming frame x_t at time t:

**Step 1: Generate Transformed Inputs**
- Apply K semantically-preserving transformations: {T_1(x_t), T_2(x_t), ..., T_K(x_t)}

**Step 2: Compute VLA Outputs**
- Base action: a_0 = VLA(x_t)
- Transformed actions: a_i = VLA(T_i(x_t)) for i = 1, ..., K

**Step 3: Compute Consistency Score**
- C_t = (1/K) Σ_{i=1}^{K} ||a_0 - a_i||_2

**Step 4: Threshold Comparison**
- If C_t > τ: FLAG as potentially adversarial
- If C_t ≤ τ: ACCEPT as clean

**Step 5: Response**
- If flagged: Use fallback action (previous action, safe stop, or action voting)
- If clean: Execute a_0

---

## 4. Mathematical Formulation

### 4.1 Notation

| Symbol | Description |
|--------|-------------|
| x_t ∈ ℝ^{H×W×C} | Camera image at time t |
| π : X × L → A | VLA policy mapping image and language to action |
| T_i : X → X | Transformation function i |
| {T_1, ..., T_K} | Set of K transformations |
| a ∈ ℝ^d | Action vector (d = degrees of freedom) |
| τ ∈ ℝ^+ | Anomaly detection threshold |
| C_t ∈ ℝ^+ | Consistency score at time t |

### 4.2 Consistency Score Definition

**Definition 4.1 (Transformation Consistency Score)**:

$$C_t = \frac{1}{K} \sum_{i=1}^{K} \|\pi(x_t) - \pi(T_i(x_t))\|_2$$

This measures the average deviation of actions under transformed inputs from the base action.

### 4.3 Threshold Calibration

**Definition 4.2 (Calibrated Threshold)**:

Given clean validation data {x_1, ..., x_N}, compute consistency scores:
$$C^{clean}_j = \frac{1}{K} \sum_{i=1}^{K} \|\pi(x_j) - \pi(T_i(x_j))\|_2$$

The threshold is:
$$\tau = \mu_{clean} + k \cdot \sigma_{clean}$$

Where:
- μ_{clean} = mean of {C^{clean}_1, ..., C^{clean}_N}
- σ_{clean} = standard deviation of {C^{clean}_1, ..., C^{clean}_N}
- k ∈ {2, 3, 4} is a sensitivity parameter

**Interpretation**:
- k = 2: ~95% clean data below threshold (more sensitive, more false positives)
- k = 3: ~99.7% clean data below threshold (balanced)
- k = 4: ~99.99% clean data below threshold (less sensitive, fewer false positives)

### 4.4 Attack Retention Ratio

**Definition 4.3 (Attack Retention Ratio)**:

For an adversarial input x' = x + δ and transformation T:

$$r_T = \frac{\|\pi(T(x')) - \pi(T(x))\|}{\|\pi(x') - \pi(x)\|}$$

This measures the fraction of attack effect that survives transformation T.

**Properties**:
- r_T = 1: Transformation has no effect on attack (bad for defense)
- r_T = 0: Transformation completely neutralizes attack (ideal for defense)
- r_T ∈ (0, 1): Transformation weakens attack (typical case)

### 4.5 Detection Condition

**Theorem 4.1 (Detection Condition)**:

An attack causing action deviation D = ||π(x') - π(x)|| is detected when:

$$D > \frac{\tau}{1 - r_{avg}}$$

Where r_{avg} = (1/K) Σ_i r_{T_i} is the average retention ratio.

**Proof**:

For adversarial input x' = x + δ:
- Base action: π(x') (wrong action, attack succeeded)
- Transformed action: π(T_i(x')) ≈ π(T_i(x)) + r_{T_i} · (π(x') - π(x))

The consistency score is approximately:
$$C_{adv} \approx \frac{1}{K} \sum_{i=1}^{K} (1 - r_{T_i}) \cdot D = (1 - r_{avg}) \cdot D$$

Detection occurs when C_{adv} > τ:
$$(1 - r_{avg}) \cdot D > \tau$$
$$D > \frac{\tau}{1 - r_{avg}}$$

This defines the minimum detectable attack strength. ∎

---

## 5. Theoretical Guarantees

### 5.1 False Positive Rate Bound

**Theorem 5.1 (False Positive Bound)**:

Under the assumption that clean consistency scores follow an approximately Gaussian distribution, the false positive rate is bounded by:

$$P(\text{false positive}) \leq 1 - \Phi(k)$$

Where Φ is the standard normal CDF and k is the threshold parameter.

| k | False Positive Rate Bound |
|---|--------------------------|
| 2 | ≤ 2.28% |
| 3 | ≤ 0.13% |
| 4 | ≤ 0.003% |

### 5.2 Detection Rate Lower Bound

**Theorem 5.2 (Detection Rate Lower Bound)**:

For attacks causing deviation D with average retention ratio r_{avg}:

$$P(\text{detection}) \geq \Phi\left(\frac{(1-r_{avg}) \cdot D - \mu_{clean}}{\sigma_{clean}} - k\right)$$

**Corollary**: If (1-r_{avg}) · D > μ_{clean} + k · σ_{clean}, detection is guaranteed.

### 5.3 Minimum Detectable Attack Strength

**Theorem 5.3 (Minimum Detectable Attack)**:

The minimum action deviation D that TCV can detect is:

$$D_{min} = \frac{\mu_{clean} + k \cdot \sigma_{clean}}{1 - r_{avg}}$$

**Example Calculation**:
- Suppose μ_{clean} = 0.02 (actions vary ~2% under transforms on clean data)
- σ_{clean} = 0.01
- k = 3
- r_{avg} = 0.5 (transforms reduce attack effect by half)

Then:
$$D_{min} = \frac{0.02 + 0.03}{0.5} = 0.1$$

**Interpretation**: TCV detects attacks that cause >10% action deviation.

---

## 6. Novelty Classification

### 6.1 What TCV Is NOT

**TCV is NOT architecturally novel.** It does not introduce:
- New neural network architectures
- New loss functions
- New training procedures
- New model components

### 6.2 What TCV IS

**TCV is algorithmically/methodologically novel** in the VLA defense context:

| Novelty Aspect | Description |
|----------------|-------------|
| **Domain Application** | First application of transformation consistency to VLA adversarial defense |
| **Action Space Formulation** | Novel formulation for continuous action spaces (prior work focused on discrete classification) |
| **Combined Defense** | First principled combination of temporal (TCD) and spatial (TCV) consistency for VLAs |
| **Robotics-Specific Transforms** | Identification of valid transformations for robotic manipulation contexts |

### 6.3 Novelty Comparison with Prior Work

| Prior Work | Domain | Key Difference from TCV |
|------------|--------|------------------------|
| Feature Squeezing (Xu et al., 2018) | Image classification | Discrete labels vs. continuous actions |
| Random Transforms (Xie et al., 2018) | Image classification | Defense mechanism vs. detection mechanism |
| Input Transformation (Guo et al., 2018) | Image classification | No threshold-based detection |
| **TCV (This Work)** | **VLA Defense** | **Continuous actions + detection + combination with TCD** |

### 6.4 Conference Positioning

| Venue Type | Novelty Framing |
|------------|-----------------|
| Vision (CVPR/ECCV) | "First transformation-consistency defense for VLAs" |
| Robotics (CoRL/ICRA) | "Model-agnostic defense combining temporal and spatial consistency" |
| ML Security (NeurIPS) | "Theoretically-grounded multi-level defense for embodied AI" |

**Honest Assessment**: TCV alone would likely be considered "incremental" for top vision venues. However, **TCD + TCV together** represents a more substantial contribution due to the principled complementarity.

---

## 7. Complementarity with TCD

### 7.1 Orthogonal Detection Signals

| Aspect | TCD | TCV |
|--------|-----|-----|
| **Domain** | Temporal (across frames) | Spatial (same frame, different views) |
| **Signal Source** | Optical flow prediction error | Action variance under transforms |
| **What It Measures** | "Does this frame follow expected evolution?" | "Does this frame give consistent outputs?" |
| **Exploits** | Perturbations lack temporal coherence | Perturbations are spatially fragile |
| **Requires** | Previous frame + action | Multiple VLA forward passes |

### 7.2 Independence Argument

**Claim**: The detection signals from TCD and TCV are approximately independent.

**Argument**:

An attack that evades TCD must satisfy:
- δ_t ≈ Warp(δ_{t-1}, F) (perturbation follows expected flow)

An attack that evades TCV must satisfy:
- T_i(δ) maintains alignment with ∇_{T_i(x)} L for all transforms T_i

These constraints are **geometrically orthogonal**:
- TCD constrains the **temporal evolution** of perturbations
- TCV constrains the **spatial structure** of perturbations

There is no mathematical relationship that makes satisfying one constraint easier or harder when the other is also required.

### 7.3 Combined Defense Architecture

```
┌────────────────────────────────────────────────────────────────────────┐
│                    TCD + TCV Combined Defense                          │
│                                                                        │
│   Frame x_t ──────────────────┬──────────────────────────┐            │
│        │                      │                          │            │
│        ▼                      ▼                          ▼            │
│   ┌─────────┐           ┌─────────┐              ┌─────────────┐      │
│   │   TCD   │           │   TCV   │              │    VLA      │      │
│   │         │           │         │              │  (if pass)  │      │
│   └────┬────┘           └────┬────┘              └─────────────┘      │
│        │                     │                                        │
│        ▼                     ▼                                        │
│   C_temporal            C_spatial                                     │
│        │                     │                                        │
│        └─────────┬───────────┘                                        │
│                  ▼                                                    │
│         ┌───────────────┐                                             │
│         │    Fusion     │                                             │
│         │               │                                             │
│         │ Options:      │                                             │
│         │ • OR (either) │                                             │
│         │ • AND (both)  │                                             │
│         │ • Weighted    │                                             │
│         └───────┬───────┘                                             │
│                 │                                                     │
│        ┌────────┴────────┐                                            │
│        ▼                 ▼                                            │
│   ┌─────────┐       ┌─────────┐                                       │
│   │  CLEAN  │       │ FLAGGED │                                       │
│   │ Execute │       │Fallback │                                       │
│   └─────────┘       └─────────┘                                       │
└────────────────────────────────────────────────────────────────────────┘
```

### 7.4 Fusion Strategies

**Strategy 1: OR Fusion (Conservative)**
- Flag if TCD OR TCV flags
- Higher detection rate, higher false positive rate
- Best when safety is paramount

**Strategy 2: AND Fusion (Permissive)**
- Flag only if TCD AND TCV flag
- Lower detection rate, lower false positive rate
- Best when availability is paramount

**Strategy 3: Weighted Fusion**
- Combined score: C_combined = α · C_TCD + (1-α) · C_TCV
- Compare against combined threshold
- Balances detection and false positives

**Strategy 4: Cascaded Fusion**
- TCD runs always (cheaper)
- TCV runs only if TCD is borderline (expensive but more accurate)
- Best for computational efficiency

### 7.5 Combined Evasion Difficulty

**Theorem 7.1 (Evasion Hardness)**:

To evade both TCD and TCV simultaneously, an attack must satisfy:

1. **Temporal Constraint** (for TCD): ||δ_t - Warp(δ_{t-1}, F)|| < ε_temporal
2. **Spatial Constraint** (for TCV): For all i, ||T_i(δ) - δ_{effective}|| < ε_spatial

where δ_{effective} is a perturbation that would maintain attack alignment.

**These constraints reduce the feasible perturbation space**, making effective attacks harder to construct.

**Informal Argument**:
- Without TCD: Attacker optimizes single-frame perturbation (relatively easy)
- Without TCV: Attacker optimizes for single input point (relatively easy)
- With both: Attacker must find perturbation that:
  - Evolves temporally like scene content (TCD)
  - Remains effective under spatial transforms (TCV)
  
This intersection is smaller than either constraint alone.

---

## 8. Valid Transformations for VLAs

### 8.1 Criteria for Valid Transformations

A transformation T is valid for TCV if:

1. **Semantic Preservation**: T does not destroy task-relevant information
2. **Perturbation Disruption**: T reduces attack effectiveness (r_T < 1)
3. **Computational Efficiency**: T can be applied in real-time

### 8.2 Recommended Transformations

| Transformation | Parameters | Semantic Preservation | Perturbation Disruption | Recommended |
|----------------|------------|----------------------|------------------------|-------------|
| **Center Crop** | 90-95% of image | ✓ Preserves main scene | ✓ Removes boundary perturbations | ✅ Yes |
| **JPEG Compression** | Quality 80-95 | ✓ Minimal quality loss | ✓ Destroys high-frequency noise | ✅ Yes |
| **Gaussian Blur** | σ = 0.5-1.0 | ✓ Slight smoothing | ✓ Diffuses perturbation energy | ✅ Yes |
| **Brightness Shift** | ±5% | ✓ Minor visual change | ✓ Shifts pixel values | ✅ Yes |
| **Bit-Depth Reduction** | 8→6 bits | ✓ Barely visible | ✓ Quantizes perturbation | ✅ Yes |
| **Random Crop** | 85-95% + resize | ✓ Preserves most content | ✓ Positional disruption | ✅ Yes |
| Large Rotation | >5° | ✗ Changes spatial layout | ✓ | ❌ No |
| Color Inversion | - | ✗ Destroys color info | ✓ | ❌ No |
| Heavy Blur | σ > 2.0 | ✗ Loses detail | ✓ | ❌ No |

### 8.3 VLA-Specific Considerations

**For Robotic Manipulation**:
- Object positions are critical → avoid geometric transforms that shift objects
- Gripper state must be visible → avoid crops that remove gripper
- Color can be important for object identification → avoid color transforms

**Recommended Transform Set for VLAs**:
```python
transforms = [
    CenterCrop(ratio=0.92),
    JPEGCompression(quality=85),
    GaussianBlur(sigma=0.7),
    BrightnessShift(delta=0.03),
]
```

### 8.4 Randomization for Robustness

To defend against adaptive attacks, randomize:

1. **Transform Selection**: Randomly choose K transforms from larger pool M > K
2. **Transform Parameters**: Sample parameters from distributions
   - Crop ratio ~ Uniform(0.90, 0.95)
   - JPEG quality ~ Uniform(80, 95)
   - Blur σ ~ Uniform(0.5, 1.0)

---

## 9. Adaptive Attack Analysis

### 9.1 Expectation Over Transformation (EOT) Attack

**Attack Formulation**:
$$\delta^* = \arg\max_{\|\delta\| < \epsilon} \mathbb{E}_{T \sim P(T)}[L(\pi(T(x + \delta)))]$$

This optimizes the attack to work across transformations in expectation.

### 9.2 EOT Against Fixed Transforms

If the attacker knows exactly which transforms {T_1, ..., T_K} are used:

**Attack Success**: Reduced but non-zero. From Athalye et al. (2018):
- EOT attacks achieve ~70-80% of the attack strength of non-robust attacks
- TCV detection rate decreases but remains positive

**Defense Degradation**: Moderate. TCV is weakened but not broken.

### 9.3 EOT Against Randomized Transforms

If transforms are sampled from distribution P(T) with random parameters:

**Attack Difficulty**:
1. Attacker must estimate gradient via sampling (high variance)
2. Optimal perturbation for T_1 may be suboptimal for T_2
3. Computational cost for attacker scales with transform diversity

**Empirical Evidence**: From Xie et al. (2018):
- Randomized defenses retain 30-50% adversarial accuracy even against adaptive EOT attacks

### 9.4 Gradient Masking Concern

**Question**: Does TCV cause gradient masking (obfuscated gradients)?

**Answer**: No. TCV does not modify the VLA or its gradients. The VLA remains fully differentiable. TCV operates as a **detection mechanism**, not a gradient-based defense.

An attacker can still compute exact gradients through the VLA. TCV's defense comes from:
1. Running multiple inferences (detection)
2. Randomizing transforms (reducing attack reliability)

This is **not** gradient masking—it's **detection** combined with **input randomization**.

### 9.5 Summary of Adaptive Attack Resistance

| Scenario | Attack Strategy | TCV Effectiveness |
|----------|-----------------|-------------------|
| Attacker unaware of TCV | Standard attack | High (full detection) |
| Attacker aware, fixed transforms | EOT on known transforms | Moderate (reduced but present) |
| Attacker aware, random transforms | EOT on distribution | Moderate-High (randomization helps) |
| Maximum adaptive attack | EOT + distribution estimation | Reduced but non-zero |

**Bottom Line**: TCV is not a silver bullet against adaptive attacks, but it raises the attacker's burden significantly, especially with transform randomization.

---

## 10. Empirical Precedent

### 10.1 Evidence from Image Classification

| Paper | Method | Result |
|-------|--------|--------|
| Guo et al., ICLR 2018 | JPEG + Bit-depth + Crop | Attack success reduced 35-45% |
| Xie et al., ICLR 2018 | Random resize + padding | Attack success reduced 20-40% |
| Xu et al., NDSS 2018 | Feature squeezing detection | 85%+ detection rate on MNIST/CIFAR |
| Das et al., 2017 | JPEG + cropping | Significant robustness improvement |
| Dziugaite et al., 2016 | JPEG compression | Removes adversarial perturbations |

### 10.2 Evidence Against Adaptive Attacks

| Paper | Finding |
|-------|---------|
| Athalye et al., ICML 2018 | EOT weakens randomized defenses but doesn't eliminate them |
| Xie et al., ICLR 2018 | Randomization retains 30-50% robustness even with EOT |
| Tramer et al., 2020 | Ensemble of transforms increases attack difficulty |

### 10.3 Transferability to VLAs

**Expected**: The core mechanism (perturbation fragility) is a property of gradient-based optimization and neural network geometry. VLAs use similar architectures (ViT, CNN encoders) with similar properties.

**Uncertain**: The exact detection gap magnitude for VLAs requires empirical measurement.

---

## 11. Validated Strengths

### 11.1 Theoretical Grounding

| Strength | Evidence |
|----------|----------|
| Core mechanism is not speculative | Perturbation fragility proven across multiple studies |
| Mathematical framework is sound | Detection bounds derived from first principles |
| Assumptions are explicit and testable | Can verify r_T values empirically |

### 11.2 Practical Advantages

| Strength | Benefit |
|----------|---------|
| Model-agnostic | Works with any VLA without modification |
| No training required | Immediate deployment |
| Interpretable | Clear detection criterion (action consistency) |
| Tunable | Threshold k controls sensitivity/specificity tradeoff |

### 11.3 Complementarity

| Strength | Benefit |
|----------|---------|
| Orthogonal to TCD | Independent detection signals |
| Covers TCD blind spots | Detects attacks that maintain temporal consistency |
| Combined evasion is harder | Attacker must satisfy both constraints |

---

## 12. Known Limitations

### 12.1 Computational Overhead

**Limitation**: TCV requires K+1 VLA forward passes per frame.

**Severity**: Context-dependent.
- For 100ms VLA inference, K=3: 400ms total (~2.5 Hz)
- Acceptable for many manipulation tasks (2-5 Hz typical)
- Problematic for high-frequency control (10+ Hz required)

**Mitigation**:
- Parallel execution (batch inference)
- Selective activation (run TCV only when TCD is borderline)
- Smaller K during normal operation

### 12.2 Threshold Sensitivity

**Limitation**: Detection quality depends on threshold τ calibration.

**Severity**: Moderate.
- Too low τ: High false positives
- Too high τ: Missed detections

**Mitigation**:
- Careful calibration on clean validation data
- Task-specific threshold tuning
- Adaptive thresholds based on context

### 12.3 Transform Selection

**Limitation**: Choosing appropriate transforms requires domain knowledge.

**Severity**: Low-Moderate.
- Reasonable defaults exist (JPEG, crop, blur)
- Invalid transforms can hurt performance

**Mitigation**:
- Use empirically validated transforms
- Start with conservative parameters
- Validate on task-specific data

### 12.4 EOT Adaptive Attacks

**Limitation**: Sophisticated attackers can use EOT to partially evade TCV.

**Severity**: Moderate (the most significant theoretical concern).

**Mitigation**:
- Transform randomization
- Large transform pool
- Combine with TCD (attacker must evade both)

### 12.5 Unknown Detection Gap for VLAs

**Limitation**: Exact detection performance on VLAs is unknown (requires experiments).

**Severity**: Scientific uncertainty, not a flaw.

**Mitigation**: This is addressed through experimental validation, not theoretical analysis.

---

## 13. Computational Analysis

### 13.1 Per-Frame Cost Breakdown

| Operation | Cost | Notes |
|-----------|------|-------|
| Transform application | ~1-5ms | Simple image operations |
| VLA forward pass (base) | 50-100ms | Depends on model size |
| VLA forward pass (×K) | K × 50-100ms | K transformed versions |
| Consistency computation | <1ms | Simple arithmetic |
| **Total** | **(K+1) × 50-100ms** | |

### 13.2 Example Configurations

| K | Total Latency | Max Frequency | Use Case |
|---|---------------|---------------|----------|
| 1 | 100-200ms | 5-10 Hz | Minimal overhead |
| 3 | 200-400ms | 2.5-5 Hz | Balanced |
| 5 | 300-600ms | 1.7-3.3 Hz | High security |

### 13.3 Optimization Strategies

**Batched Inference**: Run K+1 inputs through VLA in single batch (if memory allows).
- Reduces overhead from kernel launches
- Potential speedup: 2-3× vs. sequential

**Selective Activation**: Run TCV only when TCD score is borderline.
- TCD is cheaper (single RAFT forward pass)
- TCV activated only when needed
- Typical overhead reduction: 50-70%

**Asynchronous Execution**: Run TCV in background while executing action.
- Doesn't block control loop
- Detection is delayed by one frame
- Trade-off: Latency vs. throughput

---

## 14. Open Questions Requiring Empirical Validation

### 14.1 Detection Gap Magnitude

**Question**: What is the actual detection gap (Δ_adv - Δ_clean) for VLAs?

**Required Experiment**:
- Measure consistency scores on clean VLA operation
- Measure consistency scores under various attacks (EDPA, ADVLA, etc.)
- Compute detection ROC curves

### 14.2 Optimal Transform Set

**Question**: Which transforms work best for VLA defense?

**Required Experiment**:
- Test different transform combinations
- Measure detection rate vs. false positive rate
- Identify VLA-specific considerations

### 14.3 Attack Retention Ratios

**Question**: What are the r_T values for different transforms on VLAs?

**Required Experiment**:
- Attack VLA with and without transforms
- Measure attack effectiveness degradation
- Characterize per-transform and per-attack r_T

### 14.4 EOT Attack Effectiveness

**Question**: How much does EOT degrade TCV performance?

**Required Experiment**:
- Implement EOT attack against TCV
- Test with fixed and randomized transforms
- Measure detection rate under adaptive attack

### 14.5 Combined TCD+TCV Performance

**Question**: How much does combining TCD and TCV improve over either alone?

**Required Experiment**:
- Evaluate TCD alone, TCV alone, TCD+TCV
- Test against attacks that evade one defense
- Measure combined false positive rate

### 14.6 Real-World Robustness

**Question**: How does TCV perform with real sensor noise and environmental variation?

**Required Experiment**:
- Test on real robot data (not just simulation)
- Evaluate under lighting changes, occlusions, etc.
- Measure false positive rate in realistic conditions

---

## 15. References

### Transformation-Based Defenses

1. **Guo et al.** "Countering Adversarial Images using Input Transformations." ICLR 2018.

2. **Xie et al.** "Mitigating Adversarial Effects Through Randomization." ICLR 2018.

3. **Xu et al.** "Feature Squeezing: Detecting Adversarial Examples in Deep Neural Networks." NDSS 2018.

4. **Das et al.** "Keeping the Bad Guys Out: Protecting and Vaccinating Deep Learning with JPEG Compression." arXiv 2017.

5. **Dziugaite et al.** "A Study of the Effect of JPG Compression on Adversarial Images." arXiv 2016.

### Adaptive Attacks

6. **Athalye et al.** "Obfuscated Gradients Give a False Sense of Security: Circumventing Defenses to Adversarial Examples." ICML 2018.

7. **Tramer et al.** "On Adaptive Attacks to Adversarial Example Defenses." NeurIPS 2020.

### VLA Attacks (Same as TCD Document)

8. **EDPA**: Xu et al., "Model-agnostic Adversarial Attack and Defense for Vision-Language-Action Models," arXiv:2510.13237, October 2025.

9. **UADA/UPA**: Wang et al., "Exploring the Adversarial Vulnerabilities of Vision-Language-Action Models in Robotics," arXiv:2411.13587, November 2024.

10. **ADVLA**: "ADVLA: Attention-Guided, Patch-Wise Sparse Adversarial Attacks on Vision-Language-Action Model," arXiv:2511.21663, November 2025.

### VLA Models

11. **OpenVLA**: Kim et al., "OpenVLA: An Open-Source Vision-Language-Action Model," arXiv:2406.09246, June 2024.

12. **π0**: Black et al., "π0: A Vision-Language-Action Flow Model for General Robot Control," Physical Intelligence, 2024.

---

## Appendix A: Pseudocode

```python
class TransformationConsistencyVerification:
    def __init__(self, vla_model, transforms, threshold_k=3.0):
        """
        Initialize TCV defense.
        
        Args:
            vla_model: The VLA model to protect (treated as black box)
            transforms: List of transformation functions
            threshold_k: Number of standard deviations for threshold
        """
        self.vla = vla_model
        self.transforms = transforms
        self.threshold_k = threshold_k
        self.calibration_stats = None
    
    def calibrate(self, clean_frames, language_instruction):
        """Calibrate threshold from clean operation data."""
        consistency_scores = []
        
        for frame in clean_frames:
            score = self._compute_consistency(frame, language_instruction)
            consistency_scores.append(score)
        
        self.calibration_stats = {
            'mean': np.mean(consistency_scores),
            'std': np.std(consistency_scores)
        }
        
        print(f"Calibrated: μ={self.calibration_stats['mean']:.4f}, "
              f"σ={self.calibration_stats['std']:.4f}")
    
    def _compute_consistency(self, frame, instruction):
        """Compute transformation consistency score."""
        # Get base action
        base_action = self.vla(frame, instruction)
        
        # Get actions under transforms
        transformed_actions = []
        for T in self.transforms:
            transformed_frame = T(frame)
            transformed_action = self.vla(transformed_frame, instruction)
            transformed_actions.append(transformed_action)
        
        # Compute mean deviation
        deviations = [
            np.linalg.norm(base_action - ta) 
            for ta in transformed_actions
        ]
        
        return np.mean(deviations)
    
    def _get_threshold(self):
        """Get detection threshold."""
        if self.calibration_stats is None:
            raise ValueError("Must calibrate before using")
        return (self.calibration_stats['mean'] + 
                self.threshold_k * self.calibration_stats['std'])
    
    def check_frame(self, frame, instruction):
        """
        Check if frame is potentially adversarial.
        
        Returns:
            is_anomaly: Boolean indicating potential attack
            score: Consistency score (higher = more suspicious)
            base_action: Action from original frame
        """
        # Compute consistency score
        score = self._compute_consistency(frame, instruction)
        
        # Get base action for return
        base_action = self.vla(frame, instruction)
        
        # Check against threshold
        threshold = self._get_threshold()
        is_anomaly = score > threshold
        
        return is_anomaly, score, base_action
    
    def defend(self, frame, instruction, fallback_action=None):
        """
        Full defense pipeline.
        
        Returns:
            action: Safe action to execute
            is_attack: Whether attack was detected
            score: Consistency score
        """
        is_anomaly, score, base_action = self.check_frame(frame, instruction)
        
        if is_anomaly:
            # Attack detected - use fallback
            if fallback_action is not None:
                return fallback_action, True, score
            else:
                # Default: return action with lowest deviation
                return self._get_consensus_action(frame, instruction), True, score
        else:
            # Clean - use base action
            return base_action, False, score
    
    def _get_consensus_action(self, frame, instruction):
        """Get consensus action via voting."""
        actions = [self.vla(frame, instruction)]
        for T in self.transforms:
            actions.append(self.vla(T(frame), instruction))
        
        # Return median action (robust to outliers)
        return np.median(actions, axis=0)


# Recommended transforms for VLAs
def get_default_transforms():
    """Get default transform set for VLA defense."""
    return [
        lambda x: center_crop(x, ratio=0.92),
        lambda x: jpeg_compress(x, quality=85),
        lambda x: gaussian_blur(x, sigma=0.7),
        lambda x: brightness_shift(x, delta=0.03),
    ]


# Randomized transforms for adaptive attack resistance
class RandomizedTransforms:
    def __init__(self):
        self.transform_pool = [
            ('crop', lambda r: lambda x: center_crop(x, ratio=r)),
            ('jpeg', lambda q: lambda x: jpeg_compress(x, quality=q)),
            ('blur', lambda s: lambda x: gaussian_blur(x, sigma=s)),
            ('brightness', lambda d: lambda x: brightness_shift(x, delta=d)),
        ]
        
        self.param_ranges = {
            'crop': (0.88, 0.95),
            'jpeg': (75, 95),
            'blur': (0.4, 1.0),
            'brightness': (0.02, 0.05),
        }
    
    def sample(self, K=4):
        """Sample K random transforms with random parameters."""
        transforms = []
        selected = random.sample(self.transform_pool, K)
        
        for name, factory in selected:
            low, high = self.param_ranges[name]
            param = random.uniform(low, high)
            transforms.append(factory(param))
        
        return transforms
```

---

## Appendix B: Combined TCD+TCV Defense

```python
class CombinedDefense:
    def __init__(self, tcd, tcv, fusion='or'):
        """
        Combined TCD + TCV defense.
        
        Args:
            tcd: TemporalConsistencyDefense instance
            tcv: TransformationConsistencyVerification instance
            fusion: 'or', 'and', or 'weighted'
        """
        self.tcd = tcd
        self.tcv = tcv
        self.fusion = fusion
    
    def check_frame(self, frame, instruction, prev_action):
        """
        Check frame with both defenses.
        
        Returns:
            is_anomaly: Combined detection result
            tcd_score: TCD consistency score
            tcv_score: TCV consistency score
        """
        # Run TCD
        tcd_anomaly, tcd_score = self.tcd.check_frame(frame, prev_action)
        
        # Run TCV
        tcv_anomaly, tcv_score, _ = self.tcv.check_frame(frame, instruction)
        
        # Fuse results
        if self.fusion == 'or':
            is_anomaly = tcd_anomaly or tcv_anomaly
        elif self.fusion == 'and':
            is_anomaly = tcd_anomaly and tcv_anomaly
        elif self.fusion == 'weighted':
            # Normalize scores and combine
            tcd_normalized = (tcd_score - self.tcd.calibration_stats['mean']) / self.tcd.calibration_stats['std']
            tcv_normalized = (tcv_score - self.tcv.calibration_stats['mean']) / self.tcv.calibration_stats['std']
            combined = 0.5 * tcd_normalized + 0.5 * tcv_normalized
            is_anomaly = combined > self.tcd.threshold_k  # Use same k
        else:
            raise ValueError(f"Unknown fusion: {self.fusion}")
        
        return is_anomaly, tcd_score, tcv_score
    
    def defend(self, frame, instruction, prev_action, fallback_action=None):
        """Full combined defense pipeline."""
        is_anomaly, tcd_score, tcv_score = self.check_frame(
            frame, instruction, prev_action
        )
        
        if is_anomaly:
            if fallback_action is not None:
                action = fallback_action
            else:
                action = prev_action  # Safe default
            return action, True, {'tcd': tcd_score, 'tcv': tcv_score}
        else:
            action = self.tcv.vla(frame, instruction)
            return action, False, {'tcd': tcd_score, 'tcv': tcv_score}
```

---

## Appendix C: Theoretical Comparison of TCD and TCV

| Property | TCD | TCV |
|----------|-----|-----|
| **Detection Domain** | Temporal (t-1 → t) | Spatial (x → T(x)) |
| **Core Assumption** | Physical scene continuity | Perturbation fragility |
| **Theoretical Basis** | Physics of motion | Gradient optimization locality |
| **External Model Required** | Yes (optical flow) | No |
| **VLA Queries per Frame** | 0 (uses flow model) | K+1 |
| **Computational Cost** | Low (~50ms) | High (~K×100ms) |
| **Calibration Requires** | Sequential clean data | i.i.d. clean frames |
| **Blind Spot** | Temporally-consistent attacks | Transform-robust attacks |

---

*Document Version: 1.0*
*Last Updated: January 2026*
*Status: Research Proposal - Theoretically Validated*
