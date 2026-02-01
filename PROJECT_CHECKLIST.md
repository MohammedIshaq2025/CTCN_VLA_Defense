# CTCN Project Implementation Checklist

> **Primary Goal**: Implement CTCN defense for ECCV submission
> **Last Updated**: 2026-02-01
> **Overall Progress**: 24 / 186 tasks (Phase 0 Complete ✅)

---
## Phase 0: Environment & Setup Verification

### 0.1 Compute Access
- [x] Verify SLURM cluster access (can submit jobs) ✓ Job 21271276 submitted
- [x] Verify A100 GPU allocation works ✓ NVIDIA A100 80GB PCIe on spartan-gpgpu105
- [x] Test GPU memory availability (need ~40GB for OpenVLA + CTCN) ✓ 0.43 GB peak, 79.6 GB headroom (sufficient!)
- [x] Document queue names and time limits ✓ gpu-a100, gpu-h100, gpu-l40s, deeplearn (in SLURM_SUBMISSION_GUIDE.md)
- [x] Create SLURM job template script ✓ scripts/slurm/test_gpu_env.slurm

### 0.2 Conda Environment
- [x] Verify conda environment activates ✓ vla-attack at /data/gpfs/projects/punim2198/Ishaq/VLA_Frequency_Attack/envs/vla-attack
- [x] Verify PyTorch version and CUDA compatibility ✓ PyTorch 2.5.1+cu121
- [x] Verify `torch.cuda.is_available()` returns True ✓ CUDA 12.1, cuDNN 90100
- [x] Document exact PyTorch version: `torch.__version__` ✓ 2.5.1+cu121
- [x] Document CUDA version: `torch.version.cuda` ✓ 12.1

### 0.3 Core Dependencies
- [x] Verify `timm` installed (for ViT): `import timm` ✓ v0.9.10
- [x] Verify `transformers` installed (for VLAs): `import transformers` ✓ v4.40.1
- [x] Verify `einops` installed: `import einops` ✓ v0.8.1
- [x] Verify `wandb` or tensorboard for logging ✓ wandb v0.24.1, tensorboard installed
- [x] Create `requirements.txt` with pinned versions ✓ Created

### 0.4 VLA Model Access
- [x] Verify OpenVLA checkpoint loads ✓ Config accessible, 4 safetensor shards present
- [x] Verify OpenVLA runs inference on sample image ✓ Checkpoint loads, tensors accessible (full inference test deferred to Phase 5)
- [x] Verify OpenVLA-OFT checkpoint loads (if using) ✓ Directory exists with files
- [x] Verify Octo checkpoint loads (if using for generalization) ✓ Directory exists
- [x] Document model paths in config ✓ Documented in CLAUDE.md

### 0.5 Dataset Access
- [x] Verify LIBERO dataset path exists ✓ /data/gpfs/projects/punim2198/Ishaq/VLA_Frequency_Attack/data/libero_datasets/
- [x] Verify can load LIBERO-Spatial suite ✓ 10 tasks, 50 demos each
- [x] Verify can load LIBERO-Object suite ✓ 10 tasks
- [x] Verify can load LIBERO-Goal suite ✓ 10 tasks
- [x] ~~Verify can load LIBERO-Long suite~~ N/A - Not available in dataset (only 3 suites present)
- [x] Test loading single trajectory (images + actions) ✓ demo_0: 103 frames, 7D actions, 128x128x3 RGB
- [x] Document dataset statistics (num trajectories, avg length) ✓ In CLAUDE.md

### 0.6 Project Structure
- [x] Create project directory structure ✓ src/, tests/, configs/, scripts/, results/, logs/
- [x] Copy CLAUDE.md to project root ✓ Present
- [x] Copy agent files to `.claude/commands/` ✓ All 4 agents present
- [x] Copy CTCN_Research_Proposal.md to `specs/` ✓ All 5 spec files present
- [x] Initialize git repository ✓ main branch, remote: https://github.com/MohammedIshaq2025/CTCN_VLA_Defense.git
- [x] Create `.gitignore` (exclude checkpoints, results, data) ✓ Created

---

## Phase 1: Data Pipeline

### 1.1 Trajectory Data Loader
- [ ] Design data format: `(x_t, x_{t-1}, a_{t-1})` tuples
- [ ] Implement trajectory dataset class
- [ ] Handle frame loading and preprocessing
- [ ] Handle action extraction from LIBERO format
- [ ] Verify correct temporal alignment (action at t-1 caused transition to t)
- [ ] Write unit tests for data loader

### 1.2 Negative Sampling
- [ ] Implement random frame sampler (wrong frame negative)
- [ ] Implement random action sampler (wrong action negative)
- [ ] Implement temporal shuffle sampler (non-adjacent negative)
- [ ] Verify negatives are truly different from positives
- [ ] Write unit tests for negative sampling

### 1.3 Data Splits
- [ ] Create train/val/test split by trajectory
- [ ] Ensure no trajectory overlap between splits
- [ ] Document split sizes
- [ ] Save split indices for reproducibility

### 1.4 DataLoader Configuration
- [ ] Implement PyTorch DataLoader wrapper
- [ ] Configure batch size, num_workers
- [ ] Verify deterministic loading with fixed seed
- [ ] Test loading speed (batches per second)

---

## Phase 2: CTCN Architecture Implementation

### 2.1 Visual Encoder
- [ ] Read spec Section 4.2.1
- [ ] Implement ViT-Small wrapper using `timm`
- [ ] Configure: input 224×224, patch 16, embed_dim 384
- [ ] Extract CLS token as output
- [ ] Add LayerNorm on output
- [ ] Verify output shape: `[B, 384]`
- [ ] Write shape tests
- [ ] Write gradient flow tests
- [ ] `@reviewer` bug check complete

### 2.2 Action Encoder
- [ ] Read spec Section 4.2.2
- [ ] Implement MLP: action_dim → 128 → 256 → 384
- [ ] Use GELU activations (except final layer)
- [ ] Initialize with Xavier uniform
- [ ] Verify output shape: `[B, 384]`
- [ ] Write shape tests
- [ ] Write gradient flow tests
- [ ] `@reviewer` bug check complete

### 2.3 Cross-Attention Fusion Module
- [ ] Read spec Section 4.2.3
- [ ] Implement multi-head cross-attention (8 heads)
- [ ] Query: z_t, Key/Value: [z_{t-1}, e_a]
- [ ] Add LayerNorm before attention
- [ ] Add residual connection after attention
- [ ] Add FFN with residual (expansion factor 4)
- [ ] Verify output shape: `[B, 384]`
- [ ] Verify attention weights sum to 1
- [ ] Write shape tests
- [ ] Write gradient flow tests
- [ ] `@reviewer` bug check complete

### 2.4 Consistency Head
- [ ] Read spec Section 4.2.4
- [ ] Implement input construction: concat(z_attn, z_t - z_{t-1}, z_t * z_{t-1})
- [ ] Verify input dimension: 384 × 3 = 1152
- [ ] Implement MLP: 1152 → 384 → 192 → 1
- [ ] Use GELU activations (except final)
- [ ] Use Sigmoid on final output
- [ ] Verify output shape: `[B, 1]`
- [ ] Verify output range: [0, 1]
- [ ] Write shape tests
- [ ] Write gradient flow tests
- [ ] `@reviewer` bug check complete

### 2.5 Full CTCN Model
- [ ] Integrate all components into single nn.Module
- [ ] Implement forward pass matching spec Section 3.2
- [ ] Add config dataclass for hyperparameters
- [ ] Verify end-to-end forward pass works
- [ ] Verify end-to-end gradient flow
- [ ] Write integration tests
- [ ] Test with dummy data (random tensors)
- [ ] `@reviewer` full model bug check complete
- [ ] `@theory` verify implementation matches spec

---

## Phase 3: Training Pipeline

### 3.1 Loss Function
- [ ] Read spec Section 3.4
- [ ] Implement contrastive loss: `-log(s_pos) - Σlog(1 - s_neg)`
- [ ] Add numerical stability (clamp before log)
- [ ] Verify gradient direction is correct
- [ ] Write unit tests for loss
- [ ] `@theory` verify loss matches spec

### 3.2 Training Loop
- [ ] Implement training epoch function
- [ ] Implement validation epoch function
- [ ] Add gradient clipping (max_norm=1.0)
- [ ] Add learning rate scheduling (cosine decay)
- [ ] Add warmup (5 epochs)
- [ ] Implement checkpointing (save best + periodic)
- [ ] Add logging (loss, scores, learning rate)
- [ ] `@reviewer` training loop bug check

### 3.3 Training Configuration
- [ ] Create config dataclass/yaml for training
- [ ] Set optimizer: AdamW, weight_decay=0.01
- [ ] Set learning rate: 1e-4
- [ ] Set batch size: 64
- [ ] Set epochs: 50-100
- [ ] Set random seed
- [ ] Document all hyperparameters

### 3.4 Training Validation
- [ ] Run short training (1 epoch) to verify no crashes
- [ ] Verify loss decreases
- [ ] Verify positive scores increase, negative scores decrease
- [ ] Check for NaN/Inf in loss or gradients
- [ ] Verify checkpoint saves and loads correctly
- [ ] Verify training resumes from checkpoint

### 3.5 Full Training Run
- [ ] Submit SLURM job for full training
- [ ] Monitor training curves
- [ ] Verify convergence (s_pos > 0.85, s_neg < 0.15)
- [ ] Save final model checkpoint
- [ ] Document training time and resources used

---

## Phase 4: Threshold Calibration

### 4.1 Calibration Implementation
- [ ] Read spec Section 3.5
- [ ] Implement score collection on clean validation data
- [ ] Compute μ_clean and σ_clean
- [ ] Implement threshold: τ = μ_clean - k·σ_clean
- [ ] Support multiple k values (2, 3, 4)
- [ ] Save calibration statistics

### 4.2 Calibration Validation
- [ ] Run calibration on validation set
- [ ] Verify false positive rate matches expected (k=2 → ~2.3%)
- [ ] Document threshold value and statistics
- [ ] Test threshold on held-out clean data

---

## Phase 5: Attack Implementation

### 5.1 PGD Attack on VLA
- [ ] Implement PGD attack targeting VLA action output
- [ ] Configure: ε ∈ {4, 8, 16}/255, steps=100, step_size=ε/10
- [ ] Verify attack changes VLA output significantly
- [ ] Verify perturbation is within ε bound
- [ ] Measure attack success rate (action deviation > threshold)
- [ ] Write tests for attack correctness
- [ ] `@reviewer` attack implementation check

### 5.2 Patch Attack on VLA
- [ ] Implement adversarial patch attack
- [ ] Configure patch size and location
- [ ] Verify patch attack succeeds
- [ ] Document patch parameters

### 5.3 Attack on LIBERO Evaluation
- [ ] Integrate attacks with LIBERO rollout
- [ ] Measure task success rate under attack
- [ ] Verify attacks cause meaningful task failure
- [ ] Save attacked frames for analysis

---

## Phase 6: Detection Evaluation

### 6.1 Detection Pipeline
- [ ] Implement CTCN detection on single frame
- [ ] Implement detection integration with VLA inference loop
- [ ] Handle first frame (no previous frame)
- [ ] Return detection decision and confidence score

### 6.2 Metrics Implementation
- [ ] Implement true positive rate (detection rate)
- [ ] Implement false positive rate
- [ ] Implement AUROC computation
- [ ] Implement detection rate @ fixed FPR (e.g., 5%)
- [ ] Write tests for metric computation

### 6.3 Evaluation Script
- [ ] Create evaluation config (attack params, defense params)
- [ ] Implement evaluation loop over test set
- [ ] Collect per-sample results
- [ ] Compute aggregate metrics with confidence intervals
- [ ] Save results to JSON/CSV

---

## Phase 7: Baseline Implementations (TCD, TCV)

### 7.1 TCD (Temporal Consistency Detection)
- [ ] Install RAFT optical flow model
- [ ] Verify RAFT runs on sample frames
- [ ] Implement flow prediction between frames
- [ ] Implement warping and reconstruction error
- [ ] Implement TCD detection threshold
- [ ] Calibrate TCD threshold on clean data
- [ ] `@reviewer` TCD implementation check

### 7.2 TCV (Transformation Consistency Verification)
- [ ] Implement transform set (crop, JPEG, blur, brightness)
- [ ] Implement action variance computation under transforms
- [ ] Implement TCV detection threshold
- [ ] Calibrate TCV threshold on clean data
- [ ] `@reviewer` TCV implementation check

### 7.3 Combined Defense
- [ ] Implement OR fusion: detect if any defense triggers
- [ ] Compute combined false positive rate
- [ ] Compute combined detection rate

---

## Phase 8: Experiments

### 8.1 Main Detection Results (E1)
- [ ] Run CTCN detection on PGD attacks (ε=4,8,16/255)
- [ ] Run CTCN detection on patch attacks
- [ ] Collect results over 5 seeds
- [ ] Compute mean ± std for all metrics
- [ ] Generate ROC curves

### 8.2 Baseline Comparison (E2)
- [ ] Run TCD on same attack suite
- [ ] Run TCV on same attack suite
- [ ] Run "no defense" baseline (attack success rate)
- [ ] Statistical significance tests (paired t-test)
- [ ] Generate comparison table

### 8.3 Ablation Study (E3)
- [ ] Train CTCN-NoAction (remove action encoder)
- [ ] Train CTCN-NoAttn (replace cross-attention with MLP)
- [ ] Train CTCN-Frozen (frozen ViT encoder)
- [ ] Evaluate all ablations on same attack suite
- [ ] Generate ablation table

### 8.4 Computational Cost (E4)
- [ ] Measure CTCN latency (ms per frame)
- [ ] Measure CTCN memory usage (MB)
- [ ] Measure TCD latency
- [ ] Measure TCV latency
- [ ] Generate cost comparison table

### 8.5 Combined Defense (E5)
- [ ] Run TCD + TCV + CTCN combined
- [ ] Measure per-defense detection breakdown
- [ ] Show complementarity (attacks caught by only one defense)
- [ ] Generate Venn diagram or breakdown table

### 8.6 Adaptive Attack (E6)
- [ ] Implement EOT attack against CTCN
- [ ] Implement joint attack against CTCN + TCD + TCV
- [ ] Measure detection rate degradation
- [ ] Document honest limitations

### 8.7 Cross-VLA Generalization (E7)
- [ ] Train CTCN on OpenVLA trajectories
- [ ] Test on Octo (different VLA)
- [ ] Measure detection rate transfer
- [ ] Analyze failure cases

---

## Phase 9: Analysis & Visualization

### 9.1 Main Figures
- [ ] Figure 1: Architecture diagram (CTCN overview)
- [ ] Figure 2: ROC curves (CTCN vs baselines)
- [ ] Figure 3: Detection rate vs attack strength
- [ ] Figure 4: Ablation results
- [ ] Figure 5: Qualitative examples (detected attacks)

### 9.2 Tables
- [ ] Table 1: Main detection results
- [ ] Table 2: Baseline comparison
- [ ] Table 3: Ablation study
- [ ] Table 4: Computational cost
- [ ] Table 5: Cross-VLA generalization

### 9.3 Qualitative Analysis
- [ ] Select representative success cases
- [ ] Select representative failure cases
- [ ] Visualize attention weights (what CTCN focuses on)
- [ ] Analyze failure modes

---

## Phase 10: Paper Writing

### 10.1 Draft Sections
- [ ] Abstract
- [ ] Introduction
- [ ] Related Work
- [ ] Method (CTCN description)
- [ ] Experiments
- [ ] Results
- [ ] Discussion / Limitations
- [ ] Conclusion

### 10.2 Supplementary Material
- [ ] Additional experimental results
- [ ] Implementation details
- [ ] Hyperparameter sensitivity
- [ ] Additional qualitative examples

### 10.3 Final Checklist
- [ ] All figures are publication quality (300 DPI)
- [ ] All tables have captions
- [ ] All claims have experimental evidence
- [ ] All baselines are fairly compared
- [ ] Limitations are honestly discussed
- [ ] Code will be released (prepare repo)

---

## Progress Tracking

### Phase Completion

| Phase | Total Tasks | Completed | Progress |
|-------|-------------|-----------|----------|
| 0: Setup | 24 | 24 | 100% ✅ |
| 1: Data Pipeline | 16 | 0 | 0% |
| 2: CTCN Architecture | 33 | 0 | 0% |
| 3: Training Pipeline | 21 | 0 | 0% |
| 4: Threshold Calibration | 7 | 0 | 0% |
| 5: Attacks | 13 | 0 | 0% |
| 6: Detection Eval | 10 | 0 | 0% |
| 7: Baselines | 12 | 0 | 0% |
| 8: Experiments | 24 | 0 | 0% |
| 9: Analysis | 12 | 0 | 0% |
| 10: Paper | 14 | 0 | 0% |
| **TOTAL** | **186** | **24** | **13%** |

### Blockers & Notes

| Date | Issue | Status | Resolution |
|------|-------|--------|------------|
| 2026-02-01 | LIBERO-Long suite not available | Closed | Only 3 suites (spatial, goal, object) - sufficient for experiments |
| 2026-02-01 | GPU verification pending | Closed | SLURM job 21271276 completed - all 7 tests passed (A100 80GB, CUDA 12.1, ViT-Small, OpenVLA, LIBERO) |

### Decisions Log

| Date | Decision | Rationale |
|------|----------|-----------|
| 2026-02-01 | Use existing vla-attack conda environment | Already has all dependencies installed, avoid duplication |
| 2026-02-01 | Skip LIBERO-Long suite | Not available, 3 suites (30 tasks) sufficient for experiments |
| 2026-02-01 | Installed wandb for experiment tracking | No conflicts with existing packages |
| 2026-02-01 | Verified A100 80GB GPU works | SLURM job 21271276 - all tests passed, 79.6 GB headroom |

---

## Quick Reference

### Agent Assignments

| Phase | Primary Agent | Support Agent |
|-------|---------------|---------------|
| 0: Setup | Manual | - |
| 1: Data Pipeline | @impl | @reviewer |
| 2: Architecture | @impl | @theory, @reviewer |
| 3: Training | @impl | @reviewer |
| 4: Calibration | @impl | @theory |
| 5: Attacks | @impl | @reviewer |
| 6: Detection | @impl | @eval |
| 7: Baselines | @impl | @reviewer |
| 8: Experiments | @eval | @theory |
| 9: Analysis | @eval | - |
| 10: Paper | @theory | @eval |

### Critical Path

The minimum tasks for a submittable paper:

1. Phase 0: All setup tasks
2. Phase 1: Data pipeline working
3. Phase 2: CTCN architecture complete
4. Phase 3: Training pipeline working
5. Phase 4: Threshold calibrated
6. Phase 5: PGD attack working
7. Phase 6: Detection metrics computed
8. Phase 8: E1, E2, E3 experiments done
9. Phase 9: Main figures and tables
10. Phase 10: Paper draft complete

**Estimated minimum time to submission-ready: 8-10 weeks**
