# VLA Adversarial Defense Research

## Project Context

This project develops defenses against adversarial attacks on Vision-Language-Action (VLA) models for robotic manipulation. The primary contribution is **CTCN (Contrastive Temporal Consistency Network)**, a learned defense with architectural novelty targeting ECCV-level publication.

### Research Goal

Detect adversarial perturbations on VLA inputs by learning action-conditioned temporal consistency from clean robot trajectories.

### Core Hypothesis

Adversarial attacks that change VLA behavior must alter the semantic features that inform action selection. A model trained to recognize normal (observation, action, next-observation) transitions will detect these alterations as consistency violations.

---

## Current Focus: CTCN (Architectural Novelty)

### What CTCN Does

1. **Encodes** current frame x_t and previous frame x_{t-1} with shared ViT encoder
2. **Embeds** the executed action a_{t-1} with MLP encoder
3. **Fuses** via cross-attention: current frame attends to (previous frame, action)
4. **Scores** consistency: outputs s ∈ [0,1], low score = potential attack

### Why It's Novel

- First action-conditioned temporal consistency defense for VLAs
- Learned (not hand-crafted) consistency model
- Cross-attention fusion architecture for temporal verification

### Key Specification Reference

Primary spec document: `specs/CTCN_Research_Proposal.md`

Key sections:
- Section 3: Mathematical framework (equations to implement)
- Section 4: Architecture specification (component details)
- Section 5: Training methodology (loss, data, hyperparameters)

---

## Agent System

This project uses four specialized agents. Invoke with tags in prompts.

### Available Agents

| Tag | Agent | Primary Role |
|-----|-------|--------------|
| `@theory` | Theory Guardian | Mathematical validation, spec writing |
| `@reviewer` | Code Reviewer | Bug detection, correctness verification |
| `@impl` | Implementation Agent | Writing code from specs |
| `@eval` | Evaluation Agent | Experiment design and analysis |

### Agent Files Location

```
agents/
├── theory_guardian.md      # @theory
├── code_reviewer.md        # @reviewer  
├── implementation_agent.md # @impl
└── evaluation_agent.md     # @eval
```

### How to Use Agents

**Single agent task:**
```
@impl implement the visual encoder following the spec in Section 4.2.1
```

**Multi-agent workflow:**
```
@theory validate this loss function, then @impl implement it
```

**Handoff request:**
```
@impl implementation done, requesting @reviewer for bug check
```

---

## Agent Coordination Flows

### Flow 1: New Component Implementation

```
┌─────────┐     ┌─────────┐     ┌──────────┐     ┌─────────┐
│ @theory │────▶│  @impl  │────▶│ @reviewer│────▶│  @eval  │
│  spec   │     │  code   │     │  verify  │     │  test   │
└─────────┘     └─────────┘     └──────────┘     └─────────┘
```

1. `@theory` writes/validates mathematical spec
2. `@impl` implements from spec with tests
3. `@reviewer` checks for bugs
4. `@eval` designs and runs experiments

### Flow 2: Bug Investigation

```
┌─────────┐     ┌──────────┐     ┌─────────┐
│  @eval  │────▶│ @reviewer│────▶│  @impl  │
│ anomaly │     │ diagnose │     │   fix   │
└─────────┘     └──────────┘     └─────────┘
      │                               │
      └───────────────────────────────┘
                  retest
```

### Flow 3: Theory-Code Mismatch

```
┌──────────┐     ┌─────────┐
│ @reviewer│────▶│ @theory │
│  found   │     │ clarify │
│ mismatch │     │  spec   │
└──────────┘     └─────────┘
      │               │
      └───────┬───────┘
              ▼
         ┌─────────┐
         │  @impl  │
         │  align  │
         └─────────┘
```

---

## Shared Resources (From VLA_Frequency_Attack)

> **Important**: These resources are already available and validated. No need to re-download.

### LIBERO Dataset

**Location**: `/data/gpfs/projects/punim2198/Ishaq/VLA_Frequency_Attack/data/libero_datasets/`

| Suite | Size | Tasks | Demos/Task | Frames/Demo | Action Dim |
|-------|------|-------|------------|-------------|------------|
| `libero_spatial/` | 5.9 GB | 10 | 50 | ~150-170 | 7 |
| `libero_goal/` | 6.0 GB | 10 | 50 | ~150-170 | 7 |
| `libero_object/` | 7.0 GB | 10 | 50 | ~150-170 | 7 |
| **Total** | **18.9 GB** | **30** | | | |

**Data Format**:
- HDF5 files with RGB images (128×128×3)
- 7-dim actions: [pos_x, pos_y, pos_z, rot_1, rot_2, rot_3, gripper]
- Action range: [-1.0, 1.0]
- 10 preset initial states per task for benchmarking

**LIBERO Library**: `/data/gpfs/projects/punim2198/Ishaq/VLA_Frequency_Attack/LIBERO/`

```python
# Loading example
from libero.libero.benchmark import get_benchmark_dict
benchmark = get_benchmark_dict()["libero_spatial"]
task = benchmark.get_task(task_id=0)
init_states = benchmark.get_task_init_states(task_id=0)  # 10 states
```

### Model Checkpoints

**Location**: `/data/gpfs/projects/punim2198/Ishaq/VLA_Frequency_Attack/checkpoints/`

| Checkpoint | Size | Parameters | Use Case |
|------------|------|------------|----------|
| `openvla-7b-finetuned-libero-spatial/` | 15 GB | 7.54B | Spatial tasks |
| `openvla-7b-finetuned-libero-goal/` | 15 GB | 7.54B | Goal tasks |
| `openvla-7b-finetuned-libero-object/` | 15 GB | 7.54B | Object tasks |
| `openvla-7b-finetuned-libero-10/` | 15 GB | 7.54B | Combined |
| `openvla-7b-oft-finetuned-libero-*` | 15 GB each | 7.54B | OFT variants |
| `octo/` | 1.3 GB | - | Octo model |
| `pi0/` | 12 GB | - | Pi-Zero model |

**Checkpoint Structure** (each OpenVLA checkpoint):
```
├── model-0000{1-4}-of-00004.safetensors  # 4 shards
├── config.json                            # Architecture
├── dataset_statistics.json                # Normalization stats
├── tokenizer.json / tokenizer.model       # Vocabulary
└── preprocessor_config.json               # Image preprocessing
```

**Critical Constants**:
```python
ACTION_TOKEN_OFFSET = 31808  # (VOCAB_SIZE - 256)
VOCAB_SIZE = 32064
UNNORM_KEY = "libero_spatial"  # For normalization stats lookup
```

### Python Environment

**Conda Environment**: `/data/gpfs/projects/punim2198/Ishaq/VLA_Frequency_Attack/envs/vla-attack`

**Key Packages Already Installed**:
| Package | Version | Purpose |
|---------|---------|---------|
| torch | 2.5.1+cu121 | Deep learning |
| torchvision | 0.20.1+cu121 | Vision transforms |
| transformers | 4.40.1 | HuggingFace models |
| timm | 0.9.10 | ViT models (for CTCN) |
| accelerate | 1.12.0 | Distributed training |
| safetensors | 0.7.0 | Model loading |
| h5py | 3.15.1 | HDF5 data loading |
| mujoco | 3.4.0 | Simulation |
| robosuite | 1.4.1 | Robot simulation |
| libero | 0.1.0 | LIBERO benchmark |
| opencv-python | 4.13.0.90 | Image processing |
| scipy | 1.15.3 | Scientific computing |
| einops | 0.8.1 | Tensor operations |
| matplotlib | 3.10.8 | Visualization |
| tensorboard | 2.20.0 | Logging |
| pytest | 9.0.2 | Testing |

**Activation**:
```bash
conda activate /data/gpfs/projects/punim2198/Ishaq/VLA_Frequency_Attack/envs/vla-attack
```

### HuggingFace Cache

**Location**: `/data/gpfs/projects/punim2198/Ishaq/VLA_Frequency_Attack/cache`

Set this to avoid re-downloading models:
```bash
export HF_HOME=/data/gpfs/projects/punim2198/Ishaq/VLA_Frequency_Attack/cache
```

---

## Environment

### Compute
- SLURM cluster with A100/H100 GPUs (up to 4)
- Queue times can be long; batch jobs overnight
- Local testing on CPU first
- See `SLURM_SUBMISSION_GUIDE.md` for multi-GPU patterns

### Existing Setup (Verified Working)
- LIBERO benchmark suite (see Shared Resources above)
- OpenVLA, Octo, Pi-Zero checkpoints (see Shared Resources above)
- Fine-tuned VLA variants
- Conda environment with all dependencies

### Key Dependencies
- PyTorch 2.x (2.5.1 available)
- timm 0.9.10 (for ViT)
- RAFT (for TCD baseline)
- LIBERO evaluation suite

---

## Implementation Priorities

### Phase 1: Core CTCN (Current)

| Priority | Component | Status |
|----------|-----------|--------|
| P0 | Visual Encoder (ViT-Small) | Not started |
| P0 | Action Encoder (MLP) | Not started |
| P0 | Cross-Attention Fusion | Not started |
| P0 | Consistency Head | Not started |
| P0 | Full CTCN forward pass | Not started |
| P1 | Contrastive training loop | Not started |
| P1 | Threshold calibration | Not started |

### Phase 2: Evaluation Pipeline

| Priority | Component | Status |
|----------|-----------|--------|
| P0 | PGD attack on VLA | Not started |
| P0 | Detection metrics | Not started |
| P1 | Patch attack | Not started |
| P1 | Adaptive attack (EOT) | Not started |

### Phase 3: Baselines (TCD, TCV)

| Priority | Component | Status |
|----------|-----------|--------|
| P1 | TCD (optical flow) | Not started |
| P2 | TCV (transforms) | Not started |
| P2 | Combined defense | Not started |

---

## Quick Commands

### Development
```bash
# Run tests
pytest tests/ -v

# Type check
mypy src/ --ignore-missing-imports

# Quality check (run before commits)
python scripts/research_loop.py
```

### Training
```bash
# Local test (CPU, small batch)
python scripts/train_ctcn.py --debug --batch-size 4 --epochs 1

# SLURM submission
sbatch scripts/slurm/train_ctcn.sh
```

### Evaluation
```bash
# Run attack + detection
python scripts/evaluate.py --config configs/eval_pgd.yaml

# Generate figures
python scripts/visualize.py --results results/latest/
```

---

## Conventions

### Code
- Type hints on all functions
- Shape comments on tensor operations: `# [B, S, D]`
- Tests alongside implementation
- No magic numbers; use config dataclasses

### Experiments
- Minimum 3 seeds, report mean ± std
- Save full config with results
- Log to `results/{experiment_name}/{timestamp}/`

### Git
- Commit working code only (tests pass)
- Descriptive commit messages
- Branch for experimental features

---

## Key Equations Quick Reference

### Consistency Score (Section 3.2)
```
s(x_t, x_{t-1}, a_{t-1}) = g(f(x_t), f(x_{t-1}), h(a_{t-1}))
```

### Training Loss (Section 3.4)
```
L = -log(s_pos) - Σ log(1 - s_neg)
```

### Detection Threshold (Section 3.5)
```
τ = μ_clean - k·σ_clean    (k ∈ {2, 3, 4})
```

### Detection Rule
```
Detect = 1 if s < τ else 0
```

---

## Getting Started

1. Read `specs/` documents
2. Start with: `@impl implement ActionEncoder from Section 4.2.2`
3. After each component: `@reviewer check for bugs`
4. When architecture complete: `@eval design training experiments`

---

### SSH Credentials

### SPARTAN Cluster (UniMelb - Secondary)

**Host**: spartan.hpc.unimelb.edu.au
**Username**: mmohammedsho
**Password**: UniMelb@2025
**Project Path**: `/data/gpfs/projects/punim2198/Ishaq`

**GPU Check Scripts**: `/data/gpfs/projects/punim2198/Ishaq/Check_GPU/`
**Job Limits**: Unlimited jobs, but longer queue times. Cannot use all resources at once. 

> **Note**: SPARTAN is not the primary cluster. It's for batch jobs on already validated codebases. Cannot do code validation as queue times are long. It's configured for a separate Claude agent to work on.

### Preferred Access Method: Paramiko (Python)

**Always use Paramiko first** for SSH/SFTP operations. Fall back to sshpass only if Paramiko doesn't fit the task.

```python
import paramiko


# SPARTAN Cluster (UniMelb)
ssh_spartan = paramiko.SSHClient()
ssh_spartan.set_missing_host_key_policy(paramiko.AutoAddPolicy())
ssh_spartan.connect('spartan.hpc.unimelb.edu.au', username='mmohammedsho', password='UniMelb@2025')

# Execute command
stdin, stdout, stderr = ssh.exec_command('<command>')
output = stdout.read().decode()
error = stderr.read().decode()

# SFTP for file transfer
sftp = ssh.open_sftp()
sftp.put('<local_file>', '<remote_path>')  # Upload
sftp.get('<remote_path>', '<local_file>')  # Download
sftp.close()

ssh.close()
```

### Fallback: sshpass (Bash)

Use only when Paramiko is unavailable or impractical.

# SPARTAN (UniMelb)
sshpass -p 'UniMelb@2025' ssh -o StrictHostKeyChecking=no mmohammedsho@spartan.hpc.unimelb.edu.au "<command>"
```

---