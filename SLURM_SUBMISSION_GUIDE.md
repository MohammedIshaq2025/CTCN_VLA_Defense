# SLURM Submission Guide for CTCN Defense

## Overview

This is the definitive guide for submitting CTCN training, evaluation, and experiment jobs on the SPARTAN HPC cluster.

---

## Cluster Configuration

### Account & Partitions

| Parameter | Value |
|-----------|-------|
| Account | `punim2198` |
| Project Path | `/data/gpfs/projects/punim2198/Ishaq` |
| Logs Directory | `logs/` (create if not exists) |

### Available GPU Partitions

| Partition | GPU Type | VRAM | GPUs/Node | Max Time | Best For |
|-----------|----------|------|-----------|----------|----------|
| `gpu-h100` | H100 | 80 GB | 4 | 7 days | Training, fast inference |
| `gpu-a100` | A100 | 80 GB | 4 | 7 days | Large batch training |
| `gpu-l40s` | L40S | 46 GB | 4 | 7 days | Medium experiments |
| `deeplearn` | A100 | 40 GB | 2 | 30 days | Long-running jobs |

### Resource Allocation Guidelines

| GPUs | CPUs | Memory | Use Case |
|------|------|--------|----------|
| 1 | 4 | 64 GB | Single task, debugging |
| 2 | 8 | 128 GB | Small parallel jobs |
| 3 | 12 | 192 GB | Standard multi-GPU |
| 4 | 16 | 256 GB | Full parallel training |

**Rule**: 4 CPUs + 64 GB RAM per GPU

---

## Environment Setup

### Required Modules & Activation

```bash
#!/bin/bash
# Standard CTCN environment setup

module load Anaconda3/2024.02-1
module load CUDA/12.5.1

eval "$(conda shell.bash hook)"
conda activate /data/gpfs/projects/punim2198/Ishaq/VLA_Frequency_Attack/envs/vla-attack
```

### Environment Variables

```bash
# Required for all CTCN jobs
export PYTHONUNBUFFERED=1
export HF_HOME=/data/gpfs/projects/punim2198/Ishaq/VLA_Frequency_Attack/cache
export MUJOCO_GL=egl
export LD_PRELOAD=""

# PYTHONPATH for LIBERO access
export PYTHONPATH="/data/gpfs/projects/punim2198/Ishaq/VLA_Frequency_Attack/LIBERO:/data/gpfs/projects/punim2198/Ishaq/VLA_CTCN_Defense:$PYTHONPATH"

# TensorFlow XLA fix (if using TF)
export TF_XLA_FLAGS="--tf_xla_auto_jit=-1"
export XLA_FLAGS="--xla_gpu_cuda_data_dir=/apps/easybuild-2022/easybuild/software/CUDA/12.5.1"
```

---

## SLURM Job Templates

### Template 1: Single GPU (Development/Debugging)

```bash
#!/bin/bash
#SBATCH --job-name=CTCN_Debug
#SBATCH --partition=gpu-a100
#SBATCH --account=punim2198
#SBATCH --gres=gpu:1
#SBATCH --time=04:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --output=logs/ctcn_debug_%j.out
#SBATCH --error=logs/ctcn_debug_%j.err

# Environment setup
module load Anaconda3/2024.02-1
module load CUDA/12.5.1

eval "$(conda shell.bash hook)"
conda activate /data/gpfs/projects/punim2198/Ishaq/VLA_Frequency_Attack/envs/vla-attack

export PYTHONUNBUFFERED=1
export HF_HOME=/data/gpfs/projects/punim2198/Ishaq/VLA_Frequency_Attack/cache
export MUJOCO_GL=egl
export PYTHONPATH="/data/gpfs/projects/punim2198/Ishaq/VLA_Frequency_Attack/LIBERO:/data/gpfs/projects/punim2198/Ishaq/VLA_CTCN_Defense:$PYTHONPATH"

cd /data/gpfs/projects/punim2198/Ishaq/VLA_CTCN_Defense

# Your command here
python scripts/train_ctcn.py --debug --epochs 1
```

### Template 2: Multi-GPU Training (Data Parallel)

```bash
#!/bin/bash
#SBATCH --job-name=CTCN_Train
#SBATCH --partition=gpu-a100
#SBATCH --account=punim2198
#SBATCH --gres=gpu:4
#SBATCH --time=72:00:00
#SBATCH --cpus-per-task=16
#SBATCH --mem=256G
#SBATCH --output=logs/ctcn_train_%j.out
#SBATCH --error=logs/ctcn_train_%j.err

module load Anaconda3/2024.02-1
module load CUDA/12.5.1

eval "$(conda shell.bash hook)"
conda activate /data/gpfs/projects/punim2198/Ishaq/VLA_Frequency_Attack/envs/vla-attack

export PYTHONUNBUFFERED=1
export HF_HOME=/data/gpfs/projects/punim2198/Ishaq/VLA_Frequency_Attack/cache
export MUJOCO_GL=egl
export PYTHONPATH="/data/gpfs/projects/punim2198/Ishaq/VLA_Frequency_Attack/LIBERO:/data/gpfs/projects/punim2198/Ishaq/VLA_CTCN_Defense:$PYTHONPATH"

cd /data/gpfs/projects/punim2198/Ishaq/VLA_CTCN_Defense

echo "========================================================================"
echo "CTCN Training - Multi-GPU"
echo "========================================================================"
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $SLURMD_NODENAME"
echo "GPUs: $CUDA_VISIBLE_DEVICES"
echo "Start: $(date)"
echo ""

# Option A: PyTorch DistributedDataParallel
torchrun --nproc_per_node=4 scripts/train_ctcn.py \
    --batch-size 64 \
    --epochs 100 \
    --output-dir results/training/

# Option B: Accelerate (HuggingFace)
# accelerate launch --num_processes=4 scripts/train_ctcn.py \
#     --batch-size 64 \
#     --epochs 100

echo ""
echo "End: $(date)"
```

### Template 3: Multi-GPU Task Parallel (Work-Stealing Pattern)

Use this for running many independent tasks (e.g., evaluation across tasks).

```bash
#!/bin/bash
#SBATCH --job-name=CTCN_Eval_MultiGPU
#SBATCH --partition=gpu-a100
#SBATCH --account=punim2198
#SBATCH --gres=gpu:3
#SBATCH --time=168:00:00
#SBATCH --cpus-per-task=12
#SBATCH --mem=192G
#SBATCH --output=logs/ctcn_eval_%j.out
#SBATCH --error=logs/ctcn_eval_%j.err

module load Anaconda3/2024.02-1
module load CUDA/12.5.1

eval "$(conda shell.bash hook)"
conda activate /data/gpfs/projects/punim2198/Ishaq/VLA_Frequency_Attack/envs/vla-attack

export PYTHONUNBUFFERED=1
export HF_HOME=/data/gpfs/projects/punim2198/Ishaq/VLA_Frequency_Attack/cache
export MUJOCO_GL=egl
export PYTHONPATH="/data/gpfs/projects/punim2198/Ishaq/VLA_Frequency_Attack/LIBERO:/data/gpfs/projects/punim2198/Ishaq/VLA_CTCN_Defense:$PYTHONPATH"

cd /data/gpfs/projects/punim2198/Ishaq/VLA_CTCN_Defense

# ============================================================================
# TASK QUEUE DEFINITION
# ============================================================================
# Define all tasks to run. Each GPU worker pulls tasks atomically.

TASK_QUEUE=(
    # Format: "suite task_id attack_type"
    "libero_spatial 0 pgd"
    "libero_spatial 1 pgd"
    "libero_spatial 2 pgd"
    "libero_spatial 3 pgd"
    "libero_spatial 4 pgd"
    "libero_spatial 5 pgd"
    "libero_spatial 6 pgd"
    "libero_spatial 7 pgd"
    "libero_spatial 8 pgd"
    "libero_spatial 9 pgd"
    "libero_goal 0 pgd"
    "libero_goal 1 pgd"
    # ... add more tasks as needed
)

TOTAL_TASKS=${#TASK_QUEUE[@]}
LOCK_FILE="/tmp/ctcn_eval_${SLURM_JOB_ID}.lock"
TASK_INDEX_FILE="/tmp/ctcn_eval_${SLURM_JOB_ID}.idx"

# Initialize task index
echo "0" > "$TASK_INDEX_FILE"

echo "========================================================================"
echo "CTCN Evaluation - Multi-GPU Work-Stealing"
echo "========================================================================"
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $SLURMD_NODENAME"
echo "GPUs: $CUDA_VISIBLE_DEVICES"
echo "Total Tasks: $TOTAL_TASKS"
echo "Start: $(date)"
echo ""

# ============================================================================
# ATOMIC TASK DISTRIBUTION (CRITICAL FOR MULTI-GPU)
# ============================================================================
# Uses file locking to prevent race conditions when multiple GPUs
# request tasks simultaneously.

get_next_task() {
    local idx
    (
        flock -x 200
        idx=$(cat "$TASK_INDEX_FILE")
        echo $((idx + 1)) > "$TASK_INDEX_FILE"
        echo "$idx"
    ) 200>"$LOCK_FILE"
}

# ============================================================================
# GPU WORKER FUNCTION
# ============================================================================
# Each GPU runs this function in parallel. Workers pull tasks until
# the queue is empty.

gpu_worker() {
    local gpu_id=$1
    local worker_name="GPU-${gpu_id}"

    while true; do
        local task_idx=$(get_next_task)

        # Check if queue is exhausted
        if [ "$task_idx" -ge "$TOTAL_TASKS" ]; then
            echo "[$worker_name] No more tasks. Worker done."
            break
        fi

        # Parse task specification
        local task_spec="${TASK_QUEUE[$task_idx]}"
        local suite=$(echo "$task_spec" | awk '{print $1}')
        local task_id=$(echo "$task_spec" | awk '{print $2}')
        local attack=$(echo "$task_spec" | awk '{print $3}')

        echo ""
        echo "========================================"
        echo "[$worker_name] Task $((task_idx + 1))/$TOTAL_TASKS"
        echo "[$worker_name] Suite: $suite, Task: $task_id, Attack: $attack"
        echo "[$worker_name] Start: $(date)"
        echo "========================================"

        # Run the evaluation
        local exit_code=0
        CUDA_VISIBLE_DEVICES=$gpu_id python scripts/evaluate.py \
            --suite "$suite" \
            --task_id "$task_id" \
            --attack "$attack" \
            --output_dir "results/detection/${suite}/" || exit_code=$?

        if [ $exit_code -eq 0 ]; then
            echo "[$worker_name] Task $task_id COMPLETED"
        else
            echo "[$worker_name] Task $task_id FAILED (exit code: $exit_code)"
        fi
        echo "[$worker_name] End: $(date)"
    done
}

# ============================================================================
# LAUNCH PARALLEL WORKERS
# ============================================================================

# Parse available GPUs
IFS=',' read -ra GPU_IDS <<< "$CUDA_VISIBLE_DEVICES"
NUM_GPUS=${#GPU_IDS[@]}

echo "Detected $NUM_GPUS GPUs: ${GPU_IDS[@]}"
echo "Launching $NUM_GPUS parallel workers..."
echo ""

# Launch workers dynamically based on available GPUs
PIDS=()
for i in "${!GPU_IDS[@]}"; do
    gpu_worker "${GPU_IDS[$i]}" &
    PIDS+=($!)
done

# Wait for all workers
for pid in "${PIDS[@]}"; do
    wait $pid
done

# Cleanup temporary files
rm -f "$LOCK_FILE" "$TASK_INDEX_FILE"

echo ""
echo "========================================================================"
echo "ALL TASKS COMPLETE"
echo "========================================================================"
echo "End: $(date)"
```

### Template 4: SLURM Job Array (Independent Tasks)

Best when tasks are truly independent and you want SLURM to manage scheduling.

```bash
#!/bin/bash
#SBATCH --job-name=CTCN_Array
#SBATCH --partition=gpu-a100
#SBATCH --account=punim2198
#SBATCH --gres=gpu:1
#SBATCH --time=04:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --array=0-29  # 30 tasks (0-29)
#SBATCH --output=logs/ctcn_array_%A_%a.out
#SBATCH --error=logs/ctcn_array_%A_%a.err

module load Anaconda3/2024.02-1
module load CUDA/12.5.1

eval "$(conda shell.bash hook)"
conda activate /data/gpfs/projects/punim2198/Ishaq/VLA_Frequency_Attack/envs/vla-attack

export PYTHONUNBUFFERED=1
export HF_HOME=/data/gpfs/projects/punim2198/Ishaq/VLA_Frequency_Attack/cache
export MUJOCO_GL=egl
export PYTHONPATH="/data/gpfs/projects/punim2198/Ishaq/VLA_Frequency_Attack/LIBERO:/data/gpfs/projects/punim2198/Ishaq/VLA_CTCN_Defense:$PYTHONPATH"

cd /data/gpfs/projects/punim2198/Ishaq/VLA_CTCN_Defense

# Map array index to task parameters
# Array index 0-9: libero_spatial tasks 0-9
# Array index 10-19: libero_goal tasks 0-9
# Array index 20-29: libero_object tasks 0-9

if [ $SLURM_ARRAY_TASK_ID -lt 10 ]; then
    SUITE="libero_spatial"
    TASK_ID=$SLURM_ARRAY_TASK_ID
elif [ $SLURM_ARRAY_TASK_ID -lt 20 ]; then
    SUITE="libero_goal"
    TASK_ID=$((SLURM_ARRAY_TASK_ID - 10))
else
    SUITE="libero_object"
    TASK_ID=$((SLURM_ARRAY_TASK_ID - 20))
fi

echo "Array Task ID: $SLURM_ARRAY_TASK_ID"
echo "Suite: $SUITE, Task ID: $TASK_ID"
echo "Start: $(date)"

python scripts/evaluate.py \
    --suite "$SUITE" \
    --task_id "$TASK_ID" \
    --output_dir "results/detection/${SUITE}/"

echo "End: $(date)"
```

**Submission**:
```bash
# Submit all 30 array tasks
sbatch scripts/slurm/ctcn_array.slurm

# Submit subset (e.g., only libero_spatial)
sbatch --array=0-9 scripts/slurm/ctcn_array.slurm
```

---

## CTCN-Specific Job Templates

### CTCN Training Job

```bash
#!/bin/bash
#SBATCH --job-name=CTCN_Train_Full
#SBATCH --partition=gpu-a100
#SBATCH --account=punim2198
#SBATCH --gres=gpu:4
#SBATCH --time=120:00:00
#SBATCH --cpus-per-task=16
#SBATCH --mem=256G
#SBATCH --output=logs/ctcn_train_%j.out
#SBATCH --error=logs/ctcn_train_%j.err

module load Anaconda3/2024.02-1
module load CUDA/12.5.1

eval "$(conda shell.bash hook)"
conda activate /data/gpfs/projects/punim2198/Ishaq/VLA_Frequency_Attack/envs/vla-attack

export PYTHONUNBUFFERED=1
export HF_HOME=/data/gpfs/projects/punim2198/Ishaq/VLA_Frequency_Attack/cache
export MUJOCO_GL=egl
export PYTHONPATH="/data/gpfs/projects/punim2198/Ishaq/VLA_Frequency_Attack/LIBERO:/data/gpfs/projects/punim2198/Ishaq/VLA_CTCN_Defense:$PYTHONPATH"

cd /data/gpfs/projects/punim2198/Ishaq/VLA_CTCN_Defense

echo "========================================================================"
echo "CTCN Full Training"
echo "========================================================================"
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $SLURMD_NODENAME"
echo "GPUs: $CUDA_VISIBLE_DEVICES"
echo "Start: $(date)"
echo ""

# Training configuration (from spec Section 5)
torchrun --nproc_per_node=4 scripts/train_ctcn.py \
    --data-dir /data/gpfs/projects/punim2198/Ishaq/VLA_Frequency_Attack/data/libero_datasets \
    --batch-size 64 \
    --epochs 100 \
    --lr 1e-4 \
    --weight-decay 0.01 \
    --warmup-epochs 5 \
    --output-dir results/training/ctcn_full_$(date +%Y%m%d_%H%M%S)

echo ""
echo "Training complete: $(date)"
```

### CTCN Threshold Calibration Job

```bash
#!/bin/bash
#SBATCH --job-name=CTCN_Calibrate
#SBATCH --partition=gpu-a100
#SBATCH --account=punim2198
#SBATCH --gres=gpu:1
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --output=logs/ctcn_calibrate_%j.out
#SBATCH --error=logs/ctcn_calibrate_%j.err

module load Anaconda3/2024.02-1
module load CUDA/12.5.1

eval "$(conda shell.bash hook)"
conda activate /data/gpfs/projects/punim2198/Ishaq/VLA_Frequency_Attack/envs/vla-attack

export PYTHONUNBUFFERED=1
export HF_HOME=/data/gpfs/projects/punim2198/Ishaq/VLA_Frequency_Attack/cache
export MUJOCO_GL=egl
export PYTHONPATH="/data/gpfs/projects/punim2198/Ishaq/VLA_Frequency_Attack/LIBERO:/data/gpfs/projects/punim2198/Ishaq/VLA_CTCN_Defense:$PYTHONPATH"

cd /data/gpfs/projects/punim2198/Ishaq/VLA_CTCN_Defense

# Calibrate threshold on validation set
# τ = μ_clean - k·σ_clean for k ∈ {2, 3, 4}
python scripts/calibrate_threshold.py \
    --checkpoint results/training/ctcn_best/model.pt \
    --val-data /data/gpfs/projects/punim2198/Ishaq/VLA_Frequency_Attack/data/libero_datasets \
    --k-values 2 3 4 \
    --output results/calibration/thresholds.json
```

---

## Submission Commands

### Basic Submission

```bash
# Submit a job
sbatch scripts/slurm/train_ctcn.slurm

# Check job status
squeue -u $USER

# View job details
scontrol show job <JOB_ID>

# Cancel a job
scancel <JOB_ID>
```

### Monitor Running Jobs

```bash
# Watch log output
tail -f logs/ctcn_train_<JOB_ID>.out

# Check GPU utilization (on compute node)
nvidia-smi

# Check partition availability
sinfo -p gpu-a100
sinfo -p gpu-h100
```

### Check Completed Jobs

```bash
# Job efficiency report
seff <JOB_ID>

# Historical job info
sacct -j <JOB_ID> --format=JobID,JobName,Partition,AllocCPUS,State,ExitCode,Elapsed
```

---

## Troubleshooting

### GPU Allocation Failures

```bash
# Check available GPUs
sinfo -p gpu-a100 -N -l

# Try alternative partition
sbatch --partition=gpu-h100 scripts/slurm/job.slurm

# Request fewer GPUs if scarce
sbatch --gres=gpu:2 scripts/slurm/job.slurm
```

### Out of Memory (OOM)

```bash
# Reduce batch size in script
--batch-size 32  # instead of 64

# Or request more memory
#SBATCH --mem=320G  # instead of 256G
```

### Module/Environment Issues

```bash
# Verify modules are available
module avail Anaconda3
module avail CUDA

# Test environment activation manually
module load Anaconda3/2024.02-1
conda activate /data/gpfs/projects/punim2198/Ishaq/VLA_Frequency_Attack/envs/vla-attack
python -c "import torch; print(torch.cuda.is_available())"
```

### LIBERO Import Errors

Ensure PYTHONPATH includes LIBERO:
```bash
export PYTHONPATH="/data/gpfs/projects/punim2198/Ishaq/VLA_Frequency_Attack/LIBERO:$PYTHONPATH"
```

### MuJoCo Rendering Issues

```bash
# Use EGL backend (headless)
export MUJOCO_GL=egl

# Clear any preloaded libraries
export LD_PRELOAD=""
```

---

## Best Practices

### 1. Always Create Logs Directory

```bash
mkdir -p logs
```

### 2. Use Timestamps in Output Directories

```bash
--output-dir results/training/run_$(date +%Y%m%d_%H%M%S)
```

### 3. Save Checkpoints Frequently

Training jobs should save checkpoints every epoch in case of preemption.

### 4. Test on Single GPU First

Debug with 1 GPU, short time, small data before launching full multi-GPU jobs.

### 5. Use Job Chaining for Long Experiments

```bash
# Submit second job to start after first completes
sbatch --dependency=afterok:<JOB_ID_1> scripts/slurm/job2.slurm
```

### 6. Request Appropriate Wall Time

- Don't request more time than needed (affects queue priority)
- Estimate: training ~500 GPU-hours, evaluation ~100 GPU-hours

---

## Quick Reference

### SBATCH Directive Summary

| Directive | Purpose | Example |
|-----------|---------|---------|
| `--job-name` | Job identifier | `CTCN_Train` |
| `--partition` | GPU partition | `gpu-a100` |
| `--account` | Billing account | `punim2198` |
| `--gres` | GPU resources | `gpu:4` |
| `--time` | Wall time limit | `72:00:00` |
| `--cpus-per-task` | CPU cores | `16` |
| `--mem` | Memory | `256G` |
| `--output` | Stdout log | `logs/job_%j.out` |
| `--error` | Stderr log | `logs/job_%j.err` |
| `--array` | Job array | `0-29` |

### Time Format

| Format | Meaning |
|--------|---------|
| `30` | 30 minutes |
| `4:00:00` | 4 hours |
| `1-00:00:00` | 1 day |
| `7-00:00:00` | 7 days |

---

## File Organization

```
VLA_CTCN_Defense/
├── scripts/
│   └── slurm/
│       ├── train_ctcn.slurm        # Training job
│       ├── evaluate.slurm          # Single GPU evaluation
│       ├── evaluate_multigpu.slurm # Multi-GPU evaluation
│       ├── calibrate.slurm         # Threshold calibration
│       └── array_eval.slurm        # Job array template
├── logs/                            # SLURM output (create this)
│   ├── ctcn_train_<JOB_ID>.out
│   └── ctcn_train_<JOB_ID>.err
└── results/
    ├── training/
    ├── detection/
    └── calibration/
```
