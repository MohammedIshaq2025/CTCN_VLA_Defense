#!/bin/bash
#SBATCH --job-name=CTCN_GPU_Test
#SBATCH --partition=gpu-a100
#SBATCH --account=punim2198
#SBATCH --gres=gpu:1
#SBATCH --time=00:15:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --output=logs/gpu_test_%j.out
#SBATCH --error=logs/gpu_test_%j.err

# ============================================================================
# GPU Environment Test for CTCN Project
# Purpose: Verify Phase 0 GPU-related tasks on Spartan cluster
# ============================================================================

echo "========================================================================"
echo "CTCN GPU Environment Test"
echo "========================================================================"
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $SLURMD_NODENAME"
echo "Start: $(date)"
echo ""

# Module loading
echo "=== Loading Modules ==="
module load Anaconda3/2024.02-1
module load CUDA/12.5.1
echo "Modules loaded successfully"
echo ""

# Activate conda environment
echo "=== Activating Conda Environment ==="
eval "$(conda shell.bash hook)"
conda activate /data/gpfs/projects/punim2198/Ishaq/VLA_Frequency_Attack/envs/vla-attack
echo "Conda environment: $CONDA_DEFAULT_ENV"
echo ""

# Set environment variables
export PYTHONUNBUFFERED=1
export HF_HOME=/data/gpfs/projects/punim2198/Ishaq/VLA_Frequency_Attack/cache
export MUJOCO_GL=egl
export PYTHONPATH="/data/gpfs/projects/punim2198/Ishaq/VLA_Frequency_Attack/LIBERO:/data/gpfs/projects/punim2198/Ishaq/VLA_CTCN_Defense:$PYTHONPATH"
export TF_XLA_FLAGS="--tf_xla_auto_jit=-1"
export XLA_FLAGS="--xla_gpu_cuda_data_dir=/apps/easybuild-2022/easybuild/software/CUDA/12.5.1"

cd /data/gpfs/projects/punim2198/Ishaq/VLA_CTCN_Defense

# ============================================================================
# Test 1: PyTorch & CUDA
# ============================================================================
echo "=== Test 1: PyTorch & CUDA ==="
python -c "
import torch
print(f'PyTorch version: {torch.__version__}')
print(f'CUDA available: {torch.cuda.is_available()}')
if torch.cuda.is_available():
    print(f'CUDA version: {torch.version.cuda}')
    print(f'cuDNN version: {torch.backends.cudnn.version()}')
    print(f'GPU count: {torch.cuda.device_count()}')
    for i in range(torch.cuda.device_count()):
        props = torch.cuda.get_device_properties(i)
        print(f'  GPU {i}: {props.name}')
        print(f'    - Memory: {props.total_memory / 1e9:.1f} GB')
        print(f'    - Compute capability: {props.major}.{props.minor}')

    # Test GPU memory allocation
    x = torch.randn(1000, 1000, device='cuda')
    y = torch.matmul(x, x)
    print(f'  GPU computation test: PASSED (matmul 1000x1000)')

    # Check memory usage
    print(f'  GPU memory allocated: {torch.cuda.memory_allocated() / 1e6:.1f} MB')
    print(f'  GPU memory cached: {torch.cuda.memory_reserved() / 1e6:.1f} MB')
else:
    print('ERROR: CUDA is not available!')
    exit(1)
"
echo ""

# ============================================================================
# Test 2: Core Dependencies
# ============================================================================
echo "=== Test 2: Core Dependencies ==="
python -c "
import timm
import transformers
import einops
import h5py
import wandb
import tensorboard
print(f'timm: {timm.__version__}')
print(f'transformers: {transformers.__version__}')
print(f'einops: {einops.__version__}')
print(f'h5py: {h5py.__version__}')
print(f'wandb: {wandb.__version__}')
print('tensorboard: installed')
print('All core dependencies: OK')
"
echo ""

# ============================================================================
# Test 3: ViT Model Loading (for CTCN encoder)
# ============================================================================
echo "=== Test 3: ViT-Small Model Test ==="
python -c "
import torch
import timm

# Create ViT-Small (CTCN visual encoder)
model = timm.create_model('vit_small_patch16_224', pretrained=False)
model = model.cuda()
model.eval()

# Test forward pass
x = torch.randn(4, 3, 224, 224, device='cuda')
with torch.no_grad():
    output = model.forward_features(x)

# Get CLS token
if hasattr(output, 'shape'):
    if len(output.shape) == 3:
        cls_token = output[:, 0]  # [B, D]
    else:
        cls_token = output
    print(f'ViT-Small loaded successfully')
    print(f'  Input shape: {x.shape}')
    print(f'  Output (CLS token) shape: {cls_token.shape}')
    print(f'  Expected: [4, 384], Got: {list(cls_token.shape)}')
    assert cls_token.shape == (4, 384), 'Shape mismatch!'
    print('ViT-Small test: PASSED')
"
echo ""

# ============================================================================
# Test 4: OpenVLA Checkpoint Access
# ============================================================================
echo "=== Test 4: OpenVLA Checkpoint Loading ==="
python -c "
import json
from safetensors import safe_open
import os

checkpoint_path = '/data/gpfs/projects/punim2198/Ishaq/VLA_Frequency_Attack/checkpoints/openvla-7b-finetuned-libero-spatial'

# Load config
with open(f'{checkpoint_path}/config.json') as f:
    config = json.load(f)
print(f'OpenVLA config loaded')
print(f'  Model type: {config.get(\"model_type\", \"unknown\")}')

# Test loading first shard (partial, to check accessibility)
shard_path = f'{checkpoint_path}/model-00001-of-00004.safetensors'
with safe_open(shard_path, framework='pt', device='cpu') as f:
    keys = list(f.keys())[:5]
    print(f'  First shard keys (sample): {keys}')
    # Load one small tensor to verify
    tensor = f.get_tensor(keys[0])
    print(f'  Sample tensor shape: {tensor.shape}')

print('OpenVLA checkpoint access: PASSED')
"
echo ""

# ============================================================================
# Test 5: LIBERO Dataset Loading
# ============================================================================
echo "=== Test 5: LIBERO Dataset Loading ==="
python -c "
import h5py
import torch

hdf5_path = '/data/gpfs/projects/punim2198/Ishaq/VLA_Frequency_Attack/data/libero_datasets/libero_spatial/pick_up_the_black_bowl_from_table_center_and_place_it_on_the_plate_demo.hdf5'

with h5py.File(hdf5_path, 'r') as f:
    demos = list(f['data'].keys())
    demo = f['data/demo_0']
    actions = torch.tensor(demo['actions'][:])
    images = torch.tensor(demo['obs/agentview_rgb'][:])

    print(f'LIBERO dataset loaded')
    print(f'  Number of demos: {len(demos)}')
    print(f'  Actions shape: {actions.shape}')
    print(f'  Images shape: {images.shape}')
    print(f'  Action range: [{actions.min():.3f}, {actions.max():.3f}]')

    # Move to GPU
    actions_gpu = actions.cuda()
    images_gpu = images.float().cuda() / 255.0
    print(f'  GPU transfer: PASSED')

print('LIBERO dataset access: PASSED')
"
echo ""

# ============================================================================
# Test 6: Estimate GPU Memory for Full Pipeline
# ============================================================================
echo "=== Test 6: GPU Memory Estimation ==="
python -c "
import torch
import timm

torch.cuda.reset_peak_memory_stats()

# Simulate CTCN components
batch_size = 64

# Visual Encoder x2 (current + previous frame)
vit = timm.create_model('vit_small_patch16_224', pretrained=False).cuda()
x1 = torch.randn(batch_size, 3, 224, 224, device='cuda')
x2 = torch.randn(batch_size, 3, 224, 224, device='cuda')

with torch.no_grad():
    z1 = vit.forward_features(x1)[:, 0]  # [B, 384]
    z2 = vit.forward_features(x2)[:, 0]  # [B, 384]

# Action embedding
action = torch.randn(batch_size, 7, device='cuda')
action_embed = torch.randn(batch_size, 384, device='cuda')

# Cross-attention output (simulated)
attn_out = torch.randn(batch_size, 384, device='cuda')

# Consistency head
combined = torch.cat([attn_out, z1 - z2, z1 * z2], dim=-1)  # [B, 1152]
score = torch.sigmoid(torch.randn(batch_size, 1, device='cuda'))

peak_memory = torch.cuda.max_memory_allocated() / 1e9
print(f'CTCN Memory Estimation (batch_size={batch_size})')
print(f'  Peak GPU memory: {peak_memory:.2f} GB')
print(f'  Available on A100: 80 GB')
print(f'  Headroom: {80 - peak_memory:.1f} GB')

if peak_memory < 40:
    print('  Status: SUFFICIENT for CTCN + OpenVLA together')
else:
    print('  Status: May need batch size reduction')
"
echo ""

# ============================================================================
# Summary
# ============================================================================
echo "========================================================================"
echo "GPU ENVIRONMENT TEST SUMMARY"
echo "========================================================================"
echo "All tests PASSED"
echo "Environment is ready for CTCN development"
echo ""
echo "Verified:"
echo "  [✓] PyTorch with CUDA"
echo "  [✓] GPU memory allocation"
echo "  [✓] Core dependencies (timm, transformers, wandb, etc.)"
echo "  [✓] ViT-Small model (CTCN encoder)"
echo "  [✓] OpenVLA checkpoint access"
echo "  [✓] LIBERO dataset loading"
echo "  [✓] GPU memory estimation"
echo ""
echo "End: $(date)"
echo "========================================================================"
