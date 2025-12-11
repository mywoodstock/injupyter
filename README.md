# Jupyter + Slurm + Docker Runner

Run Jupyter notebook cells on Slurm compute nodes inside Docker containers. Jobs are submitted on-demand when you execute code — no persistent node reservations needed.

## Quick Start

```python
from slurm_runner import gpu_run

result = gpu_run('''
import torch
print(f"PyTorch: {torch.__version__}")
print(f"GPU: {torch.cuda.get_device_name(0)}")

x = torch.randn(1000, 1000, device="cuda")
y = x @ x.T
print(f"Result: {y.shape}")
''', node='cnode-55')

print(result.stdout)
```

## How It Works

```
┌─────────────────┐     ┌─────────────────┐     ┌─────────────────┐
│  Your Notebook  │────▶│   Slurm Job     │────▶│ Docker Container│
│  (login node)   │     │  (sbatch)       │     │ (compute node)  │
└─────────────────┘     └─────────────────┘     └─────────────────┘
        ▲                                               │
        └───────────── results returned ────────────────┘
```

1. You run a cell in your notebook (on login node)
2. The runner writes your code to a shared filesystem
3. Submits a Slurm job via `sbatch`
4. Slurm runs Docker on the compute node with your code
5. Output is captured and returned to your notebook

## Setup

### 1. Configure `slurm_runner.py`

Edit the configuration section at the top of the file:

```python
SHARED_DIR = Path("/shared/home/abhinav/workspace/benchmarks.fp8")
LOG_DIR = Path("/shared/home/abhinav/logs")
DOCKER_IMAGE = "rocm/primus:v25.10"
SLURM_PARTITION = None  # Set if needed
SLURM_ACCOUNT = None    # Set if needed

VOLUME_MOUNTS = [
    "/shared/home/abhinav:/maindir",
    "/shared:/shared",
    "/mnt/raid0:/scratch",
]
```

### 2. Ensure the Docker image is cached

The first run on a new node will pull the Docker image (can take 10-30 min for large images). Subsequent runs are fast (~10-15 seconds).

### 3. Open Jupyter in Cursor

Open any `.ipynb` file in Cursor to use the notebook interface.

## Usage

### Basic GPU Job

```python
from slurm_runner import gpu_run

result = gpu_run('''
import torch
print(torch.cuda.is_available())
''')
print(result.stdout)
```

### Run on Specific Node

```python
result = gpu_run('''
import socket
print(socket.gethostname())
''', node='cnode-55')
```

### Custom Time Limit

```python
result = gpu_run('''
# Long running job
import time
time.sleep(3600)
''', time_limit='04:00:00')  # 4 hours
```

### Submit Without Waiting

```python
result = gpu_run('''
# Long computation
''', wait=False)

print(f"Job {result.job_id} submitted")
print(f"Log: {result.log_file}")
# Check later: squeue -j {result.job_id}
```

### Use Different Docker Image

```python
result = gpu_run('''
import torch
print(torch.__version__)
''', docker_image='nvcr.io/nvidia/pytorch:24.01-py3')
```

### Extra Docker Arguments

```python
result = gpu_run('''
# code
''', extra_docker_args='-e MY_VAR=value')
```

## JobResult Object

Every execution returns a `JobResult` with:

| Field | Description |
|-------|-------------|
| `job_id` | Slurm job ID |
| `stdout` | Standard output from container |
| `stderr` | Slurm/launcher output |
| `node` | Compute node that ran the job |
| `duration` | Total execution time (seconds) |
| `success` | Whether job completed successfully |
| `log_file` | Path to full log file |

## Utility Functions

```python
from slurm_runner import list_jobs, cancel_job, cleanup_docker

# List your current jobs
print(list_jobs())

# Cancel a job
cancel_job("12345")

# Clean up orphaned containers on a node
cleanup_docker("cnode-55")
```

## File Structure

```
benchmarks.fp8/
├── slurm_runner.py      # Main runner module
├── slurm_example.ipynb  # Example notebook
├── .slurm_jobs/         # Job directories (auto-created)
│   └── {job_token}/
│       ├── run_script.py
│       ├── docker_run.sh
│       ├── sbatch.sh
│       └── node.txt
└── README.md
```

Logs are written to:
```
/shared/home/abhinav/logs/
├── {job_name}-{slurm_id}.log   # Docker/Python output
└── slurm-{slurm_id}.out        # Slurm output
```

### Check job status

```bash
squeue -u $USER
```

### View logs

```bash
tail -f /shared/home/abhinav/logs/slurm-*.out
cat /shared/home/abhinav/logs/{job_name}-{job_id}.log
```

## Current Configuration

- **Docker Image**: `rocm/primus:v25.10`
- **GPUs**: AMD Instinct MI300X (8 per node)
- **PyTorch**: 2.10.0.dev with ROCm 7.1

