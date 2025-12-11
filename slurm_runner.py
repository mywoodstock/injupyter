"""
Execute Python code on Slurm compute nodes inside Docker containers.

Adapted for AMD ROCm GPU cluster with Docker.

Usage in notebook:
    from slurm_runner import run_on_slurm, gpu_run
    
    result = gpu_run('''
        import torch
        print(torch.cuda.is_available())
    ''')
    print(result.stdout)
"""

import subprocess
import time
import os
from pathlib import Path
from dataclasses import dataclass
from typing import Any, Optional
import secrets


@dataclass
class JobResult:
    """Result from a Slurm job execution."""
    job_id: str
    stdout: str
    stderr: str
    return_value: Any
    success: bool
    node: str
    duration: float
    log_file: str


SHARED_DIR = Path("/shared/home/abhinav/workspace/benchmarks.fp8")
LOG_DIR = Path("/shared/home/abhinav/logs")
DOCKER_IMAGE = "rocm/primus:v25.10"
SLURM_PARTITION = None
SLURM_ACCOUNT = None

VOLUME_MOUNTS = [
    "/shared/home/abhinav:/maindir",
    "/shared:/shared",
    "/mnt/raid0:/scratch",
]

def run_on_slurm(
    code: str,
    *,
    docker_image: str = None,
    node: str = None,
    nodes: int = 1,
    time_limit: str = "02:00:00",
    wait: bool = True,
    job_name: str = None,
    extra_docker_args: str = "",
    extra_slurm_args: list = None,
) -> JobResult:
    """
    Execute Python code on a Slurm compute node inside a Docker container.
    
    Args:
        code: Python code to execute
        docker_image: Docker image (default: DOCKER_IMAGE)
        node: Specific node to run on (e.g., "cnode-55")
        nodes: Number of nodes to request
        time_limit: Slurm time limit
        wait: Whether to wait for job completion
        job_name: Custom job name
        extra_docker_args: Additional docker run arguments
        extra_slurm_args: Additional sbatch arguments
        
    Returns:
        JobResult with stdout, stderr, and metadata
    """
    docker_image = docker_image or DOCKER_IMAGE
    extra_slurm_args = extra_slurm_args or []
    
    job_token = secrets.token_hex(4)
    job_name = job_name or f"abhi_nb_{job_token}"
    docker_name = f"abhi_nb_docker_{job_token}"
    
    job_dir = SHARED_DIR / ".slurm_jobs" / job_token
    job_dir.mkdir(parents=True, exist_ok=True)
    
    code_file = job_dir / "run_script.py"
    code_file.write_text(code)
    
    log_file_pattern = LOG_DIR / f"{job_name}-%j.log"
    slurm_out_pattern = LOG_DIR / f"slurm-%j.out"
    
    volume_args = " ".join(f"-v {v}" for v in VOLUME_MOUNTS)
    
    container_code_path = str(code_file).replace("/shared/home/abhinav", "/maindir")
    
    docker_script = job_dir / "docker_run.sh"
    docker_script.write_text(f"""#!/bin/sh

DOCKER_NAME={docker_name}

sudo docker run --rm \\
    --device /dev/dri \\
    --device /dev/kfd \\
    --device /dev/infiniband \\
    --network host --ipc host \\
    --group-add video \\
    --cap-add SYS_PTRACE \\
    --security-opt seccomp=unconfined \\
    --privileged \\
    {volume_args} \\
    --shm-size 512G \\
    --name $DOCKER_NAME \\
    {extra_docker_args} \\
    {docker_image} \\
    python {container_code_path}
""")
    docker_script.chmod(0o755)
    
    # Create the sbatch script
    slurm_script = job_dir / "sbatch.sh"
    
    slurm_directives = [
        f"#SBATCH --job-name={job_name}",
        f"#SBATCH --output={slurm_out_pattern}",
        f"#SBATCH --nodes={nodes}",
        f"#SBATCH --time={time_limit}",
    ]
    
    if node:
        slurm_directives.append(f"#SBATCH --nodelist={node}")
    
    if SLURM_PARTITION:
        slurm_directives.append(f"#SBATCH --partition={SLURM_PARTITION}")
    
    if SLURM_ACCOUNT:
        slurm_directives.append(f"#SBATCH --account={SLURM_ACCOUNT}")
    
    for arg in extra_slurm_args:
        slurm_directives.append(f"#SBATCH {arg}")
    
    slurm_script.write_text(f"""#!/bin/sh
{chr(10).join(slurm_directives)}

echo "[launcher] Node: $(hostname)"
echo "[launcher] Job ID: $SLURM_JOBID"
scontrol show hostnames "$SLURM_JOB_NODELIST"

# Save node info
hostname > {job_dir}/node.txt
echo $SLURM_JOBID > {job_dir}/slurm_id.txt

# Run docker
srun --output={LOG_DIR}/{job_name}-$SLURM_JOBID.log --label {docker_script}
""")
    slurm_script.chmod(0o755)
    
    # Submit the job
    result = subprocess.run(
        ["sbatch", str(slurm_script)],
        capture_output=True,
        text=True,
        cwd=str(SHARED_DIR)
    )
    
    if result.returncode != 0:
        raise RuntimeError(f"Failed to submit job: {result.stderr}")
    
    slurm_job_id = result.stdout.strip().split()[-1]
    print(f"✓ Submitted job {slurm_job_id} (docker: {docker_name})")
    
    # Compute actual log file paths with job ID
    log_file = LOG_DIR / f"{job_name}-{slurm_job_id}.log"
    slurm_out = LOG_DIR / f"slurm-{slurm_job_id}.out"
    
    if not wait:
        return JobResult(
            job_id=slurm_job_id,
            stdout="",
            stderr="",
            return_value=None,
            success=True,
            node="",
            duration=0,
            log_file=str(log_file)
        )
    
    # Wait for job completion
    start_time = time.time()
    print("Waiting for job to complete...", end="", flush=True)
    
    while True:
        status = _get_job_status(slurm_job_id)
        if status in ["", "COMPLETED", "FAILED", "CANCELLED", "TIMEOUT"]:
            break
        print(".", end="", flush=True)
        time.sleep(3)
    
    duration = time.time() - start_time
    print(f" done! ({duration:.1f}s)")
    
    # Read outputs
    stdout = log_file.read_text() if log_file.exists() else ""
    stderr = slurm_out.read_text() if slurm_out.exists() else ""
    node_name = (job_dir / "node.txt").read_text().strip() if (job_dir / "node.txt").exists() else ""
    
    success = "FAILED" not in status and "CANCELLED" not in status
    
    return JobResult(
        job_id=slurm_job_id,
        stdout=stdout,
        stderr=stderr,
        return_value=None,
        success=success,
        node=node_name,
        duration=duration,
        log_file=str(log_file)
    )


def _get_job_status(job_id: str) -> str:
    """Get Slurm job status."""
    result = subprocess.run(
        ["squeue", "-j", job_id, "-h", "-o", "%T"],
        capture_output=True,
        text=True
    )
    return result.stdout.strip()


def gpu_run(code: str, **kwargs) -> JobResult:
    """Shorthand for running code (GPUs are always available in the container)."""
    return run_on_slurm(code, **kwargs)


def list_jobs(user: str = None) -> str:
    """List current Slurm jobs."""
    cmd = ["squeue", "-u", user or os.environ.get("USER", "")]
    result = subprocess.run(cmd, capture_output=True, text=True)
    return result.stdout


def cancel_job(job_id: str) -> None:
    """Cancel a Slurm job."""
    subprocess.run(["scancel", job_id])
    print(f"Cancelled job {job_id}")


def cleanup_docker(node: str, docker_name_filter: str = "abhi_nb_docker_") -> str:
    """
    Clean up Docker containers on a specific node.
    
    Args:
        node: Node to clean up (e.g., "cnode-54")
        docker_name_filter: Filter for container names
        
    Returns:
        Output from cleanup
    """
    cleanup_script = f"""#!/bin/sh
#SBATCH --job-name=cleanup_docker
#SBATCH --output={LOG_DIR}/cleanup-%j.out
#SBATCH --nodes=1
#SBATCH --nodelist={node}

srun bash -c '
  ids=$(sudo docker ps -aq --filter "name={docker_name_filter}")
  if [ -z "$ids" ]; then
    echo "[$(hostname)] no matching containers"
    exit 0
  fi
  echo "[$(hostname)] removing: $ids"
  sudo docker rm -f $ids
'
"""
    script_path = SHARED_DIR / ".slurm_jobs" / f"cleanup_{secrets.token_hex(4)}.sh"
    script_path.write_text(cleanup_script)
    
    result = subprocess.run(["sbatch", str(script_path)], capture_output=True, text=True)
    return result.stdout


def read_log(job_result: JobResult) -> str:
    """Read the full log file from a job."""
    log_path = Path(job_result.log_file)
    if log_path.exists():
        return log_path.read_text()
    return f"Log file not found: {job_result.log_file}"
