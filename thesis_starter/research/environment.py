import importlib.metadata
import platform
import shutil
import subprocess
import sys


def software():
    packages = ("torch", "transformers", "peft", "accelerate", "huggingface-hub",
                "tokenizers", "safetensors", "numpy")
    return {name: importlib.metadata.version(name) for name in packages}


def device_report():
    import torch

    gpu = shutil.which("nvidia-smi")
    driver = subprocess.check_output([gpu, "--query-gpu=name,driver_version,memory.total",
                                     "--format=csv,noheader"], text=True).strip() if gpu else None
    report = dict(executable=sys.executable, python=sys.version, os=platform.platform(),
                  packages=software(), torch_cuda=torch.version.cuda, nvidia_smi=driver,
                  cuda_available=torch.cuda.is_available(), cuda_backward=False)
    if torch.cuda.is_available():
        x = torch.randn(128, 128, device="cuda", requires_grad=True)
        (x @ x.T).mean().backward()
        torch.cuda.synchronize()
        report.update(device=torch.cuda.get_device_name(), capability=torch.cuda.get_device_capability(),
                      bf16=torch.cuda.is_bf16_supported(), cuda_backward=bool(x.grad.isfinite().all()))
        if not report["cuda_backward"]:
            raise RuntimeError("CUDA backward returned a nonfinite gradient")
    return report


def save_environment(directory):
    from .artifacts import write_json

    report = device_report()
    write_json(directory / "environment.json", report)
    freeze = subprocess.check_output([sys.executable, "-m", "pip", "freeze", "--all"], text=True)
    (directory / "requirements.lock.txt").write_text(freeze, encoding="utf-8")
    return report


def doctor(config):
    from .artifacts import now, write_json

    report = device_report()
    report["pip_check"] = subprocess.check_output([sys.executable, "-m", "pip", "check"],
                                                  text=True).strip()
    if config.sft.device == "cuda" and not report["cuda_backward"]:
        raise RuntimeError("The configured CUDA device did not pass the matrix backward probe")
    report["checked_at_utc"] = now()
    write_json(config.work_root / "reports" / "doctor.json", report)
    return report
