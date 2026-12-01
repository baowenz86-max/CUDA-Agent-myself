#!/usr/bin/env python3
"""Probe task_0241's memcpy direction on the evaluation CUDA runtime."""
import ctypes
import ctypes.util
import json
import os
from pathlib import Path
import torch


def main():
    if not torch.cuda.is_available():
        raise RuntimeError('Run inside a GPU allocation with the verification Python')
    candidates = []
    # Prefer the runtime already loaded by PyTorch.
    maps = Path('/proc/self/maps')
    if maps.exists():
        candidates += sorted({line.split()[-1] for line in maps.read_text().splitlines()
                              if 'libcudart.so' in line and line.split()[-1].startswith('/')})
    home = Path(os.environ.get('CUDA_HOME', '/public/app/cuda/12.6'))
    candidates += [str(home / 'lib64/libcudart.so'), ctypes.util.find_library('cudart')]
    runtime = None
    for path in candidates:
        if not path:
            continue
        try:
            runtime = ctypes.CDLL(path)
            loaded = path
            break
        except OSError:
            pass
    if runtime is None:
        raise RuntimeError('Cannot locate libcudart')
    runtime.cudaMemcpyAsync.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t,
                                       ctypes.c_int, ctypes.c_void_p]
    runtime.cudaMemcpyAsync.restype = ctypes.c_int
    runtime.cudaGetErrorString.argtypes = [ctypes.c_int]
    runtime.cudaGetErrorString.restype = ctypes.c_char_p
    runtime.cudaGetLastError.restype = ctypes.c_int
    source = torch.tensor([0.1605274], device='cuda', dtype=torch.float32)
    destination = torch.full_like(source, -12345.0)
    stream = torch.cuda.current_stream()
    torch.cuda.synchronize()
    rows = []
    for label, kind in [('device_to_host_as_generated', 2), ('device_to_device_control', 3)]:
        destination.fill_(-12345.0)
        torch.cuda.synchronize()
        code = runtime.cudaMemcpyAsync(destination.data_ptr(), source.data_ptr(), source.element_size(),
                                       kind, stream.cuda_stream)
        message = runtime.cudaGetErrorString(code).decode()
        runtime.cudaGetLastError()  # Clear any error before the next PyTorch call.
        torch.cuda.synchronize()
        rows.append(dict(test=label, returncode=code, message=message,
                         source=source.item(), destination=destination.item()))
    print(json.dumps(dict(torch=torch.__version__, torch_cuda=torch.version.cuda,
                          gpu=torch.cuda.get_device_name(), runtime=loaded, results=rows), indent=2))


if __name__ == '__main__':
    main()
