# simulates a trigger: 10000 events arrive one by one, we time each inference
import platform
import time
import numpy as np
import onnxruntime as ort
import torch

from common import load_model, load_data

N = 10000
WARMUP = 1000

# one thread for both, so the comparison is fair
torch.set_num_threads(1)
opts = ort.SessionOptions()
opts.intra_op_num_threads = 1
opts.inter_op_num_threads = 1

X, _ = load_data()
events = [X[i % len(X)].reshape(1, -1).copy() for i in range(N)]

model = load_model()
sess = ort.InferenceSession("model.onnx", opts, providers=["CPUExecutionProvider"])


def run_torch(x):
    return model(torch.from_numpy(x)).item()


def run_onnx(x):
    return sess.run(None, {"features": x})[0][0]


def benchmark(fn):
    for x in events[:WARMUP]:
        fn(x)
    times = np.zeros(N)
    for i, x in enumerate(events):
        t0 = time.perf_counter_ns()
        fn(x)
        times[i] = (time.perf_counter_ns() - t0) / 1000  # microseconds
    return times


with torch.inference_mode():
    t_torch = benchmark(run_torch)
t_onnx = benchmark(run_onnx)

print("CPU:", platform.processor() or platform.machine())
print(f"{'runtime':14s}{'p50 (us)':>10s}{'p99 (us)':>10s}{'max (us)':>10s}")
for name, t in [("PyTorch", t_torch), ("ONNX Runtime", t_onnx)]:
    print(f"{name:14s}{np.percentile(t, 50):10.1f}{np.percentile(t, 99):10.1f}{t.max():10.1f}")
print(f"speedup p50: {np.median(t_torch) / np.median(t_onnx):.1f}x")
