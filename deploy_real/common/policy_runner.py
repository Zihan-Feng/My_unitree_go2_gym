"""统一策略推理后端：自动按模型扩展名加载 ONNX Runtime (.onnx) 或 PyTorch TorchScript (.pt)。

Jetson Orin 上优先使用 .onnx（仅需 onnxruntime + numpy，无需安装 PyTorch）；
若有 PyTorch 环境也可直接加载 policy_dwaq.pt。
"""
import os
import time
import numpy as np


class PolicyRunner:
    def __init__(self, model_path: str, input_dim: int = 324, output_dim: int = 12):
        self.model_path = os.path.abspath(model_path)
        self.input_dim = int(input_dim)
        self.output_dim = int(output_dim)
        self.backend = None
        self._ort_session = None
        self._ort_input_name = None
        self._ort_output_name = None
        self._torch = None
        self._torch_model = None

        if not os.path.isfile(self.model_path):
            raise FileNotFoundError(f"策略模型文件不存在: {self.model_path}")

        ext = os.path.splitext(self.model_path)[1].lower()
        if ext == ".onnx":
            self._load_onnx()
        elif ext in (".pt", ".jit"):
            self._load_torchscript()
        else:
            raise ValueError(f"不支持的模型后缀 '{ext}'（仅支持 .onnx / .pt / .jit）")

    def _load_onnx(self):
        try:
            import onnxruntime as ort
        except ImportError as exc:
            raise ImportError(
                "加载 .onnx 需要 onnxruntime。请安装:\n"
                "  pip install onnxruntime\n"
                "或通过 --model 指定 policy_dwaq.pt 改用 TorchScript 后端。"
            ) from exc

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 2
        opts.inter_op_num_threads = 1
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        self._ort_session = ort.InferenceSession(
            self.model_path, sess_options=opts, providers=["CPUExecutionProvider"]
        )
        inp = self._ort_session.get_inputs()[0]
        out = self._ort_session.get_outputs()[0]
        self._ort_input_name = inp.name
        self._ort_output_name = out.name
        self.backend = "onnxruntime"

    def _load_torchscript(self):
        try:
            import torch
        except ImportError as exc:
            raise ImportError(
                "加载 .pt/.jit 需要 PyTorch。在 Jetson 上推荐直接使用 .onnx + onnxruntime。"
            ) from exc

        torch.set_num_threads(2)
        self._torch = torch
        self._torch_model = torch.jit.load(self.model_path, map_location="cpu")
        self._torch_model.eval()
        self.backend = "torchscript"

    def infer(self, obs_history: np.ndarray) -> np.ndarray:
        """输入 shape=(324,) 或 (1, 324) 的 float32 数组，返回 shape=(12,) float32 action。"""
        arr = np.asarray(obs_history, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        if arr.shape != (1, self.input_dim):
            raise ValueError(
                f"策略输入维度错误: 期望 (1, {self.input_dim})，实际 {arr.shape}"
            )

        if self.backend == "onnxruntime":
            out = self._ort_session.run(
                [self._ort_output_name], {self._ort_input_name: arr}
            )[0]
            return np.asarray(out, dtype=np.float32).reshape(self.output_dim)

        with self._torch.no_grad():
            tensor_in = self._torch.from_numpy(arr)
            out = self._torch_model(tensor_in).cpu().numpy()
        return np.asarray(out, dtype=np.float32).reshape(self.output_dim)

    def benchmark(self, iters: int = 50) -> float:
        """返回单次 CPU 推理平均耗时（毫秒）。"""
        dummy = np.zeros((1, self.input_dim), dtype=np.float32)
        self.infer(dummy)  # warmup
        t0 = time.perf_counter()
        for _ in range(iters):
            self.infer(dummy)
        return (time.perf_counter() - t0) * 1000.0 / iters
