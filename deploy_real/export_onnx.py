#!/usr/bin/env python3
"""将导出的 TorchScript 策略 (policy_dwaq.pt) 转换为 ONNX 并做数值精度校验。

用法:
    python deploy_real/export_onnx.py
    python deploy_real/export_onnx.py \
        --input logs/go2_stand/exported/policies/policy_dwaq.pt \
        --output logs/go2_stand/exported/policies/policy_dwaq.onnx \
        --num-samples 100
"""
import argparse
import os
import sys
import numpy as np
import torch


def export_to_onnx(
    pt_path: str,
    onnx_path: str,
    input_dim: int = 324,
    opset: int = 13,
    num_samples: int = 100,
) -> float:
    if not os.path.isfile(pt_path):
        raise FileNotFoundError(f"TorchScript 模型不存在: {pt_path}")

    os.makedirs(os.path.dirname(os.path.abspath(onnx_path)), exist_ok=True)

    model = torch.jit.load(pt_path, map_location="cpu")
    model.eval()

    dummy = torch.zeros(1, input_dim, dtype=torch.float32)
    with torch.no_grad():
        ref_zero = model(dummy).cpu().numpy()
    if ref_zero.shape != (1, 12) or not np.all(np.isfinite(ref_zero)):
        raise RuntimeError(f"TorchScript 输出异常: shape={ref_zero.shape}")

    torch.onnx.export(
        model,
        dummy,
        onnx_path,
        export_params=True,
        opset_version=opset,
        do_constant_folding=True,
        input_names=["obs_history"],
        output_names=["action"],
        dynamic_axes={"obs_history": {0: "batch"}, "action": {0: "batch"}},
    )
    file_size = os.path.getsize(onnx_path)
    print(f"[OK] 已导出 ONNX: {onnx_path} ({file_size / 1024:.1f} KB, opset={opset})")

    # 若本机已安装 onnxruntime，自动跑随机 + 边界样本数值对拍
    try:
        import onnxruntime as ort
    except ImportError:
        print(
            "[WARN] 本机未安装 onnxruntime，跳过本地 ORT 数值对拍；"
            "请在 Jetson 上用 `--check` 验证。"
        )
        return float("nan")

    sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name
    out_name = sess.get_outputs()[0].name

    rng = np.random.default_rng(42)
    test_inputs = [
        np.zeros((1, input_dim), dtype=np.float32),
        rng.uniform(-5.0, 5.0, size=(num_samples, input_dim)).astype(np.float32),
    ]
    max_abs_err = 0.0
    for arr in test_inputs:
        with torch.no_grad():
            y_pt = model(torch.from_numpy(arr)).cpu().numpy()
        y_ort = sess.run([out_name], {in_name: arr})[0]
        err = float(np.max(np.abs(y_pt - y_ort)))
        max_abs_err = max(max_abs_err, err)

    print(
        f"[VERIFY] TorchScript vs ONNXRuntime ({num_samples + 1} samples): "
        f"max_abs_err = {max_abs_err:.3e}"
    )
    if max_abs_err > 1e-4:
        raise RuntimeError(f"ONNX 导出数值误差超标: {max_abs_err:.3e} > 1e-4")
    return max_abs_err


def main():
    parser = argparse.ArgumentParser(description="Export policy_dwaq.pt to ONNX")
    parser.add_argument(
        "--input",
        default="logs/go2_stand/exported/policies/policy_dwaq.pt",
        help="输入 TorchScript (.pt) 路径",
    )
    parser.add_argument(
        "--output",
        default="logs/go2_stand/exported/policies/policy_dwaq.onnx",
        help="输出 ONNX (.onnx) 路径",
    )
    parser.add_argument("--input-dim", type=int, default=324)
    parser.add_argument("--opset", type=int, default=13)
    parser.add_argument("--num-samples", type=int, default=100)
    args = parser.parse_args()
    export_to_onnx(
        args.input,
        args.output,
        input_dim=args.input_dim,
        opset=args.opset,
        num_samples=args.num_samples,
    )


if __name__ == "__main__":
    main()
