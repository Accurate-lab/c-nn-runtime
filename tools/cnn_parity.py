"""Export trained PyTorch weights to .nnckpt and compare inference with our runtime.

Development-only dependencies: torch, numpy. Run with the Python environment
that has PyTorch; this script is not part of the C runtime or CTest.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import struct
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
WORKSPACE = ROOT.parent
DEFAULT_TORCH = WORKSPACE / "cnn-pycharm-baseline" / "artifacts" / "model_final.pt"
DEFAULT_NNCKPT = ROOT / "reference" / "cnn_baseline.nnckpt"
DEFAULT_DATA = ROOT / "data" / "MNIST" / "raw"

# Graph node index in examples/cnn_mnist_eval.cpp -> checkpoint parameter name.
WEIGHT_MAP = [
    ("node0.weight", "conv1.weight"),
    ("node0.bias", "conv1.bias"),
    ("node3.weight", "conv2.weight"),
    ("node3.bias", "conv2.bias"),
    ("node8.weight", "fc.weight"),
    ("node8.bias", "fc.bias"),
]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_model(torch_ckpt: Path):
    sys.path.insert(0, str(torch_ckpt.parents[1]))
    from main import MnistCNN

    checkpoint = torch.load(torch_ckpt, map_location="cpu", weights_only=True)
    model = MnistCNN(dropout=checkpoint["config"]["dropout"])
    incompatible = model.load_state_dict(checkpoint["state_dict"], strict=True)
    if incompatible.missing_keys or incompatible.unexpected_keys:
        raise RuntimeError("cannot load PyTorch state_dict strictly")
    model.eval()
    return model, checkpoint


def export(torch_ckpt: Path, out_path: Path) -> None:
    _, checkpoint = load_model(torch_ckpt)
    state = checkpoint["state_dict"]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("wb") as f:
        f.write(b"NNCHKPT1")
        f.write(struct.pack("<II", 1, len(WEIGHT_MAP)))
        for c_name, torch_name in WEIGHT_MAP:
            tensor = state[torch_name].detach().cpu().contiguous().to(torch.float32)
            name = c_name.encode("ascii")
            shape = tuple(int(d) for d in tensor.shape)
            f.write(struct.pack("<I", len(name)))
            f.write(name)
            f.write(struct.pack("<I", len(shape)))
            f.write(struct.pack("<" + "I" * len(shape), *shape))
            f.write(struct.pack("<I", tensor.numel()))
            f.write(tensor.numpy().astype("<f4", copy=False).tobytes())
    print(f"EXPORTED {out_path} bytes={out_path.stat().st_size} sha256={sha256(out_path)}")
    total = sum(state[name].numel() for _, name in WEIGHT_MAP)
    print(f"PARAMETERS {total}")


def read_idx_images(path: Path) -> np.ndarray:
    data = path.read_bytes()
    magic, count, rows, cols = struct.unpack(">IIII", data[:16])
    if magic != 2051 or rows != 28 or cols != 28:
        raise ValueError("unexpected IDX image header")
    return np.frombuffer(data, dtype=np.uint8, offset=16).reshape(count, rows, cols).copy()


def read_idx_labels(path: Path) -> np.ndarray:
    data = path.read_bytes()
    magic, count = struct.unpack(">II", data[:8])
    if magic != 2049:
        raise ValueError("unexpected IDX label header")
    return np.frombuffer(data, dtype=np.uint8, offset=8, count=count).copy()


def torch_logits(model, images: np.ndarray, batch: int = 100) -> np.ndarray:
    x = torch.from_numpy(np.ascontiguousarray(images)).to(torch.float32).div_(255.0).unsqueeze_(1)
    chunks = []
    with torch.inference_mode():
        for start in range(0, len(x), batch):
            chunks.append(model(x[start : start + batch]).cpu().numpy())
    return np.concatenate(chunks).astype(np.float32)


def compare(torch_ckpt: Path, c_logits_path: Path, data_dir: Path, report_path: Path | None) -> None:
    model, _ = load_model(torch_ckpt)
    labels = read_idx_labels(data_dir / "t10k-labels.idx1-ubyte").astype(np.int64)
    images = read_idx_images(data_dir / "t10k-images.idx3-ubyte")
    if len(labels) != 10000 or len(images) != 10000:
        raise ValueError("expected 10,000 test samples")
    reference = torch_logits(model, images)
    ours = np.fromfile(c_logits_path, dtype="<f4").reshape(10000, 10)
    if not np.isfinite(ours).all():
        raise ValueError("C logits contain NaN or Inf")
    abs_diff = np.abs(ours - reference)
    ref_pred = reference.argmax(axis=1)
    c_pred = ours.argmax(axis=1)
    result = {
        "torch_version": torch.__version__,
        "torch_checkpoint_sha256": sha256(torch_ckpt),
        "c_checkpoint_sha256": sha256(DEFAULT_NNCKPT),
        "c_logits_sha256": sha256(c_logits_path),
        "samples": 10000,
        "torch_correct": int((ref_pred == labels).sum()),
        "c_correct": int((c_pred == labels).sum()),
        "torch_accuracy_percent": float((ref_pred == labels).mean() * 100),
        "c_accuracy_percent": float((c_pred == labels).mean() * 100),
        "prediction_disagreements": int((ref_pred != c_pred).sum()),
        "max_abs_logit_error": float(abs_diff.max()),
        "mean_abs_logit_error": float(abs_diff.mean()),
        "max_rel_logit_error": float((abs_diff / np.maximum(np.abs(reference), 1e-6)).max()),
        "allclose_atol_1e-4": bool(np.allclose(ours, reference, rtol=0, atol=1e-4)),
    }
    print(json.dumps(result, indent=2, ensure_ascii=False))
    if report_path is not None:
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    if result["c_correct"] != 9914 or result["torch_correct"] != 9914 or result["prediction_disagreements"] != 0:
        raise SystemExit("parity target not met")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    p_export = sub.add_parser("export")
    p_export.add_argument("--torch-checkpoint", type=Path, default=DEFAULT_TORCH)
    p_export.add_argument("--out", type=Path, default=DEFAULT_NNCKPT)
    p_compare = sub.add_parser("compare")
    p_compare.add_argument("--torch-checkpoint", type=Path, default=DEFAULT_TORCH)
    p_compare.add_argument("--data-dir", type=Path, default=DEFAULT_DATA)
    p_compare.add_argument("--c-logits", type=Path, required=True)
    p_compare.add_argument("--report", type=Path, default=None)
    args = parser.parse_args()
    if args.command == "export":
        export(args.torch_checkpoint, args.out)
    else:
        compare(args.torch_checkpoint, args.c_logits, args.data_dir, args.report)


if __name__ == "__main__":
    main()
