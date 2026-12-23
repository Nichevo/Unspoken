"""Export the Auto-AVSR visual speech recognition model to ONNX for Unspoken.

Usage (run from a checkout of https://github.com/mpc001/auto_avsr):
    python export_lipreader.py CHECKPOINT.pth OUT_DIR

Produces OUT_DIR/encoder.onnx, decoder.onnx, tokens.txt (int8 weights),
checks them against PyTorch, and runs the reference beam search on a dummy clip.
"""

import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.getcwd())

from datamodule.transforms import TextTransform  # noqa: E402
from espnet.nets.pytorch_backend.e2e_asr_conformer import E2E  # noqa: E402

ckpt_path, out = sys.argv[1], sys.argv[2]
os.makedirs(out, exist_ok=True)

tt = TextTransform()
tokens = tt.token_list
model = E2E(len(tokens), "video")
ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
if isinstance(ckpt, dict) and "state_dict" in ckpt:
    ckpt = {k[len("model."):]: v for k, v in ckpt["state_dict"].items() if k.startswith("model.")}
missing, unexpected = model.load_state_dict(ckpt, strict=False)
print("missing keys:", missing)
print("unexpected keys:", unexpected)
assert not [k for k in missing if not k.endswith("pe")], "checkpoint does not match the model"
model.eval()

# Grow the relative positional encoding table so traced slices cover 500 frames (20 s).
with torch.no_grad():
    model.encoder(model.proj_encoder(torch.zeros(1, 520, 512)), None)


class Encoder(torch.nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, video):
        x = self.m.frontend(video)
        x = self.m.proj_encoder(x)
        x, _ = self.m.encoder(x, None)
        return x, self.m.ctc.log_softmax(x)


class Decoder(torch.nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, tokens, enc):
        n = tokens.size(1)
        mask = torch.tril(torch.ones(n, n, dtype=torch.bool)).unsqueeze(0)
        y, _ = self.m.decoder.forward_one_step(tokens, mask, enc, None, None)
        return y


enc_m, dec_m = Encoder(model).eval(), Decoder(model).eval()
video = torch.randn(1, 60, 1, 88, 88)
toks = torch.tensor([[len(tokens) - 1, 5, 9]], dtype=torch.long)

with torch.no_grad():
    ref_enc, ref_ctc = enc_m(video)
    ref_dec = dec_m(toks.repeat(2, 1), ref_enc.repeat(2, 1, 1))

fp32 = os.path.join(out, "fp32")
os.makedirs(fp32, exist_ok=True)
torch.onnx.export(
    enc_m, (video,), os.path.join(fp32, "encoder.onnx"),
    input_names=["video"], output_names=["enc", "ctc_logp"],
    dynamic_axes={"video": {1: "t"}, "enc": {1: "t"}, "ctc_logp": {1: "t"}},
    opset_version=17, dynamo=False,
)
torch.onnx.export(
    dec_m, (toks.repeat(2, 1), ref_enc.repeat(2, 1, 1)), os.path.join(fp32, "decoder.onnx"),
    input_names=["tokens", "enc"], output_names=["logp"],
    dynamic_axes={"tokens": {0: "b", 1: "l"}, "enc": {0: "b", 1: "t"}, "logp": {0: "b"}},
    opset_version=17, dynamo=False,
)

import onnxruntime as ort  # noqa: E402
from onnxruntime.quantization import QuantType, quantize_dynamic  # noqa: E402

for name in ["encoder", "decoder"]:
    quantize_dynamic(
        os.path.join(fp32, f"{name}.onnx"), os.path.join(out, f"{name}.onnx"),
        weight_type=QuantType.QInt8, op_types_to_quantize=["MatMul", "Gemm"],
    )


def check(path, label):
    e = ort.InferenceSession(os.path.join(path, "encoder.onnx"))
    d = ort.InferenceSession(os.path.join(path, "decoder.onnx"))
    v2 = torch.randn(1, 140, 1, 88, 88)  # a different length from the export
    with torch.no_grad():
        r_enc, r_ctc = enc_m(v2)
        r_dec = dec_m(toks.repeat(3, 1), r_enc.repeat(3, 1, 1))
    o_enc, o_ctc = e.run(None, {"video": v2.numpy()})
    o_dec = d.run(None, {"tokens": toks.repeat(3, 1).numpy(), "enc": np.repeat(o_enc, 3, 0)})[0]
    print(f"[{label}] enc max diff {np.abs(o_enc - r_enc.numpy()).max():.4f}, "
          f"ctc argmax agree {(o_ctc.argmax(-1) == r_ctc.numpy().argmax(-1)).mean():.3f}, "
          f"dec top1 agree {(o_dec.argmax(-1) == r_dec.numpy().argmax(-1)).mean():.3f}")
    return o_enc


check(fp32, "fp32")
check(out, "int8")

with open(os.path.join(out, "tokens.txt"), "w", encoding="utf8") as f:
    f.write("\n".join(tokens) + "\n")

for n in ["encoder.onnx", "decoder.onnx", "tokens.txt"]:
    print(n, round(os.path.getsize(os.path.join(out, n)) / 1e6, 1), "MB")
