"""export_edgesam.py: turns EdgeSAM's weights into the two ONNX files Frame Tint can use for object outlines (run on a PC).

    git clone https://github.com/chongzhou96/EdgeSAM
    pip install torch torchvision timm yacs onnx onnxscript numpy
    python tools/export_edgesam.py --code EdgeSAM --weights edge_sam_3x.pth --out edgesam

writes edgesam-encoder.onnx and edgesam-decoder.onnx. Copy both to ~/.local/share/frametint/models/ on the headset and set
FT_THINGS_MODEL=edgesam-encoder.onnx.

EdgeSAM (code and weights) is under the S-Lab License 1.0: NON-COMMERCIAL use only. That is why neither the weights nor
these exported files are part of this repository.
"""

import argparse
import importlib.abc
import importlib.machinery
import sys

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--code", required=True, help="folder of the EdgeSAM code")
ap.add_argument("--weights", help="edge_sam.pth or edge_sam_3x.pth (without it: random weights, only good for timing)")
ap.add_argument("--width", type=int, default=384, help="picture width, a multiple of 128 (height is 3/4 of it)")
ap.add_argument("--out", default="edgesam", help="start of the output file names")
args = ap.parse_args()

import torch
import torch.nn as nn

class TrainingOnly(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    """Empty stand-ins for the big detection libraries that EdgeSAM imports but only uses for training."""

    def find_spec(self, name, path, target=None):
        if name.split(".")[0] in ("mmdet", "mmengine", "mmcv", "projects", "loralib", "kornia"):
            return importlib.machinery.ModuleSpec(name, self, is_package=True)
        return None

    def exec_module(self, module):
        def stand_in(attr):
            if attr.startswith("__"):
                raise AttributeError(attr)
            return type(attr, (nn.Module,), {})

        module.__getattr__ = stand_in


sys.meta_path.append(TrainingOnly())
sys.path.insert(0, args.code)
from edge_sam.build_sam import build_edge_sam  # noqa: E402

W, H = args.width, args.width * 3 // 4
assert W % 128 == 0 and W <= 1024, "--width must be a multiple of 128, up to 1024"
sam = build_edge_sam(upsample_mode="bilinear")
if args.weights:
    state = torch.load(args.weights, map_location="cpu", weights_only=True)
    missing, extra = sam.load_state_dict(state, strict=False)
    assert not missing, f"weights do not fit: {missing[:5]}"
sam.eval()


class Encoder(nn.Module):
    """Gray picture (1, 1, H, W), 0..1 -> image features (1, 256, H/16, W/16)."""

    def __init__(self):
        super().__init__()
        self.net = sam.image_encoder
        self.register_buffer("mean", sam.pixel_mean.view(1, 3, 1, 1).clone())
        self.register_buffer("std", sam.pixel_std.view(1, 3, 1, 1).clone())

    def forward(self, gray):
        return self.net((gray.expand(-1, 3, -1, -1) * 255.0 - self.mean) / self.std)


class Decoder(nn.Module):
    """Features + n single points (n, 2), 0..1 -> n x 4 mask logits at 1/4 picture size, and their estimated quality."""

    def __init__(self):
        super().__init__()
        self.pe = sam.prompt_encoder
        self.net = sam.mask_decoder
        # EdgeSAM only knows 1024 x 1024 pictures. A smaller one is presented as the top left corner of such a picture:
        # that keeps the distance between neighboring positions as learned. (Stretching the positions over the small
        # picture instead made most masks wrong: 2-84% overlap with the original's at 384 px, instead of 91-95%.)
        self.register_buffer("grid", self.pe.pe_layer((64, 64))[:, : H // 16, : W // 16].unsqueeze(0).detach().clone())
        self.register_buffer("corner", torch.tensor([W / 1024, H / 1024]))

    def forward(self, features, points):
        point = self.pe.pe_layer._pe_encoding(points * self.corner) + self.pe.point_embeddings[1].weight
        none = self.pe.not_a_point_embed.weight.expand(points.shape[0], -1)
        tokens = torch.stack([point, none], 1)
        dense = self.pe.no_mask_embed.weight.reshape(1, -1, 1, 1)
        n = points.shape[0]
        out = torch.cat([self.net.iou_token.weight, self.net.mask_tokens.weight], 0).unsqueeze(0).expand(n, -1, -1)
        tokens = torch.cat([out, tokens], 1)
        c, h, w = features.shape[1:]
        hs, src = self.net.transformer((features + dense).expand(n, -1, -1, -1), self.grid.expand(n, -1, -1, -1), tokens, None)
        up = self.net.output_upscaling(src.transpose(1, 2).reshape(n, c, h, w))
        k = self.net.num_mask_tokens
        hyper = torch.stack([self.net.output_hypernetworks_mlps[i](hs[:, 1 + i]) for i in range(k)], 1)
        masks = (hyper @ up.flatten(2)).reshape(n, k, h * 4, w * 4)
        return masks, self.net.iou_prediction_head(hs[:, 0])


def export(model, inputs, path, names, outputs, dynamic=None):
    torch.onnx.export(model, inputs, path, input_names=names, output_names=outputs, opset_version=17, dynamic_axes=dynamic, dynamo=False)
    print("wrote", path)


with torch.no_grad():
    enc, dec = Encoder().eval(), Decoder().eval()
    features = enc(torch.rand(1, 1, H, W))
    export(enc, (torch.rand(1, 1, H, W),), args.out + "-encoder.onnx", ["gray"], ["features"])
    export(dec, (features, torch.rand(48, 2)), args.out + "-decoder.onnx", ["features", "points"], ["masks", "quality"],
           {"points": {0: "n"}, "masks": {0: "n"}, "quality": {0: "n"}})
