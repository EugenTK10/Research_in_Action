from pathlib import Path
import sys
import torch
import torch.nn as nn

REPO_ROOT = Path(__file__).resolve().parents[1]         # .../root
PKG_PARENT = REPO_ROOT / "rf-detr"                        # .../root/rfdetr  (parent of the real package)
sys.path.insert(0, str(PKG_PARENT))

import rfdetr
print("rfdetr __file__:", getattr(rfdetr, "__file__", None))  # should now point to .../root/rfdetr/rfdetr/__init__.py

# if your package __init__.py re-exports the classes, this works:
from rfdetr import RFDETRNano

abs_path = Path(__file__).parent.parent.resolve()

folder_path = abs_path / "data/mini"

import torch
import torch.nn as nn

def load_pretrained_circle_safe(model, ckpt_path, device="cpu"):
    # unwrap if a wrapper with `.model`
    if not isinstance(model, torch.nn.Module) and hasattr(model, "model") and isinstance(model.model, torch.nn.Module):
        model = model.model
    raw = torch.load(ckpt_path, map_location=device, weights_only=False)
    state = raw.get("model", raw)  # support both formats

    # 1) Drop known-incompatible head keys (4-d box heads in checkpoint)
    drop_prefixes = [
        "bbox_embed.",                         # decoder head
        "transformer.enc_out_bbox_embed.",     # encoder two-stage heads (ModuleList)
    ]
    filtered = {}
    for k, v in state.items():
        if any(k.startswith(p) for p in drop_prefixes):
            continue
        filtered[k] = v

    # 2) Extra safety: drop any key whose shape doesn't match
    model_state = model.state_dict()
    still_filtered = {}
    mismatched = []
    for k, v in filtered.items():
        if k in model_state and model_state[k].shape != v.shape:
            mismatched.append((k, tuple(v.shape), tuple(model_state[k].shape)))
            continue
        still_filtered[k] = v

    missing, unexpected = model.load_state_dict(still_filtered, strict=False)
    print(f"Loaded pretrained (safe). Dropped {len(state)-len(still_filtered)} incompatible tensors.")
    if mismatched:
        print("Shape-mismatched (dropped):")
        for k, s_ck, s_model in mismatched[:10]:
            print(f"  {k}: {s_ck} -> {s_model}")
        if len(mismatched) > 10:
            print("  ...")

    print("Missing keys (expected: circle heads, maybe class head if num_classes changed):", len(missing))
    print("Unexpected keys:", len(unexpected))

    # 3) Explicitly re-init the circle heads (good hygiene)
    with torch.no_grad():
        if hasattr(model, "bbox_embed"):
            last = model.bbox_embed.layers[-1]
            nn.init.xavier_uniform_(last.weight)
            nn.init.zeros_(last.bias)
        if getattr(model, "two_stage", False) and hasattr(model.transformer, "enc_out_bbox_embed"):
            for be in model.transformer.enc_out_bbox_embed:
                last = be.layers[-1]
                if last.out_features == 3:      # circle head
                    nn.init.xavier_uniform_(last.weight)
                    nn.init.zeros_(last.bias)


model_wrapper = RFDETRNano(pretrain_weights=None, bbox_reparam=False, two_stage=False)

# get the actual nn.Module
net = model_wrapper.model
if not isinstance(net, torch.nn.Module) and hasattr(net, "model"):
    net = net.model  # <-- this is the real LWDETR nn.Module     # nn.Module

#ckpt_path = "path/to/rfdetr_nano_pretrained.pth"
ckpt_path = Path("/mnt/d/University/Master/Year-1-Semester-2/RIA/Research_in_Action/test/checkpoints/rf-detr-nano.pth")


load_pretrained_circle_safe(net, ckpt_path, device="cpu")

# (Optional) warmup: freeze backbone+transformer for a few epochs
for n, p in net.named_parameters():
    if n.startswith("backbone") or n.startswith("transformer"):
        p.requires_grad = False

# train a short warmup, then unfreeze and fine-tune:
model_wrapper.train(
    bbox_reparam=False,
    two_stage=False,
    pretrain_weights=None,   
    dataset_dir=str(folder_path),
    epochs=1,
    batch_size=1,
    lr=1e-4,
    resolution=448,
    output_dir="output/circle_warmup",
    device="cpu",
    amp=False,
    run_test=False,
)

# 6) Unfreeze everything and continue fine-tuning
#for p in model.model.parameters():
#    p.requires_grad = True
#print("Unfroze backbone+transformer; fine-tuning all")

# Option A: continue training in the same run/output_dir (best if your wrapper supports resume)
"""
model.train(
    dataset_dir=str(folder_path),
    epochs=20,                # full fine-tune
    batch_size=2,
    grad_accum_steps=1,
    lr=5e-5,                  # lower lr for whole model
    resolution=448,
    output_dir="output/circle_finetune",
    early_stopping=False,
    device="cpu",
    amp=False,
    sync_bn=False,
    run_test=True             # optional eval at the end
)
"""
"""
model.train(
    dataset_dir=str(folder_path),   # or folder_path.as_posix()
    epochs=1,
    batch_size=1,
    grad_accum_steps=1,
    lr=1e-4,
    resolution=448,                 # ok; divisible by 56
    output_dir="output/overfit_one",
    early_stopping=False,
    device="cpu",     # explicit
    amp=False,        # avoids GradScaler warning on CPU
    sync_bn=False,    # no BN syncing on single-process CPU
 #   checkpoint_interval=1,
    run_test=False
)
"""
