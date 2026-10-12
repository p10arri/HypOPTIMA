import torch
import torch.nn.functional as F

paths = [
    "results/HypViT_RegGW_v2/pretrain/pretrain/models/best_model.pt",
    "results/HypViT_RegGW_v2/pretrain/pretrain/models/latest_model.pt",
    "results/HypViT_RegCovariance_v2/pretrain/pretrain/models/best_model.pt",
    "results/HypViT_v2/pretrain/pretrain/models/best_model.pt",
    "results/EucViT_RegCovariance_v2/EucViT_RegCovariance_v2_LINEVAL_normal_LR1e-3/linear_eval/linear_eval/models/best_model.pt",
    "results/SphViT_RegCovariance_v2/SphViT_RegCovariance_v2_LINEVAL_normal_LR1e-3/linear_eval/linear_eval/models/best_model.pt",
]

for path in paths:
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    state = ckpt.get("model_state_dict", ckpt)
    print(f"\n{path}  (epoch {ckpt.get('epoch')})")
    found = False
    for k, v in state.items():
        if "isp_c" in k:
            print(f"  {k}: isp_c={v.item():.4f}  ->  c = softplus = {F.softplus(v).item():.4f}")
            found = True
    if not found:
        print("  no isp_c in state dict (curvature not stored as a parameter)")
    # code version the run was trained with
    cfg = ckpt.get("config", {})
    print("  config curvature:", cfg.get("space", {}).get("curvature"))