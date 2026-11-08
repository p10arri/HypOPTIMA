# ADD ── run in your env (needs torch + geoopt + this repo on PYTHONPATH)
# python -m experiments.category_discovery.cd_src.test_hypselex_smoke
import torch
from src.utils.enums import Space
from experiments.category_discovery.selex_src.selex_losses import (
    HypSelExLoss, info_nce_logits, LabelSmoothingLoss, pairwise_similarity,
)

B, D, K = 8, 32, 10
torch.manual_seed(0)

for space in [Space.EUCLIDEAN, Space.HYPERBOLIC, Space.SPHERICAL]:
    loss_fn = HypSelExLoss(
        space=space, curvature=0.05, n_epochs=200, temperature=1.0,
        sup_con_weight=0.35, hyper_start_epoch=0, hyper_end_epoch=200,
        hyper_max_weight=1.0,
    )
    proj = torch.randn(2 * B, D, requires_grad=True)
    if space == Space.HYPERBOLIC:
        proj = (proj / proj.norm(dim=1, keepdim=True) * 0.5).detach().requires_grad_(True)
    mask_lab = torch.zeros(B, dtype=torch.bool); mask_lab[: B // 2] = True
    labels = torch.randint(0, 3, (B,))
    confusion = torch.rand(2 * B, 2 * B)
    # proto labels are SINGLE-COPY length B (SupCon consumes [B,2,D] stacks)
    proto_labels = [torch.randint(0, K, (B,)), torch.randint(0, K // 2, (B,))]

    loss, stats = loss_fn(proj, mask_lab, labels, confusion, proto_labels, epoch=100)
    assert loss.ndim == 0 and torch.isfinite(loss), (space, loss)
    loss.backward()
    assert proj.grad is not None and torch.isfinite(proj.grad).all()
    print(f"[{space.value}] loss={loss.item():.4f} "
          f"angle={stats['loss/angle']:.4f} dist={stats['loss/distance']:.4f} "
          f"lam={stats['hypselex/lambda_distance']:.2f} OK")

# lambda ramp monotonicity
lf = HypSelExLoss(Space.EUCLIDEAN, 0.05, 200, hyper_start_epoch=20, hyper_end_epoch=120)
assert lf._lambda_distance(10) == 0.0
assert lf._lambda_distance(200) == 1.0
assert lf._lambda_distance(70) > lf._lambda_distance(40)
print("lambda ramp OK")
print("ALL SMOKE TESTS PASSED")