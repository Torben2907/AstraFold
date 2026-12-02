import copy
import random

import torch
import torch.nn.functional as F
from test_utils import load_example_batch
from torch import Tensor

from astrafold.config.hydra_schema import HydraConfig
from astrafold.data.base_pairs import MASK, random_mask_tokens
from astrafold.data.interpolant import Interpolant
from astrafold.models.flow_model import FlowModel
from astrafold.models.flow_module import FlowModule


def test_shapes(config: HydraConfig):
    batch = load_example_batch(config)
    B, N = batch["pair_tokens"].size()

    interpolant = Interpolant(config.interpolant)
    interpolant.set_device(batch["pair_tokens"].device)
    model = FlowModel(config.model)
    noisy_batch = interpolant.corrupt_batch(batch)

    masked_tokens, token_mask = random_mask_tokens(
        noisy_batch["pair_tokens"], noisy_batch["res_mask"]
    )

    noisy_batch["pair_tokens"] = masked_tokens
    noisy_batch["token_mask"] = token_mask

    output: dict[str, Tensor] = model(noisy_batch)

    assert output["pred_trans"].shape == (B, N, 3)
    assert output["pred_rotmats"].shape == (B, N, 3, 3)
    assert output["pred_torsions"].shape == (B, N, 9, 2)
    assert output["token_logits"].shape == (B, N, N + 1)


def test_losses_are_not_NaN(config: HydraConfig):
    batch = load_example_batch(config)
    flow_module = FlowModule(config)
    noisy_batch = flow_module.corrupt_batch(batch)

    losses, _ = flow_module.model_step(noisy_batch)

    for k, v in losses.items():
        assert not torch.isnan(v).any(), f"{k} contains NaN values"


def test_self_conditioning_pass_sees_masked_tokens(config: HydraConfig, monkeypatch):
    cfg = copy.deepcopy(config)
    cfg.interpolant.self_condition = True
    batch = load_example_batch(cfg)
    flow_module = FlowModule(cfg)
    flow_module.log = lambda *args, **kwargs: None
    monkeypatch.setattr(random, "random", lambda: 1.0)  # always self-condition

    seen_tokens: list[Tensor] = []
    flow_module.model.register_forward_pre_hook(
        lambda module, args: seen_tokens.append(args[0]["pair_tokens"].clone())
    )
    flow_module.training_step(batch, 0)

    # Both the self-conditioning pass and the main pass get the same masked tokens,
    # never the ground truth.
    sc_tokens, main_tokens = seen_tokens
    assert torch.equal(sc_tokens, main_tokens)
    assert (sc_tokens == MASK).any()
    assert not torch.equal(sc_tokens, batch["pair_tokens"])


def _with_distogram(config: HydraConfig) -> HydraConfig:
    cfg = copy.deepcopy(config)
    cfg.model.distogram_num_bins = 48
    return cfg


def test_distogram_logits_are_symmetric(config: HydraConfig):
    config = _with_distogram(config)
    batch = load_example_batch(config)
    B, N = batch["pair_tokens"].size()
    flow_module = FlowModule(config)
    noisy_batch = flow_module.corrupt_batch(batch)

    output = flow_module.model(noisy_batch)

    num_bins = config.model.distogram_num_bins
    logits = output["distogram_logits"]
    assert logits.shape == (B, N, N, num_bins)
    assert torch.allclose(logits, logits.transpose(1, 2))


def test_distogram_loss_enters_total_loss(config: HydraConfig):
    config = _with_distogram(config)
    batch = load_example_batch(config)
    flow_module = FlowModule(config)
    noisy_batch = flow_module.corrupt_batch(batch)

    losses, _ = flow_module.model_step(noisy_batch)
    mean_losses = {k: v.mean() for k, v in losses.items()}

    assert (losses["distogram_loss"] > 0).all()
    without = copy.deepcopy(config)
    without.experiment.training.distogram_loss_weight = 0.0
    flow_module._exp_cfg = without.experiment
    total_without = flow_module._total_loss(mean_losses)
    flow_module._exp_cfg = config.experiment
    total_with = flow_module._total_loss(mean_losses)
    weight = config.experiment.training.distogram_loss_weight
    assert torch.allclose(
        total_with - total_without, weight * mean_losses["distogram_loss"]
    )


def test_distogram_loss_is_low_for_the_true_distances(config: HydraConfig):
    config = _with_distogram(config)
    batch = load_example_batch(config)
    flow_module = FlowModule(config)
    model_cfg = config.model
    num_bins = model_cfg.distogram_num_bins
    trans_1 = batch["trans_1"]
    edges = torch.linspace(
        model_cfg.distogram_min, model_cfg.distogram_max, num_bins - 1
    )
    target = torch.bucketize(torch.cdist(trans_1, trans_1), edges)
    perfect = F.one_hot(target, num_bins).float() * 100.0
    uniform = torch.zeros_like(perfect)

    res_mask = batch["res_mask"]
    assert flow_module._distogram_loss(perfect, trans_1, res_mask).max() < 1e-3
    expected = torch.log(torch.tensor(float(num_bins)))
    assert torch.allclose(
        flow_module._distogram_loss(uniform, trans_1, res_mask), expected
    )


def test_no_distogram_head_without_bins(config: HydraConfig):
    cfg = copy.deepcopy(config)
    cfg.model.distogram_num_bins = 0
    batch = load_example_batch(cfg)
    flow_module = FlowModule(cfg)
    noisy_batch = flow_module.corrupt_batch(batch)

    losses, output = flow_module.model_step(noisy_batch)

    assert flow_module.model.distogram_head is None
    assert "distogram_logits" not in output
    assert (losses["distogram_loss"] == 0).all()


def test_finetune_loads_checkpoint_without_distogram_head(
    config: HydraConfig, tmp_path
):
    from train import _load_finetune_weights

    config = _with_distogram(config)
    old_cfg = copy.deepcopy(config)
    old_cfg.model.distogram_num_bins = 0
    old = FlowModule(old_cfg)
    path = tmp_path / "old.ckpt"
    torch.save({"state_dict": old.state_dict()}, path)

    module = _load_finetune_weights(str(path), config)

    assert module.model.distogram_head is not None
    for name, value in old.state_dict().items():
        assert torch.equal(module.state_dict()[name], value)


def test_pair_dist_loss_is_pose_invariant_and_zero_for_the_truth(config: HydraConfig):
    batch = load_example_batch(config)
    flow_module = FlowModule(config)
    trans_1, res_mask = batch["trans_1"], batch["res_mask"]

    assert flow_module._pair_dist_loss(trans_1, trans_1, res_mask).max() < 1e-3

    # A rotated and shifted copy of the true structure costs nothing either.
    q, _ = torch.linalg.qr(torch.randn(3, 3))
    moved = trans_1 @ q.T + torch.tensor([5.0, -3.0, 2.0])
    assert flow_module._pair_dist_loss(moved, trans_1, res_mask).max() < 1e-3

    # A collapsed structure is penalized, at most 1 per pair.
    collapsed = torch.zeros_like(trans_1)
    loss = flow_module._pair_dist_loss(collapsed, trans_1, res_mask)
    assert ((loss > 0.1) & (loss <= 1.0)).all()


def test_pair_dist_loss_has_finite_gradients(config: HydraConfig):
    batch = load_example_batch(config)
    flow_module = FlowModule(config)
    noisy_batch = flow_module.corrupt_batch(batch)

    losses, _ = flow_module.model_step(noisy_batch)
    losses["pair_dist_loss"].mean().backward()

    grads = [p.grad for p in flow_module.parameters() if p.grad is not None]
    assert grads and all(torch.isfinite(g).all() for g in grads)
