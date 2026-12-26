from __future__ import annotations

from datetime import timedelta
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp

from loom._sft import train_step
from loom._testing import build_test_gpt_oss, reference_ep, run_cpu_workers
from loom.engine import Microbatch, PackedDocuments
from loom.flops import FlopBatch
from loom.kernels.attention._testing import reference_attention
from loom.models.gpt_oss.model import GptOss
from loom.parallelism import Parallelism, expert_shards
from loom.train import training_optimizer
from loom.training_state import TrainingState


def _batches(step: int, replica: int) -> list[Microbatch]:
    # Both active adapters cross document and CP boundaries. The loss mask
    # leaves different numbers of valid predictions on the two context ranks.
    lengths = (5, 3, 6)
    tokens = torch.arange(sum(lengths))[None] + 1 + step * 17 + replica * 39
    mask = torch.ones_like(tokens, dtype=torch.bool)
    mask[:, 2:4] = False
    if replica:
        mask[:, 10:12] = False
    return [
        Microbatch(
            tokens,
            mask,
            PackedDocuments.from_lengths(lengths, "cpu"),
            adapter_slots=torch.tensor([1, replica, 1]),
        ),
        # With EP across packs, sources have different lengths and disjoint
        # adapters. Their expert banks must agree on both the bound and slots.
        Microbatch(
            tokens[:, : 5 + replica].flip((1,)), adapter_slots=torch.tensor([replica])
        ),
    ]


def _state(
    *, mesh: Parallelism | None, seed: int, trainer_groups: bool = False
) -> TrainingState:
    torch.manual_seed(seed)
    model = build_test_gpt_oss(lora_adapters=[{"rank": 2}, {"rank": 3}, {"rank": 2}])
    with torch.no_grad():
        # HF initializes these to zero. Exercise GPT-OSS's expert-specific
        # biases, including gate/up channels that hit the activation clamp.
        for layer in model.backbone.layers:
            # One owner serves every token through expert 2. Expert 3 stays empty.
            layer.mlp.router.bias[2:] = layer.mlp.router.bias.new_tensor([1.0, -10.0])
            bank = layer.mlp.experts
            assert (
                bank.gate_up_proj_bias is not None and bank.down_proj_bias is not None
            )
            bank.gate_up_proj_bias.normal_(std=0.1)
            bank.gate_up_proj_bias[:, :2] += model.backbone.config.swiglu_limit + 1
            bank.down_proj_bias.normal_(std=0.1)
        for p in model.parameters():
            if p.requires_grad:
                p.normal_(0, 0.04)
    if mesh is not None:
        mesh.configure_experts(model, tokens_per_rank=16)
    if trainer_groups:
        # The trainer keeps EP expert shards in their own AdamW group.
        return TrainingState(
            *training_optimizer(model, torch.device("cpu"), 0.003, parallelism=mesh)
        )
    return TrainingState(
        model,
        torch.optim.AdamW(
            (p for p in model.parameters() if p.requires_grad), lr=0.003, eps=1e-4
        ),
    )


def _compare_local_shard(
    rank: int, source: TrainingState, local: TrainingState
) -> None:
    sharded = expert_shards(local.model)
    assert sharded
    dormant = []
    for name, p in local.model.named_parameters():
        ref = source.model.get_parameter(name)

        def expected(value: torch.Tensor) -> torch.Tensor:
            return value.chunk(2)[rank] if p in sharded and value.ndim else value

        torch.testing.assert_close(p, expected(ref), atol=2e-6, rtol=3e-5, msg=name)
        assert (p.grad is None) == (ref.grad is None), name
        if ref.grad is not None:
            torch.testing.assert_close(
                p.grad, expected(ref.grad), atol=4e-7, rtol=5e-5, msg=name
            )
        assert (p in local.optimizer.state) == (ref in source.optimizer.state), name
        if p in local.optimizer.state:
            for key, moment in source.optimizer.state[ref].items():
                torch.testing.assert_close(
                    local.optimizer.state[p][key],
                    expected(moment),
                    atol=5e-8,
                    rtol=6e-5,
                    msg=f"{name}.{key}",
                )
        if ".extra_adapters.1." in name:
            dormant.append(name)
            assert p.grad is None and p not in local.optimizer.state, name
    assert dormant


@reference_attention()
@reference_ep()
def _train_resume(rank: int, root: str, world: int, context: int) -> None:
    torch.set_num_threads(1)
    path = Path(root)
    mesh = Parallelism(num_gpus=world, cp=context, ep=2)
    replica, owner = rank // mesh.cp, rank % mesh.ep

    def initialize(name: str) -> None:
        dist.init_process_group(
            "gloo",
            rank=rank,
            world_size=world,
            init_method=(path / name).as_uri(),
            timeout=timedelta(seconds=60),
        )

    initialize("original")
    try:
        cp = mesh.create_context_group()
        serial = _state(mesh=None, seed=417)
        local = _state(mesh=mesh, seed=417)
        assert isinstance(local.model, GptOss) and isinstance(serial.model, GptOss)
        workload = FlopBatch(lengths=(5, 3, 6), lora=serial.model.lora_adapters[1])
        assert local.model.flop_count(workload) == serial.model.flop_count(workload)
        for step in range(2):
            batches = _batches(step, replica)
            whole_batch = [b for i in range(mesh.dp) for b in _batches(step, i)]
            ref = train_step(serial.model, serial.optimizer, whole_batch)
            run = train_step(local.model, local.optimizer, batches, context_group=cp)
            assert (
                run.target_tokens == ref.target_tokens == (13 if mesh.dp == 1 else 25)
            )
            assert run.loss == pytest.approx(ref.loss, abs=2e-6)
            assert run.grad_norm == pytest.approx(ref.grad_norm, abs=3e-7, rel=3e-5)
            _compare_local_shard(owner, serial, local)
            local.step += 1
            if local.step == 1:
                dcp.save({"train": local}, checkpoint_id=path / "checkpoint")
        # Keep the uninterrupted result as an exact replay oracle on this rank.
        weights = local.model.state_dict()
        moments = local.optimizer.state_dict()
        grads = {n: p.grad for n, p in local.model.named_parameters()}
    finally:
        dist.destroy_process_group()

    initialize("restored")
    try:
        cp = mesh.create_context_group()
        restored = _state(mesh=mesh, seed=590)
        assert not restored.optimizer.state
        dcp.load({"train": restored}, checkpoint_id=path / "checkpoint")
        assert restored.step == 1
        replay = train_step(
            restored.model,
            restored.optimizer,
            _batches(restored.step, replica),
            context_group=cp,
        )
        assert replay.loss == run.loss and replay.grad_norm == run.grad_norm
        torch.testing.assert_close(restored.model.state_dict(), weights, rtol=0, atol=0)
        torch.testing.assert_close(
            restored.optimizer.state_dict(), moments, rtol=0, atol=0
        )
        for n, p in restored.model.named_parameters():
            torch.testing.assert_close(p.grad, grads[n], rtol=0, atol=0, msg=n)
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_gloo_available(), reason="requires Gloo")
@pytest.mark.parametrize(("world", "cp"), [(2, 1), (2, 2), (4, 2)])
def test_gpt_oss_ep2_matches_serial_and_resumes(
    tmp_path: Path, world: int, cp: int
) -> None:
    run_cpu_workers(_train_resume, str(tmp_path), world, cp, nprocs=world)


@reference_attention()
@reference_ep()
def _resume_across_ep(rank: int, root: str, phase: str) -> None:
    torch.set_num_threads(1)
    path = Path(root)
    dist.init_process_group(
        "gloo",
        rank=rank,
        world_size=2,
        init_method=(path / phase).as_uri(),
        timeout=timedelta(seconds=60),
    )
    try:
        mesh = Parallelism(num_gpus=2, ep=2)
        if phase == "save":
            job = _state(mesh=mesh, seed=417, trainer_groups=True)
            assert len(job.optimizer.param_groups) == 2
            train_step(job.model, job.optimizer, _batches(0, rank))
            job.step = 1
            dcp.save({"train": job}, checkpoint_id=path / "ep2")
            local = (job.model.state_dict(), job.optimizer.state_dict())
            torch.save(local, path / f"rank-{rank}.pt")
            result = train_step(job.model, job.optimizer, _batches(1, rank))
            torch.save((result.loss, result.grad_norm), path / "next.pt")
        else:
            job = _state(mesh=mesh, seed=590, trainer_groups=True)
            dcp.load({"train": job}, checkpoint_id=path / "ep1")
            assert job.step == 1
            weights, moments = torch.load(path / f"rank-{rank}.pt")
            torch.testing.assert_close(job.model.state_dict(), weights, rtol=0, atol=0)
            torch.testing.assert_close(
                job.optimizer.state_dict(), moments, rtol=0, atol=0
            )
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_gloo_available(), reason="requires Gloo")
@pytest.mark.filterwarnings(
    r"ignore:torch\.distributed is disabled, .* in a single process:UserWarning"
)
@reference_attention()
def test_lora_training_state_resumes_at_another_ep_degree(tmp_path: Path) -> None:
    run_cpu_workers(_resume_across_ep, str(tmp_path), "save")
    serial = _state(mesh=None, seed=590, trainer_groups=True)
    assert len(serial.optimizer.param_groups) == 1
    dcp.load({"train": serial}, checkpoint_id=tmp_path / "ep2")
    assert serial.step == 1
    # Write the serial copy before stepping, then resume it at EP2 again.
    dcp.save({"train": serial}, checkpoint_id=tmp_path / "ep1")
    run_cpu_workers(_resume_across_ep, str(tmp_path), "load")
    whole_batch = [b for replica in range(2) for b in _batches(1, replica)]
    result = train_step(serial.model, serial.optimizer, whole_batch)
    loss, grad_norm = torch.load(tmp_path / "next.pt")
    assert result.loss == pytest.approx(loss, abs=2e-6)
    assert result.grad_norm == pytest.approx(grad_norm, abs=3e-7, rel=3e-5)
