from argparse import Namespace
from collections.abc import Iterator
from unittest.mock import patch

import pytest
import torch

from loom import Microbatch, Parallelism, Trainer
from loom._testing import build_test_gpt_oss
from loom.kernels.rounding import bind_rounding_seed, microstep_seed
from loom.train import TrainingConfig

from . import train


def test_seeded_steps_count_microbatches_across_updates() -> None:
    ids = torch.zeros(1, 4, dtype=torch.long)
    steps = [[Microbatch(ids)] * 2, [Microbatch(ids)] * 3, [Microbatch(ids)]]
    seeds = [[b.sr_seed for b in mbs] for mbs in train.seeded_steps(steps, 17)]
    assert seeds == [
        [microstep_seed(17, i) for i in range(2)],
        [microstep_seed(17, i) for i in range(2, 5)],
        [microstep_seed(17, 5)],
    ]


@pytest.mark.parametrize("seed", [17, 18])
def test_sft_example_binds_rounding_seeds_from_seed(seed: int) -> None:
    generator = torch.Generator().manual_seed(0)
    ids = torch.randint(512, (3, 1, 8), generator=generator)
    sizes = [2, 1]

    def sharegpt_batches(**_: object) -> Iterator[list[Microbatch]]:
        rows = iter(ids)
        for size in sizes:
            yield [Microbatch(next(rows)) for _ in range(size)]

    model = build_test_gpt_oss(lora_rank=4)
    config = TrainingConfig(parallelism=Parallelism(), head_chunk_size=0)
    args = Namespace(
        model="gpt-oss-20b",
        data=None,
        context_length=8,
        batch_tokens=16,
        pack_tokens=16,
        seed=seed,
        steps=len(sizes),
        trace_dir=None,
        output_dir=None,
        lora_rank=4,
        fsdp_reduce_scatter=None,
        activation_checkpointing=None,
    )
    device = torch.device("cpu")
    with (
        Trainer(model, config, lr=1e-3) as trainer,
        patch.object(train, "sharegpt_batches", sharegpt_batches),
        patch("loom.engine.bind_rounding_seed", wraps=bind_rounding_seed) as bind,
        patch("torch.cuda.get_device_name", return_value="cpu"),
        patch("torch.cuda.synchronize"),
        patch("torch.cuda.reset_peak_memory_stats"),
    ):
        train._run_steps(args, config, device, model, trainer)
    # Warmup replays the first update's microbatches without changing state.
    expected = [0, 1, 0, 1, 2]
    assert [call.args[1] for call in bind.call_args_list] == [
        microstep_seed(seed, i) for i in expected
    ]
