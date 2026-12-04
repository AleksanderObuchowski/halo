#!/usr/bin/env python
"""Halo training entrypoint for multimodal 2D+3D contrastive embedding post-training (Clipstral / Radstral).

Launch via Halo CLI:
    halo launch multimodal-embedding examples/embedding/mistral/radstral-clipstral-1b-full.yaml -n 2
or directly with torchrun:
    torchrun --nproc_per_node=2 scripts/training/multimodal_embedding.py \
        examples/embedding/mistral/radstral-clipstral-1b-full.yaml --report_to=none
"""

from __future__ import annotations

import os
import tempfile

import torch

if len(tempfile.gettempdir()) > 40 and os.path.isdir("/tmp"):
    os.environ["TMPDIR"] = "/tmp"
    tempfile.tempdir = "/tmp"

torch.multiprocessing.set_sharing_strategy("file_system")

from halo.config_validation import reject_non_default_args  # noqa: E402
from halo.configs.multimodal_embedding import (  # noqa: E402
    MultimodalEmbeddingConfig,
    MultimodalEmbeddingScriptArguments,
)
from halo.configs.parallelism_arguments import ParallelismArguments  # noqa: E402
from halo.configs.script_arguments import ModelArguments  # noqa: E402
from halo.entrypoints.script import parse_script_args, with_distributed_teardown  # noqa: E402
from halo.trainers.multimodal_embedding.trainer import RadstralContrastiveTrainer  # noqa: E402


@with_distributed_teardown
def main() -> None:
    """Parse Halo YAML + CLI arguments and run distributed multimodal contrastive post-training."""
    _script_args, training_config, model_args, parallelism_args = parse_script_args(
        MultimodalEmbeddingScriptArguments,
        MultimodalEmbeddingConfig,
        ModelArguments,
        ParallelismArguments,
    )
    reject_non_default_args(
        "multimodal_embedding",
        parallelism_args,
        "tensor_parallel_size",
        "context_parallel_size",
        "pipeline_parallel_size",
        "expert_parallel_size",
    )
    reject_non_default_args("multimodal_embedding", model_args, "use_peft")
    trainer = RadstralContrastiveTrainer(
        config=training_config,
        model_name_or_path=model_args.model_name_or_path,
        attn_implementation=model_args.attn_implementation,
        trust_remote_code=model_args.trust_remote_code,
    )
    trainer.train()


if __name__ == "__main__":
    main()
