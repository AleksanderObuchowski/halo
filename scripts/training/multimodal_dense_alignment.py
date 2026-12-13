#!/usr/bin/env python
"""Stage 1 of the Radstral recipe: dense 2D image-text alignment of Clipstral on one or more GPUs.

Launch via the Halo CLI:
    halo launch multimodal-dense-alignment examples/embedding/mistral/radstral-dense-alignment.yaml
or directly:
    python scripts/training/multimodal_dense_alignment.py \
        examples/embedding/mistral/radstral-dense-alignment.yaml --report_to=none
"""

from __future__ import annotations

from halo.config_validation import reject_non_default_args
from halo.configs.multimodal_alignment import DenseAlignmentConfig, DenseAlignmentScriptArguments
from halo.configs.parallelism_arguments import ParallelismArguments
from halo.configs.script_arguments import ModelArguments
from halo.entrypoints.script import parse_script_args, with_distributed_teardown
from halo.trainers.multimodal_embedding.dense_alignment import DenseAlignmentTrainer


@with_distributed_teardown
def main() -> None:
    """Parse the Halo YAML and CLI arguments and run the dense alignment stage."""
    _script_args, training_config, model_args, parallelism_args = parse_script_args(
        DenseAlignmentScriptArguments,
        DenseAlignmentConfig,
        ModelArguments,
        ParallelismArguments,
    )
    reject_non_default_args(
        "multimodal_dense_alignment",
        parallelism_args,
        "tensor_parallel_size",
        "context_parallel_size",
        "pipeline_parallel_size",
        "expert_parallel_size",
    )
    reject_non_default_args("multimodal_dense_alignment", model_args, "use_peft")
    DenseAlignmentTrainer(
        config=training_config,
        model_name_or_path=model_args.model_name_or_path,
        attn_implementation=model_args.attn_implementation,
        trust_remote_code=model_args.trust_remote_code,
    ).train()


if __name__ == "__main__":
    main()
