#!/usr/bin/env python
"""Stage 2 of the Radstral recipe: volume-text alignment of the Clipstral temporal encoder on one GPU.

Launch via the Halo CLI:
    halo launch multimodal-temporal-alignment examples/embedding/mistral/radstral-temporal-alignment.yaml
or directly:
    python scripts/training/multimodal_temporal_alignment.py \
        examples/embedding/mistral/radstral-temporal-alignment.yaml --report_to=none
"""

from __future__ import annotations

from halo.config_validation import reject_non_default_args
from halo.configs.multimodal_alignment import TemporalAlignmentConfig, TemporalAlignmentScriptArguments
from halo.configs.parallelism_arguments import ParallelismArguments
from halo.configs.script_arguments import ModelArguments
from halo.entrypoints.script import parse_script_args, with_distributed_teardown
from halo.trainers.multimodal_embedding.temporal_alignment import TemporalAlignmentTrainer


@with_distributed_teardown
def main() -> None:
    """Parse the Halo YAML and CLI arguments and run the temporal alignment stage."""
    _script_args, training_config, model_args, parallelism_args = parse_script_args(
        TemporalAlignmentScriptArguments,
        TemporalAlignmentConfig,
        ModelArguments,
        ParallelismArguments,
    )
    reject_non_default_args(
        "multimodal_temporal_alignment",
        parallelism_args,
        "tensor_parallel_size",
        "context_parallel_size",
        "pipeline_parallel_size",
        "expert_parallel_size",
    )
    reject_non_default_args("multimodal_temporal_alignment", model_args, "use_peft")
    TemporalAlignmentTrainer(
        config=training_config,
        attn_implementation=model_args.attn_implementation,
        trust_remote_code=model_args.trust_remote_code,
    ).train()


if __name__ == "__main__":
    main()
