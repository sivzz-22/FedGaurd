"""FedGuard training utilities."""

from .local_trainer import (
    evaluate_model_memmap,
    iter_memmap_batches,
    resolve_device,
    run_smoke_checks,
    set_deterministic_seed,
    train_local_model,
)

__all__ = [
    "evaluate_model_memmap",
    "iter_memmap_batches",
    "resolve_device",
    "run_smoke_checks",
    "set_deterministic_seed",
    "train_local_model",
]
