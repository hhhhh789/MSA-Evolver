"""Validated runtime configuration."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class LLMConfig:
    api_key: str = field(repr=False)
    base_url: str = "https://api.openai.com/v1"
    model: str = "gpt-5.4"
    timeout_seconds: float = 120.0
    transport_retries: int = 2
    validation_retries: int = 2
    temperature: float = 0.7

    def __post_init__(self) -> None:
        if not self.api_key:
            raise ValueError("api_key must not be empty")
        if not self.base_url:
            raise ValueError("base_url must not be empty")
        if not self.model:
            raise ValueError("model must not be empty")
        if self.timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be greater than 0")
        if self.transport_retries < 0 or self.validation_retries < 0:
            raise ValueError("retry counts must be non-negative")
        if not 0.0 <= self.temperature <= 2.0:
            raise ValueError("temperature must be between 0 and 2")


@dataclass(frozen=True)
class SearchConfig:
    n_clustering: int = 3
    mask_ratio: float = 0.4
    fold_budget: int = 21
    max_depth: int = 4
    min_sub_msa_depth: int = 1
    beam_width: int = 3
    max_input_depth: int = 5120
    random_seed: int = 0

    def __post_init__(self) -> None:
        if self.n_clustering <= 0:
            raise ValueError("n_clustering must be greater than 0")
        if not 0.0 <= self.mask_ratio <= 1.0:
            raise ValueError("mask_ratio must be between 0 and 1")
        if self.fold_budget <= 0:
            raise ValueError("fold_budget must be greater than 0")
        if self.max_depth <= 0:
            raise ValueError("max_depth must be greater than 0")
        if self.min_sub_msa_depth <= 0:
            raise ValueError("min_sub_msa_depth must be greater than 0")
        if self.beam_width <= 0:
            raise ValueError("beam_width must be greater than 0")
        if self.max_input_depth <= 0:
            raise ValueError("max_input_depth must be greater than 0")
