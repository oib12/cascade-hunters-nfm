from typing import Literal

from pydantic import BaseModel


class _Settings(BaseModel, frozen=True, extra="forbid"):
    pass


class SimulationConfig(_Settings):
    count: int = 100_000
    seed: int = 1


class BranchConfig(_Settings):
    energy_smoothing_mev: float = 2.0
    filling_smoothing: float = 0.05
    flat_band_limit_mev: float = 45.0
    neutral_filling_limit: float = 0.08
    fermi_level_tolerance_mev: float = 5.0
    far_branch_energies_mev: tuple[float, float] = (8.0, 35.0)
    far_branch_fillings: tuple[float, float] = (-2.5, -0.5)


class EncoderConfig(_Settings):
    stage_channels: tuple[int, ...] = (16, 32, 64, 128)
    blocks_per_stage: int = 1
    output_channels: int = 32
    feature_count: int = 256


class FlowConfig(_Settings):
    blocks: int = 6
    hidden_units: int = 128
    spline_segments: int = 16
    spline_bound: float = 5.0
    noise_level_frequencies: int = 6
    noise_draws_per_map: int = 16
    max_noise_level: float = 0.3
    readout_noise_level: float = 0.05


class TrainingConfig(_Settings):
    steps: int = 10_000
    batch_size: int = 512
    learning_rate: float = 1e-3
    warmup_fraction: float = 0.05
    weight_decay: float = 0.05
    max_gradient_norm: float = 1.0
    validations: int = 20
    seed: int = 0


class Config(_Settings):
    name: str
    head: Literal["nfm", "classifier"] = "nfm"
    train_maps: SimulationConfig = SimulationConfig()
    validation_maps: SimulationConfig = SimulationConfig(count=12_000, seed=0)
    encoder: EncoderConfig = EncoderConfig()
    flow: FlowConfig = FlowConfig()
    training: TrainingConfig = TrainingConfig()
