"""Configurable execution destinations for the MEC simulation."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Destination:
    """Execution destination and its simplified physical parameters."""

    name: str
    processing_speed_cycles_s: float
    bandwidth_bits_s: float
    network_latency_s: float
    computation_energy_coefficient_j_cycle: float
    transmission_energy_coefficient_j_bit: float
    capacity_cycles: int


def default_destinations() -> tuple[Destination, ...]:
    """Return the default mobile, edge, and cloud configuration.

    Capacities are modeled as the total number of CPU cycles that can be
    assigned in one experiment. They are not a queueing or time-capacity model.
    """
    return (
        Destination(
            "mobile",
            processing_speed_cycles_s=1.0e9,
            bandwidth_bits_s=float("inf"),
            network_latency_s=0.0,
            computation_energy_coefficient_j_cycle=2.0e-10,
            transmission_energy_coefficient_j_bit=0.0,
            capacity_cycles=8_000_000_000,
        ),
        Destination(
            "edge",
            processing_speed_cycles_s=5.0e9,
            bandwidth_bits_s=80.0e6,
            network_latency_s=0.020,
            computation_energy_coefficient_j_cycle=7.0e-11,
            transmission_energy_coefficient_j_bit=2.0e-9,
            capacity_cycles=12_000_000_000,
        ),
        Destination(
            "cloud",
            processing_speed_cycles_s=10.0e9,
            bandwidth_bits_s=40.0e6,
            network_latency_s=0.100,
            computation_energy_coefficient_j_cycle=4.0e-11,
            transmission_energy_coefficient_j_bit=3.0e-9,
            capacity_cycles=20_000_000_000,
        ),
    )

