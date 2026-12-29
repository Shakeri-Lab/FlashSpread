"""
Compartmental epidemic models for FlashSpread.

This module provides implementations of standard compartmental models:
- SIS: Susceptible-Infected-Susceptible (endemic equilibrium)
- SIR: Susceptible-Infected-Recovered (single outbreak)
- SEIR: Susceptible-Exposed-Infected-Recovered (latent period)

Each model defines:
- State indices and names
- Transition structure
- Rate computation method
- Transition application method
"""

import math

import torch
from typing import Optional

from ..utils import validate_fp32_control
from .hazards import lognormal_hazard_stable
from .holding_times import Fixed, HoldingTime, LogNormal
from .policies import Isolation, Schedule, Vaccination

NEEDS_FIXED_STEPS = (
    "schedules, holding times that are not log-normal, and interventions need fixed steps, and "
    "with them the exact, unmodified built-in SEIRModel and no setting for adaptive steps"
)


class SISModel:
    """
    Susceptible-Infected-Susceptible epidemic model.

    States:
        0 (S): Susceptible - can be infected by neighbors
        1 (I): Infected - can infect neighbors and recover

    Transitions:
        S -> I: Rate = beta * (number of infected neighbors)
        I -> S: Rate = delta (constant recovery rate)

    This is a Markovian model suitable for the MarkovianEngine.
    """

    is_markovian = True

    def __init__(self, beta: float = 0.5, delta: float = 1.0):
        """
        Initialize SIS model.

        Args:
            beta: Infection rate per infected neighbor.
            delta: Recovery rate.
        """
        self.beta = validate_fp32_control("beta", beta, nonnegative=True)
        self.delta = validate_fp32_control("delta", delta, nonnegative=True)

        # State definitions
        self.susceptible = 0
        self.infected = 1
        self.num_states = 2

        # Inducer states (states that cause infection)
        self.inducer_states = [self.infected]

        # Device tensors (populated by prepare())
        self._beta_t = None
        self._delta_t = None

    def prepare(self, device: torch.device) -> None:
        """Prepare model parameters on device."""
        self._beta_t = torch.tensor(self.beta, device=device, dtype=torch.float32)
        self._delta_t = torch.tensor(self.delta, device=device, dtype=torch.float32)

    def compute_rates(
        self,
        state: torch.Tensor,
        influence: torch.Tensor,
        out: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Compute transition rates for all nodes.

        Args:
            state: [N] tensor of current states.
            influence: [N] tensor of infectious neighbor counts.
            out: Optional output tensor.

        Returns:
            [N] tensor of total exit rates.
        """
        if out is None:
            out = torch.zeros_like(state, dtype=torch.float32)
        else:
            out.zero_()

        s_mask = state == self.susceptible
        i_mask = state == self.infected

        # S -> I rate = beta * influence
        out[s_mask] = self._beta_t * influence[s_mask]
        # I -> S rate = delta
        out[i_mask] = self._delta_t

        return out

    def apply_transitions(
        self,
        state: torch.Tensor,
        event_mask: torch.Tensor,
        out: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Apply transitions to nodes with events.

        Args:
            state: [N] tensor of current states.
            event_mask: [N] boolean tensor of nodes with events.
            out: Optional output tensor.

        Returns:
            [N] tensor of new states.
        """
        if out is None:
            out = state.clone()
        else:
            out.copy_(state)

        # S -> I
        out[event_mask & (state == self.susceptible)] = self.infected
        # I -> S
        out[event_mask & (state == self.infected)] = self.susceptible

        return out


class SIRModel:
    """
    Susceptible-Infected-Recovered epidemic model.

    States:
        0 (S): Susceptible - can be infected
        1 (I): Infected - can infect and recover
        2 (R): Recovered - immune

    Transitions:
        S -> I: Rate = beta * (infected neighbors)
        I -> R: Rate = gamma

    This is a Markovian model suitable for the MarkovianEngine.
    """

    is_markovian = True

    def __init__(self, beta: float = 0.5, gamma: float = 0.1):
        """
        Initialize SIR model.

        Args:
            beta: Infection rate per infected neighbor.
            gamma: Recovery rate.
        """
        self.beta = validate_fp32_control("beta", beta, nonnegative=True)
        self.gamma = validate_fp32_control("gamma", gamma, nonnegative=True)

        self.susceptible = 0
        self.infected = 1
        self.recovered = 2
        self.num_states = 3

        self.inducer_states = [self.infected]

        self._beta_t = None
        self._gamma_t = None

    def prepare(self, device: torch.device) -> None:
        """Prepare model parameters on device."""
        self._beta_t = torch.tensor(self.beta, device=device, dtype=torch.float32)
        self._gamma_t = torch.tensor(self.gamma, device=device, dtype=torch.float32)

    def compute_rates(
        self,
        state: torch.Tensor,
        influence: torch.Tensor,
        out: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Compute transition rates."""
        if out is None:
            out = torch.zeros_like(state, dtype=torch.float32)
        else:
            out.zero_()

        s_mask = state == self.susceptible
        i_mask = state == self.infected

        out[s_mask] = self._beta_t * influence[s_mask]
        out[i_mask] = self._gamma_t

        return out

    def apply_transitions(
        self,
        state: torch.Tensor,
        event_mask: torch.Tensor,
        out: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Apply transitions."""
        if out is None:
            out = state.clone()
        else:
            out.copy_(state)

        out[event_mask & (state == self.susceptible)] = self.infected
        out[event_mask & (state == self.infected)] = self.recovered

        return out


class SEIRModel:
    """
    Susceptible-Exposed-Infected-Recovered epidemic model with
    non-Markovian (age-dependent) transitions.

    States:
        0 (S): Susceptible - can be exposed
        1 (E): Exposed - latent period, not yet infectious
        2 (I): Infected - infectious and will recover
        3 (R): Recovered - immune

    Transitions:
        S -> E: Rate = beta * (infected neighbors) [Markovian, edge-driven]
        E -> I: Hazard h_EI(age) [Non-Markovian, age-dependent]
        I -> R: Hazard h_IR(age) [Non-Markovian, age-dependent]

    The E->I and I->R transitions use log-normal dwell time distributions,
    specified by mean and median parameters.

    This model requires the RenewalEngine.
    """

    is_markovian = False

    def __init__(
        self,
        beta: float = 0.3,
        mean_ei: float = 5.0,
        median_ei: float = 4.0,
        mean_ir: float = 3.9,
        median_ir: float = 1.5,
        transmission_mode: str = "constant",
        *,
        latent: HoldingTime | None = None,
        infectious: HoldingTime | None = None,
        immunity: HoldingTime | None = None,
        interventions: tuple = (),
    ):
        """
        Initialize SEIR model with log-normal transitions, or others.

        Schedules, other holding times than log-normal ones, and interventions
        need fixed steps, which are the default.

        Args:
            beta: Infection rate per infected neighbor, a number or a
                :class:`~flashspread.Schedule` over time. For a graph with layers,
                a dictionary with one of these for each layer.
            mean_ei: Mean incubation period (E->I).
            median_ei: Median incubation period.
            mean_ir: Mean infectious period (I->R).
            median_ir: Median infectious period.
            latent: Law of the incubation period, for example
                ``Gamma(mean=5, shape=3)``. It replaces ``mean_ei`` and ``median_ei``.
            infectious: Law of the infectious period, in place of ``mean_ir`` and
                ``median_ir``.
            immunity: Law of the time after which a recovered node becomes
                susceptible again. By default, immunity lasts forever.
            interventions: :class:`~flashspread.Vaccination` and
                :class:`~flashspread.Isolation` objects.
        """
        laws = ("latent", latent), ("infectious", infectious), ("immunity", immunity)
        for name, law in laws:
            if law is not None and not isinstance(law, HoldingTime):
                raise TypeError(f"{name} must be a holding time such as Gamma(mean=5, shape=3)")
        if isinstance(latent, LogNormal):
            mean_ei, median_ei, latent = latent.mean, latent.median, None
        if isinstance(infectious, LogNormal):
            mean_ir, median_ir, infectious = infectious.mean, infectious.median, None
        if Fixed(0.0) in (infectious, immunity):
            raise ValueError("the infectious period and immunity cannot be zero")
        self._other_latent, self._other_infectious = latent, infectious
        self.immunity = immunity
        self.interventions = tuple(interventions)
        for policy in self.interventions:
            if not isinstance(policy, (Vaccination, Isolation)):
                raise TypeError(f"unknown intervention: {policy!r}")
        if sum(isinstance(policy, Isolation) for policy in self.interventions) > 1:
            raise ValueError("a model can have one Isolation only")

        def checked(beta):
            largest = beta.largest if isinstance(beta, Schedule) else beta
            largest = validate_fp32_control("beta", largest, nonnegative=True)
            return beta if isinstance(beta, Schedule) else largest

        if isinstance(beta, dict):
            self.beta = {name: checked(rate) for name, rate in beta.items()}
        else:
            self.beta = checked(beta)
        self.mean_ei = validate_fp32_control(
            "mean_ei", mean_ei, positive=True
        )
        self.median_ei = validate_fp32_control(
            "median_ei", median_ei, positive=True
        )
        self.mean_ir = validate_fp32_control(
            "mean_ir", mean_ir, positive=True
        )
        self.median_ir = validate_fp32_control(
            "median_ir", median_ir, positive=True
        )
        if transmission_mode not in ("constant", "age_dependent"):
            raise ValueError(
                "transmission_mode must be 'constant' or 'age_dependent', got "
                f"{transmission_mode!r}"
            )

        # A log-normal dwell time requires mean > median > 0. Otherwise
        # sigma = sqrt(2*ln(mean/median)) becomes NaN (mean < median) or
        # 0 (mean == median -> division by zero -> inf hazard), silently
        # poisoning every downstream rate. Fail loudly at construction --
        # a common trigger is accidentally swapping the mean/median args.
        for name, mean, median in (
            ("E->I (incubation)", self.mean_ei, self.median_ei),
            ("I->R (infectious)", self.mean_ir, self.median_ir),
        ):
            if not math.isfinite(mean) or not math.isfinite(median):
                raise ValueError(
                    f"SEIRModel {name}: mean and median must be finite, "
                    f"got mean={mean}, median={median}."
                )
            if not (median > 0.0):
                raise ValueError(
                    f"SEIRModel {name}: median must be > 0, got median={median}."
                )
            if not (mean > median):
                raise ValueError(
                    f"SEIRModel {name}: require mean > median > 0 for a valid "
                    f"log-normal dwell time, got mean={mean}, median={median}. "
                    f"(Did you swap the mean and median arguments?)"
                )

        self.susceptible = 0
        self.exposed = 1
        self.infected = 2
        self.recovered = 3
        self.num_states = 4

        # Only infected nodes cause infection
        self.inducer_states = [self.infected]

        # For dense hazard computation (CUDA Graph compatibility)
        self.sparse_hazard = True

        # Transmission mode for non-Markovian edge engines:
        #   "constant": infectivity[j] = beta for I-nodes (Markovian edge, default)
        #   "age_dependent": infectivity[j] = beta * h_IR(age[j]) for I-nodes
        # "constant" matches the original RenewalEngine semantics.
        # "age_dependent" uses the source-node compromise for true non-Markovian edges.
        self.transmission_mode = transmission_mode

        # Device tensors
        self._beta_t = None
        self._mu_ei = None
        self._sig_ei = None
        self._mu_ir = None
        self._sig_ir = None

    @property
    def latent(self) -> HoldingTime:
        """Law of the time between infection and infectiousness."""
        return self._other_latent or LogNormal(self.mean_ei, self.median_ei)

    @property
    def infectious(self) -> HoldingTime:
        """Law of the infectious period."""
        return self._other_infectious or LogNormal(self.mean_ir, self.median_ir)

    @property
    def needs_fixed_steps(self) -> bool:
        """Whether the model has features that adaptive steps do not have."""
        return bool(
            isinstance(self.beta, (Schedule, dict))
            or self._other_latent
            or self._other_infectious
            or self.immunity
            or self.interventions
        )

    def prepare(self, device: torch.device) -> None:
        """Prepare model parameters on device, for adaptive steps."""
        if self.needs_fixed_steps:
            raise TypeError(NEEDS_FIXED_STEPS)
        dtype = torch.float32
        self._beta_t = torch.tensor(self.beta, device=device, dtype=dtype)

        # Convert mean/median to log-normal parameters (mu, sigma)
        # mu = ln(median), sigma = sqrt(2 * ln(mean/median))
        mu_ei = validate_fp32_control("log(median_ei)", math.log(self.median_ei))
        sig_ei = validate_fp32_control(
            "sigma_ei",
            math.sqrt(2.0 * math.log(self.mean_ei / self.median_ei)),
            positive=True,
        )
        mu_ir = validate_fp32_control("log(median_ir)", math.log(self.median_ir))
        sig_ir = validate_fp32_control(
            "sigma_ir",
            math.sqrt(2.0 * math.log(self.mean_ir / self.median_ir)),
            positive=True,
        )
        self._mu_ei = torch.tensor(mu_ei, device=device, dtype=dtype)
        self._sig_ei = torch.tensor(sig_ei, device=device, dtype=dtype)
        self._mu_ir = torch.tensor(mu_ir, device=device, dtype=dtype)
        self._sig_ir = torch.tensor(sig_ir, device=device, dtype=dtype)

    def compute_rates(
        self,
        age: torch.Tensor,
        state: torch.Tensor,
        pressure: torch.Tensor,
        out: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Compute transition hazards/rates for all nodes.

        For non-Markovian transitions (E->I, I->R), the hazard depends
        on the age (time since entering the state).

        Args:
            age: [N] tensor of holding times.
            state: [N] tensor of current states.
            pressure: [N] tensor of infectious neighbor influence.
            out: Optional output tensor.

        Returns:
            [N] tensor of hazard rates.
        """
        return self._compute_rates_impl(
            age,
            state,
            pressure,
            susceptible_scale=self._beta_t,
            out=out,
        )

    def _compute_rates_impl(
        self,
        age: torch.Tensor,
        state: torch.Tensor,
        pressure: torch.Tensor,
        *,
        susceptible_scale: torch.Tensor | None,
        out: Optional[torch.Tensor],
    ) -> torch.Tensor:
        """Shared SEIR evaluator for raw and already-scaled pressure."""
        if out is None:
            out = torch.zeros_like(age)
        else:
            out.zero_()

        s_mask = state == self.susceptible
        e_mask = state == self.exposed
        i_mask = state == self.infected

        if self.sparse_hazard:
            susceptible_rate = pressure[s_mask]
            if susceptible_scale is not None:
                susceptible_rate = susceptible_rate * susceptible_scale
            out[s_mask] = susceptible_rate
            if e_mask.any():
                out[e_mask] = lognormal_hazard_stable(
                    age[e_mask], self._mu_ei, self._sig_ei
                )
            if i_mask.any():
                out[i_mask] = lognormal_hazard_stable(
                    age[i_mask], self._mu_ir, self._sig_ir
                )
            return out

        # Dense computation keeps fixed shapes and modifies the caller's
        # buffer in place for CUDA Graph capture.
        rate_s = pressure if susceptible_scale is None else pressure * susceptible_scale
        hazard_e = lognormal_hazard_stable(age, self._mu_ei, self._sig_ei)
        hazard_i = lognormal_hazard_stable(age, self._mu_ir, self._sig_ir)
        out.copy_(torch.where(s_mask, rate_s, out))
        out.copy_(torch.where(e_mask, hazard_e, out))
        out.copy_(torch.where(i_mask, hazard_i, out))
        return out


    def compute_infectivity(
        self,
        age: torch.Tensor,
        state: torch.Tensor,
        out: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Compute per-node infectivity for non-Markovian edge transmission.

        Two modes controlled by self.transmission_mode:
          "constant":      infectivity[j] = beta for I-nodes (Markovian-equivalent)
          "age_dependent": infectivity[j] = beta * h_IR(age[j]) (source-node compromise)

        Args:
            age: [N] tensor of holding times.
            state: [N] tensor of current states.
            out: Optional output tensor.

        Returns:
            [N] tensor of infectivity values.
        """
        if out is None:
            out = torch.zeros_like(age)
        else:
            out.zero_()

        i_mask = state == self.infected

        if self.transmission_mode == "age_dependent":
            # Source-node compromise: infectivity varies with infection age
            hazard_all = lognormal_hazard_stable(
                torch.clamp(age, min=1e-10), self._mu_ir, self._sig_ir
            )
            out.copy_(torch.where(i_mask, self._beta_t * hazard_all, out))
        else:
            # Constant beta (default): matches original RenewalEngine semantics
            out.copy_(torch.where(i_mask, self._beta_t, out))

        return out

    def compute_rates_nonmarkov(
        self,
        age: torch.Tensor,
        state: torch.Tensor,
        pressure: torch.Tensor,
        out: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Compute transition rates for non-Markovian edge mode.

        In this mode, pressure already encodes beta * h_IR via the
        infectivity pre-pass. S->E rate = pressure directly.
        E->I and I->R hazards are unchanged.

        Args:
            age: [N] tensor of holding times.
            state: [N] tensor of current states.
            pressure: [N] tensor from FlashNeighborInfectivity (already
                      includes beta * age-dependent infectivity).
            out: Optional output tensor.

        Returns:
            [N] tensor of hazard rates.
        """
        return self._compute_rates_impl(
            age,
            state,
            pressure,
            susceptible_scale=None,
            out=out,
        )

    def apply_transitions(
        self,
        state: torch.Tensor,
        event_mask: torch.Tensor,
        out: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Apply state transitions."""
        if out is None:
            out = state.clone()
        else:
            out.copy_(state)

        # S -> E
        out[event_mask & (state == self.susceptible)] = self.exposed
        # E -> I
        out[event_mask & (state == self.exposed)] = self.infected
        # I -> R
        out[event_mask & (state == self.infected)] = self.recovered

        return out


# Capture fused-kernel semantic hooks after the class is complete. Comparing
# against ``SEIRModel.<name>`` later is insufficient because a class-level
# monkeypatch would otherwise move both the implementation and its purported
# reference identity together.
_SEIR_FUSED_BUILTIN_HOOKS = tuple(
    (name, getattr(SEIRModel, name))
    for name in (
        "prepare",
        "compute_rates",
        "compute_rates_nonmarkov",
        "compute_infectivity",
        "_compute_rates_impl",
        "apply_transitions",
    )
)

# The Markovian Triton pipeline bypasses these hooks in exactly the same way the
# fused renewal kernels bypass the SEIR ones, so its dispatch gate needs the same
# reference identities to compare against.
_SIS_FUSED_BUILTIN_HOOKS = tuple(
    (name, getattr(SISModel, name))
    for name in ("prepare", "compute_rates", "apply_transitions")
)

_SIR_FUSED_BUILTIN_HOOKS = tuple(
    (name, getattr(SIRModel, name))
    for name in ("prepare", "compute_rates", "apply_transitions")
)
