"""MatrixGame-style measured local-plateau controller."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from statistics import median


@dataclass
class PlateauPolicy:
    stop_at_first_plateau: bool = False
    window: int = 30
    quiet_windows: int = 2
    relative_tolerance: float = 1e-2
    absolute_tolerance: float = 1e-4
    learning_rates: tuple[float, ...] = (0.01, 0.003, 0.0009)
    wall_cap_seconds: float | None = 12 * 3600
    phase: int = 0
    losses: list[float] = field(default_factory=list)
    bests: list[float] = field(default_factory=list)
    phase_start: int = 0
    events: list[dict] = field(default_factory=list)

    def tolerance(self, best: float) -> float:
        return max(self.absolute_tolerance, self.relative_tolerance * abs(best))

    def observe(self, loss: float, elapsed: float) -> dict:
        if not math.isfinite(loss):
            return {"action": "invalid_loss", "converged": False}
        self.losses.append(float(loss))
        self.bests.append(
            min(loss, self.bests[-1]) if self.bests else float(loss)
        )
        if self.wall_cap_seconds is not None and elapsed >= self.wall_cap_seconds:
            return {"action": "budget_exhausted", "converged": False}
        span = self.window * self.quiet_windows
        available = len(self.losses) - self.phase_start - 1
        if available < span:
            return {
                "action": "continue",
                "converged": False,
                "phase": self.phase,
                "phase_updates": available,
                "required_phase_updates": span,
            }
        first = len(self.losses) - 1 - span
        tolerance = self.tolerance(self.bests[-1])
        gains = [
            self.bests[first + index * self.window]
            - self.bests[first + (index + 1) * self.window]
            for index in range(self.quiet_windows)
        ]
        total = self.bests[first] - self.bests[-1]
        median_gain = median(self.losses[first + 1 : first + 1 + self.window]) - median(
            self.losses[-self.window :]
        )
        tail = self.losses[-self.window :]
        slopes = [
            (tail[j] - tail[i]) / (j - i)
            for i in range(len(tail))
            for j in range(i + 1, len(tail))
        ]
        projected_decline = max(0.0, -median(slopes) * self.window)
        quiet = (
            total <= tolerance
            and all(gain <= tolerance for gain in gains)
            and median_gain <= tolerance
            and projected_decline <= tolerance
        )
        result = {
            "action": "continue",
            "converged": False,
            "phase": self.phase,
            "tolerance": tolerance,
            "best_gain": total,
            "window_best_gains": gains,
            "median_gain": median_gain,
            "projected_tail_decline": projected_decline,
            "phase_updates": available,
        }
        if quiet:
            result["action"] = (
                "reduce_lr"
                if not self.stop_at_first_plateau and self.phase < len(self.learning_rates) - 1
                else "verify_neighborhood"
            )
            self.events.append({"at": len(self.losses) - 1, **result})
        return result

    def begin_lower_rate(self, best_loss: float) -> None:
        if self.phase >= len(self.learning_rates) - 1:
            raise RuntimeError("No lower learning-rate phase remains")
        self.phase += 1
        self.begin_phase(best_loss)

    def begin_phase(self, best_loss: float) -> None:
        self.losses.append(float(best_loss))
        self.bests.append(min(self.bests[-1], best_loss))
        self.phase_start = len(self.losses) - 1

    def confirm_neighborhood(
        self, baseline: float, candidates: list[float], elapsed: float
    ) -> dict:
        if self.wall_cap_seconds is not None and elapsed >= self.wall_cap_seconds:
            return {"action": "budget_exhausted", "converged": False}
        if not self.stop_at_first_plateau and self.phase != len(self.learning_rates) - 1:
            raise RuntimeError("Neighborhood verification requires the final LR phase")
        if not candidates or not all(math.isfinite(value) for value in candidates):
            return {"action": "unverified_neighborhood", "converged": False}
        improvement = baseline - min([baseline, *candidates])
        tolerance = self.tolerance(baseline)
        if improvement > tolerance:
            return {
                "action": "continue_from_probe",
                "converged": False,
                "improvement": improvement,
                "tolerance": tolerance,
            }
        return {
            "action": "practical_plateau" if self.stop_at_first_plateau else "local_plateau_verified",
            "converged": not self.stop_at_first_plateau,
            "improvement": improvement,
            "tolerance": tolerance,
            "scope": (
                "Measured local plateau at specified tolerances and tested "
                "directions; not a global optimum or unreachable-target proof."
            ),
        }

    def state(self) -> dict:
        return asdict(self)
