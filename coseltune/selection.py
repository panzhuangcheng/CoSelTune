"""Answer-first allocation and anchored rotation (Section 3 and Appendix A)."""

import hashlib
import random
from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction


@dataclass(frozen=True)
class Selection:
    """Zero-based state indices. A target position j predicts labels[j + 1]."""

    prefix: tuple[int, ...]
    suffix: tuple[int, ...]
    targets: tuple[int, ...]

    @property
    def positions(self) -> tuple[int, ...]:
        return self.prefix + self.suffix


def _rng(seed: int, example_id: str, domain: str) -> random.Random:
    # Offsets depend on the example, never on the order of a shuffled batch.
    key = f"{seed}:{example_id}:{domain}".encode()
    return random.Random(int.from_bytes(hashlib.sha256(key).digest()[:16], "big"))


def _rotate(values, slots, rng, epoch):
    """One draw per contiguous balanced group, with a fixed random phase."""
    n = len(values)
    for i in range(slots):
        lo, hi = i * n // slots, (i + 1) * n // slots
        width = hi - lo
        yield values[lo + (rng.randrange(width) + epoch) % width]


def select(
    labels: Sequence[int],
    prefix_length: int,
    *,
    example_id: str,
    epoch: int = 0,
    budget: float | str | Fraction = "0.1",
    seed: int = 734003,
    schedule: str = "rotate",
) -> Selection:
    """Select backward states for one unpadded sequence, keeping all forward tokens.

    Pass unshifted labels with -100 for ignored tokens, including the prompt.
    The prefix ends *before* the first supervised prediction state. Use the
    same example_id on every pass. The other schedules are paper controls.
    """
    n, d = len(labels), prefix_length
    if type(d) is not int or not 0 < d < n:
        raise ValueError("Expected 0 < prefix_length < sequence length")
    if type(epoch) is not int or epoch < 0:
        raise ValueError("epoch must be a non-negative integer")
    if schedule not in {"rotate", "fixed", "no_anchors", "uniform", "split", "suffix_only"}:
        raise ValueError(f"Unknown schedule {schedule!r}")
    ratio = Fraction(str(budget))
    if not 0 < ratio <= 1:
        raise ValueError("budget must be in (0, 1]")
    cap = n * ratio.numerator // ratio.denominator
    if cap == 0:
        raise ValueError("No backward slots. Increase the budget or sequence length.")
    # Training passes CPU lists to avoid synchronizing on individual GPU labels.
    answers = [i for i, label in enumerate(labels[1:]) if int(label) != -100]
    if not answers or answers[0] < d:
        raise ValueError("Every supervised prediction must be in the suffix, with at least one target")

    k = min(n - d, cap)
    prefix_slots = cap - k
    if schedule == "suffix_only":
        prefix_slots = 0
    elif schedule == "split":
        prefix_slots = cap // 5
        k = cap - prefix_slots
        if prefix_slots > d or k > n - d:
            raise ValueError("The 2% prefix control requires a sufficiently long prefix and suffix")

    def rng(domain):
        return _rng(seed, example_id, domain)

    prefix = tuple(sorted(rng(f"doc_random:exp{epoch}").sample(range(d), prefix_slots)))
    if k == n - d:
        return Selection(prefix, tuple(range(d, n)), tuple(answers))
    if len(answers) <= k:
        required = set(answers)
        pool = [j for j in range(d, n) if j not in required]
        fill = rng("suffix_fill").sample(pool, k - len(answers))
        return Selection(prefix, tuple(sorted(answers + fill)), tuple(answers))
    if schedule == "uniform":
        chosen = sorted(rng(f"suffix_uniform:exp{epoch}").sample(answers, k))
    elif schedule == "no_anchors":
        chosen = list(_rotate(answers, k, rng("suffix_strata_no_anchors"), epoch))
    else:
        if k < 3:
            raise ValueError("An overflowing reply needs at least three suffix slots for rotation")
        phase = 0 if schedule == "fixed" else epoch
        inside = _rotate(answers[1:-1], k - 2, rng("suffix_strata"), phase)
        chosen = [answers[0], *inside, answers[-1]]
    return Selection(prefix, tuple(chosen), tuple(chosen))
