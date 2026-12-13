"""Release gate for hands-free naming. Never train on predicted identities."""
from dataclasses import dataclass
import math

from .storage import MODEL


@dataclass(frozen=True)
class Evidence:
    model: str
    known: int
    unknown: int
    assigned: int
    wrong: int
    independent: bool
    representative: bool

    @property
    def coverage(self):
        return self.assigned / (self.known + self.unknown) if self.known + self.unknown else 0.0

    def eligible(self):
        if not (self.model == MODEL and self.independent and self.representative
                and self.unknown > 0 and self.known > 0
                and 0 <= self.wrong <= self.assigned <= self.known + self.unknown
                and self.assigned >= 299 and self.assigned - self.wrong <= self.known
                and 100 * self.wrong <= self.assigned):
            return False
        # One-sided exact binomial test at precision 0.99 and alpha 0.05.
        n = self.assigned
        prob = math.fsum(math.exp(math.lgamma(n+1) - math.lgamma(i+1) - math.lgamma(n-i+1)
                                  + i*math.log(0.01) + (n-i)*math.log(0.99))
                         for i in range(self.wrong+1))
        return prob <= 0.05


# LibriSpeech test-clean is independent, but not representative of meetings.
# Replace only together with independently reviewed evaluation of the exact policy.
EVALUATION = Evidence(MODEL, 19, 10, 17, 0, True, False)


def enabled(requested):
    if not requested:
        return False
    if not EVALUATION.eligible():
        print("Автоподпись недоступна. Точность 99% ещё не подтверждена. "
              "Используется подтверждение имён.")
        return False
    return True
