"""Compile a frozen, single-slot evidence reader into six exact states.

The caller owns the checkpoint identities and a deterministic batch-independent
predictor. Each result includes the original confidence and route. This is a
snapshot, with no cross-checkpoint or multi-candidate reuse.
"""

from dataclasses import dataclass

STATES = tuple(
    (2, 0, 0, 0, hit, 0, match, 0, negative)
    for negative in (0, 1)
    for hit, match in ((0, 0), (1, 0), (1, 1))
)


@dataclass(frozen=True)
class EvidenceTable:
    identities: tuple
    results: tuple

    @classmethod
    def compile(cls, identities, predict):
        identities = tuple(identities)
        if not identities or any(type(d) is not str or not d for d in identities):
            raise ValueError("expected frozen checkpoint identities")
        results = tuple(tuple(tuple(p) for p in row) for row in predict([list(s) for s in STATES]))
        if len(results) != 6 or any(len(row) != len(identities) for row in results):
            raise ValueError("invalid model output")
        return cls(identities, results)

    def predict(self, identities, features):
        if tuple(identities) != self.identities:
            raise ValueError("stale evidence table")
        predictions = []
        for x in features:
            if len(x) != 9 or any(type(v) is not int for v in x):
                raise ValueError("expected integer evidence cues")
            i = x[4] + x[6] + 3 * x[8]
            if not 0 <= i < 6 or tuple(x) != STATES[i]:
                raise ValueError("unsupported evidence state")
            predictions.append(self.results[i])
        return predictions
