# SCENT evaluation

SCENT (Sum of Concepts, Exactly Named and Traced) is a proposed Arsenic eval architecture. `scent/SPEC.md` is the design specification. This directory will hold the format specification, the libtrioxide-side SCENT code, the tooling, and tests as the work lands.

## Why

TROXNNUE predicts one scalar from a dense hidden layer that mixes every feature into every unit. That makes the evaluation hard to inspect and debug, makes strength depend on hundreds of millions of labeled positions, lets a teacher's blind spots pass to the student, and gives little return for extra width. The existing measurements behind those claims are in `tools/nnue/README.md` and `CHANGELOG.md`.

SCENT keeps the incremental integer accumulators, dual perspectives, SCReLU activations, quantized weights, and material output buckets. It replaces the single hidden layer with named concept blocks that own disjoint feature sets, and it puts each block's output next to a handcrafted anchor with a hard residual bound. The score is an exact sum of named terms.

## Specification status

The specification covers v1 and v2:

- v1: concept blocks over piece-square rows, piece-count features, and a side-to-move constant; exact handcrafted anchors with zero-residual initialization and an `endgame` concept for the KPK lookup override; bounded concept residuals; explicit named interactions; the `SCENT` file format with feature group table and per-bucket bounds; an exact evaluation trace; defined concept metrics and invariants; quantization audits; and the first trainer changes. Endgame health is a minor goal: endgame anchors are traced, per-concept validation is split by phase, and an endgame validation slice reports metrics without dedicated endgame modeling yet.
- v2: sparse bitboard motif features for pawn structure, king safety, activity, threats, and space; outcome calibration; dual-teacher disagreement abstention; truth-set bias profiles; active labeling; the residual analyzer that drives gated concept growth; and a dedicated endgame target using endgame features, tablebase truth labels, per-bucket `active_buckets` concepts, and an endgame truth and match gate.

No SCENT code exists yet. `scent/SPEC.md` is the source of truth for the format and the evaluation contract.
