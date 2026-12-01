"""Statuses and the acceptance gate.

The existing non-scripture packages stay ``review_required`` with human
approval absent. This module does not change those records.

``accepted`` is reachable only through ``decide`` when the automated
policy is both selected and explicitly authorized. That acceptance records
``acceptance_basis='automated_policy'`` and does not claim scholarly accuracy.
The default policy leaves a clean page at ``ai_reviewed`` because this
project still requires a human approval that is not available here.
"""

from __future__ import annotations

from dataclasses import dataclass


DRAFT = "draft"
AI_REVIEWED = "ai_reviewed"
NEEDS_REVIEW = "needs_review"
ACCEPTED = "accepted"
REJECTED = "rejected"
STATUSES = frozenset({DRAFT, AI_REVIEWED, NEEDS_REVIEW, ACCEPTED, REJECTED})

HUMAN_REQUIRED = "human_required"
AUTOMATED_POLICY = "automated_policy"
POLICIES = frozenset({HUMAN_REQUIRED, AUTOMATED_POLICY})

_TRANSITIONS = {
    DRAFT: frozenset({AI_REVIEWED, NEEDS_REVIEW, REJECTED}),
    AI_REVIEWED: frozenset({NEEDS_REVIEW, ACCEPTED, REJECTED}),
    NEEDS_REVIEW: frozenset({AI_REVIEWED, REJECTED}),
    ACCEPTED: frozenset(),
    REJECTED: frozenset(),
}


class InvalidStatusTransition(ValueError):
    """A status change is not allowed."""


@dataclass(frozen=True)
class Gate:
    """One acceptance condition. A true result is not scholarly verification."""

    code: str
    passed: bool
    detail: str


@dataclass(frozen=True)
class Decision:
    """The status a page may move to, plus the evidence for that move."""

    status: str
    reason: str
    gates: tuple[Gate, ...]
    acceptance_basis: str | None
    certifies_scholarly_accuracy: bool
    certifies_semantic_accuracy: bool
    human_approval: str
    policy: str
    via_policy: bool

    def __post_init__(self) -> None:
        if self.status not in STATUSES:
            raise ValueError("Unknown workflow status")
        if self.certifies_scholarly_accuracy or self.certifies_semantic_accuracy:
            raise ValueError("Acceptance does not certify scholarly or semantic accuracy")
        if self.status == ACCEPTED and self.acceptance_basis != AUTOMATED_POLICY:
            raise ValueError("Accepted status requires the automated policy basis")
        if self.status == ACCEPTED and not self.via_policy:
            raise ValueError("Accepted status is only produced by the acceptance policy")


@dataclass(frozen=True)
class ReviewState:
    """Facts the policy may use. Model confidence is stored and ignored."""

    validation_passed: bool
    review_completed: bool
    uncertain: bool
    blocking_findings: int
    unresolved_terms: int
    stopped_reason: str
    model_reported_confidence: float | None = None


def assert_transition(current: str, new: str, *, via_policy: bool = False) -> None:
    """Refuse a status change outside the allowed graph."""
    if current not in STATUSES or new not in STATUSES:
        raise InvalidStatusTransition("Unknown workflow status")
    if new == ACCEPTED and not via_policy:
        raise InvalidStatusTransition(
            "accepted is only available through the acceptance policy"
        )
    if new not in _TRANSITIONS[current]:
        raise InvalidStatusTransition(f"Cannot move from {current} to {new}")


def transition_history(decision: Decision) -> tuple[str, ...]:
    """Record the path from draft to the decision, including the policy step."""
    if decision.status == DRAFT:
        return (DRAFT,)
    if decision.status == ACCEPTED:
        assert_transition(DRAFT, AI_REVIEWED)
        assert_transition(AI_REVIEWED, ACCEPTED, via_policy=True)
        return (DRAFT, AI_REVIEWED, ACCEPTED)
    assert_transition(DRAFT, decision.status, via_policy=decision.via_policy)
    return (DRAFT, decision.status)


def evaluate_gates(state: ReviewState) -> tuple[Gate, ...]:
    """Required gates. Confidence is listed so the audit shows it was ignored."""
    stopped = bool(state.stopped_reason)
    return (
        Gate(
            "review_completed",
            state.review_completed,
            "A review stage has recorded its findings. Structural validation alone cannot accept.",
        ),
        Gate(
            "validation_passed",
            state.validation_passed,
            "Deterministic checks reported no failed item. This does not establish meaning.",
        ),
        Gate(
            "reviewer_not_uncertain",
            not state.uncertain,
            "An uncertain review cannot be accepted.",
        ),
        Gate(
            "no_blocking_findings",
            state.blocking_findings == 0,
            "Severe and moderate review findings withhold acceptance. Minor findings do not.",
        ),
        Gate(
            "no_unresolved_terminology",
            state.unresolved_terms == 0,
            "Unresolved terminology withholds acceptance.",
        ),
        Gate(
            "retries_settled",
            not stopped,
            state.stopped_reason or "Correction stopped without an open failure.",
        ),
        Gate(
            "model_confidence_ignored",
            True,
            "Model-reported confidence is ignored and is not evidence.",
        ),
    )


def decide(state: ReviewState, *, policy: str, automated_acceptance_authorized: bool) -> Decision:
    """Choose a status. The default policy does not accept."""
    if policy not in POLICIES:
        raise ValueError("Unknown acceptance policy")
    gates = evaluate_gates(state)
    # Confidence is not a gate input. A missing review cannot be saved by it.
    blocking_gate_failed = any(not gate.passed and gate.code != "model_confidence_ignored" for gate in gates)
    if not state.review_completed:
        return _decision(
            NEEDS_REVIEW,
            "Review has not been recorded. Validation and model confidence cannot accept a translation.",
            gates,
            policy,
        )
    if blocking_gate_failed:
        return _decision(
            NEEDS_REVIEW,
            _withhold_reason(state),
            gates,
            policy,
        )
    if policy == AUTOMATED_POLICY and automated_acceptance_authorized:
        return Decision(
            status=ACCEPTED,
            reason=(
                "Automated acceptance policy authorized this synthetic or configured run. "
                "This is not independently verified scholarly accuracy."
            ),
            gates=gates,
            acceptance_basis=AUTOMATED_POLICY,
            certifies_scholarly_accuracy=False,
            certifies_semantic_accuracy=False,
            human_approval="not_a_human_approval",
            policy=policy,
            via_policy=True,
        )
    withheld = (
        "The existing project requires explicit human approval. "
        "Automated acceptance was not authorized, so this page stays ai_reviewed."
    )
    if policy == AUTOMATED_POLICY and not automated_acceptance_authorized:
        withheld = (
            "The automated policy was named, but authorization was not set. "
            "The existing human-approval requirement still withholds acceptance."
        )
    return Decision(
        status=AI_REVIEWED,
        reason=withheld,
        gates=gates,
        acceptance_basis=None,
        certifies_scholarly_accuracy=False,
        certifies_semantic_accuracy=False,
        human_approval="absent",
        policy=policy,
        via_policy=False,
    )


def reject(reason: str, *, current: str) -> Decision:
    """Record an explicit rejection. This is not inferred from a model score."""
    if not reason.strip():
        raise ValueError("A rejection needs a reason")
    assert_transition(current, REJECTED)
    return Decision(
        status=REJECTED,
        reason=reason.strip(),
        gates=(),
        acceptance_basis=None,
        certifies_scholarly_accuracy=False,
        certifies_semantic_accuracy=False,
        human_approval="absent",
        policy=HUMAN_REQUIRED,
        via_policy=False,
    )


def _decision(status: str, reason: str, gates: tuple[Gate, ...], policy: str) -> Decision:
    return Decision(
        status=status,
        reason=reason,
        gates=gates,
        acceptance_basis=None,
        certifies_scholarly_accuracy=False,
        certifies_semantic_accuracy=False,
        human_approval="absent",
        policy=policy,
        via_policy=False,
    )


def _withhold_reason(state: ReviewState) -> str:
    if state.uncertain:
        return "The reviewer is uncertain. The page needs review and is not accepted."
    if state.blocking_findings:
        return "Blocking review findings remain. The page needs review and is not accepted."
    if not state.validation_passed:
        return "Deterministic validation failed. The page needs review and is not accepted."
    if state.unresolved_terms:
        return "Unresolved terminology remains. The page needs review and is not accepted."
    if state.stopped_reason:
        return state.stopped_reason
    return "Acceptance gates did not pass."
