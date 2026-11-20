"""Tests for speculative decoding engine."""

from __future__ import annotations

import math

import pytest

from speculate_infer.engine import SpeculativeEngine


def test_acceptance_prob_unit_and_ratio():
    assert SpeculativeEngine.acceptance_prob(0.5, 0.8) == pytest.approx(1.0)
    assert SpeculativeEngine.acceptance_prob(0.8, 0.4) == pytest.approx(0.5)
    assert SpeculativeEngine.acceptance_prob(0.0, 0.3) == pytest.approx(1.0)


def test_full_accept_when_target_dominates_draft():
    eng = SpeculativeEngine(seed=0)
    tokens = [1, 2, 3]
    # q >= p always => α = 1
    target = [0.9, 0.9, 0.9]
    draft = [0.5, 0.5, 0.5]
    res = eng.verify_draft(tokens, target, draft)
    assert res.n_accepted == 3
    assert res.rejected_at is None
    assert res.accepted_tokens == (1, 2, 3)
    assert res.acceptance_rate == pytest.approx(1.0)


def test_immediate_reject_when_alpha_zero_via_threshold():
    eng = SpeculativeEngine(acceptance_threshold=0.99, seed=1)
    tokens = [7, 8]
    target = [0.1, 0.1]
    draft = [0.9, 0.9]  # α ≈ 0.11 < 0.99
    res = eng.verify_draft(tokens, target, draft)
    assert res.n_accepted == 0
    assert res.rejected_at == 0


def test_backward_compatible_evaluate_draft():
    eng = SpeculativeEngine(seed=2)
    acc, count = eng.evaluate_draft([10, 20], [0.95, 0.95], [0.5, 0.5])
    assert count == len(acc)
    assert count == 2


def test_residual_bonus_on_rejection():
    eng = SpeculativeEngine(seed=3)
    # Force rejection at first token: α = 0.1, draw u will often reject; use threshold
    eng = SpeculativeEngine(acceptance_threshold=1.0, seed=3)  # α must be 1 to pass; force reject
    vocab = [(1, 0.1), (2, 0.7), (3, 0.2)]
    res = eng.verify_draft(
        draft_tokens=[1],
        target_probs=[0.1],
        draft_probs=[0.9],
        residual_vocab=vocab,
    )
    assert res.n_accepted == 0
    assert res.bonus_token in {1, 2, 3}


def test_bonus_after_full_accept_from_target_dist():
    eng = SpeculativeEngine(seed=4)
    res = eng.verify_draft(
        draft_tokens=[5],
        target_probs=[0.99],
        draft_probs=[0.5],
        target_bonus_dist=[(42, 1.0)],
    )
    assert res.n_accepted == 1
    assert res.bonus_token == 42


def test_length_mismatch_raises():
    eng = SpeculativeEngine(seed=0)
    with pytest.raises(ValueError):
        eng.verify_draft([1, 2], [0.5], [0.5, 0.5])


def test_expected_acceptance_rate_bounds():
    eng = SpeculativeEngine()
    # all α=1
    rate = eng.expected_acceptance_rate([0.9, 0.9], [0.1, 0.1])
    assert rate == pytest.approx(1.0)
    # all α=0
    rate0 = eng.expected_acceptance_rate([0.0, 0.0], [1.0, 1.0])
    assert rate0 == pytest.approx(0.0)


def test_tree_picks_higher_log_score_path():
    eng = SpeculativeEngine(seed=5)
    paths = [
        {
            "draft_tokens": [1, 2],
            "target_probs": [0.2, 0.2],
            "draft_probs": [0.2, 0.2],
        },
        {
            "draft_tokens": [3, 4],
            "target_probs": [0.95, 0.95],
            "draft_probs": [0.5, 0.5],
        },
    ]
    best = eng.evaluate_tree(paths)
    assert best.path_id == 1
    assert best.result.n_accepted == 2
    assert best.score == pytest.approx(2 * math.log(0.95))


def test_benchmark_acceptance_deterministic_with_seed():
    a = SpeculativeEngine(seed=99).benchmark_acceptance(trials=20, draft_len=4)
    b = SpeculativeEngine(seed=99).benchmark_acceptance(trials=20, draft_len=4)
    assert a == b
    assert 0.0 <= a["mean_acceptance_rate"] <= 1.0
