"""
Speculative decoding acceptance engine (Leviathan et al. / Chen et al.).

Implements:
- sequential draft verification with ratio acceptance α = min(1, q/p)
- residual resampling on rejection from norm(max(0, q - p))
- expected acceptance-rate estimator
- tree-draft path scoring (independent branches, best prefix)
- deterministic RNG for tests/benchmarks
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple


@dataclass(frozen=True)
class DraftResult:
    accepted_tokens: Tuple[int, ...]
    n_accepted: int
    rejected_at: Optional[int]  # index into draft where rejection happened; None if all accepted
    bonus_token: Optional[int]  # sampled from residual / target on rejection or after full accept
    acceptance_rate: float  # n_accepted / len(draft)


@dataclass(frozen=True)
class TreePathResult:
    path_id: int
    result: DraftResult
    score: float  # sum log q along accepted prefix


class SpeculativeEngine:
    """Draft-model speculative sampling verified by a target distribution."""

    def __init__(self, acceptance_threshold: float = 0.0, seed: Optional[int] = None):
        """
        acceptance_threshold: optional hard floor on α (0 = pure speculative sampling).
        seed: if set, uses a private Random instance for reproducibility.
        """
        self.threshold = float(acceptance_threshold)
        self._rng = random.Random(seed)

    def set_seed(self, seed: int) -> None:
        self._rng.seed(seed)

    @staticmethod
    def acceptance_prob(p_draft: float, p_target: float) -> float:
        """α_i = min(1, q_i / p_i) with q=target, p=draft."""
        p = max(float(p_draft), 1e-12)
        q = max(float(p_target), 0.0)
        return min(1.0, q / p)

    def evaluate_draft(
        self,
        draft_tokens: Sequence[int],
        target_probs: Sequence[float],
        draft_probs: Sequence[float],
        residual_vocab: Optional[Sequence[Tuple[int, float]]] = None,
        target_bonus_dist: Optional[Sequence[Tuple[int, float]]] = None,
    ) -> Tuple[List[int], int]:
        """
        Backward-compatible API: returns (accepted_token_list, count).
        """
        result = self.verify_draft(
            draft_tokens,
            target_probs,
            draft_probs,
            residual_vocab=residual_vocab,
            target_bonus_dist=target_bonus_dist,
        )
        return list(result.accepted_tokens), result.n_accepted

    def verify_draft(
        self,
        draft_tokens: Sequence[int],
        target_probs: Sequence[float],
        draft_probs: Sequence[float],
        residual_vocab: Optional[Sequence[Tuple[int, float]]] = None,
        target_bonus_dist: Optional[Sequence[Tuple[int, float]]] = None,
    ) -> DraftResult:
        if not (len(draft_tokens) == len(target_probs) == len(draft_probs)):
            raise ValueError("draft_tokens, target_probs, draft_probs must be equal length")

        accepted: List[int] = []
        rejected_at: Optional[int] = None
        bonus: Optional[int] = None

        for i, tok in enumerate(draft_tokens):
            alpha = self.acceptance_prob(draft_probs[i], target_probs[i])
            if self.threshold > 0:
                alpha = alpha if alpha >= self.threshold else 0.0
            u = self._rng.random()
            if u <= alpha:
                accepted.append(int(tok))
            else:
                rejected_at = i
                # Residual r = norm(max(0, q - p)) over provided vocab, else fallback token
                if residual_vocab is not None:
                    bonus = self._sample_residual(residual_vocab, draft_probs[i], target_probs[i], tok)
                elif target_bonus_dist is not None:
                    bonus = self._sample_categorical(target_bonus_dist)
                break

        if rejected_at is None and target_bonus_dist is not None and draft_tokens:
            # Standard speculative decoding: sample one extra token from target after full accept
            bonus = self._sample_categorical(target_bonus_dist)

        n = len(accepted)
        rate = n / len(draft_tokens) if draft_tokens else 0.0
        return DraftResult(
            accepted_tokens=tuple(accepted),
            n_accepted=n,
            rejected_at=rejected_at,
            bonus_token=bonus,
            acceptance_rate=rate,
        )

    def _sample_residual(
        self,
        vocab: Sequence[Tuple[int, float]],
        p_draft_tok: float,
        p_target_tok: float,
        rejected_tok: int,
    ) -> int:
        """
        Build residual distribution: for each token v, r(v) ∝ max(0, q(v) - p(v)).
        When only per-step scalars are known for the rejected token, approximate by
        reweighting the provided (token, q) pairs with a draft mass on rejected_tok.
        """
        masses: List[Tuple[int, float]] = []
        for tok, q in vocab:
            p = p_draft_tok if tok == rejected_tok else 0.0
            r = max(0.0, float(q) - p)
            if r > 0:
                masses.append((int(tok), r))
        if not masses:
            # fallback: highest q
            return max(vocab, key=lambda t: t[1])[0]
        return self._sample_categorical(masses)

    def _sample_categorical(self, dist: Sequence[Tuple[int, float]]) -> int:
        total = sum(max(0.0, w) for _, w in dist)
        if total <= 0:
            return int(dist[0][0])
        u = self._rng.random() * total
        acc = 0.0
        for tok, w in dist:
            acc += max(0.0, w)
            if u <= acc:
                return int(tok)
        return int(dist[-1][0])

    def expected_acceptance_rate(
        self,
        target_probs: Sequence[float],
        draft_probs: Sequence[float],
    ) -> float:
        """E[accepted fraction] under independence ≈ mean_i α_i (length-normalized geometric prefix)."""
        if not target_probs:
            return 0.0
        alphas = [self.acceptance_prob(p, q) for p, q in zip(draft_probs, target_probs)]
        # Expected number of accepted tokens for a length-γ draft:
        # E[N] = sum_{k=0}^{γ-1} Prod_{i=0}^{k-1} α_i * (implicit continue)
        #       = sum_{k=1}^{γ} Prod_{i=0}^{k-1} α_i
        expected_n = 0.0
        prefix = 1.0
        for a in alphas:
            expected_n += prefix * a
            prefix *= a
        return expected_n / len(alphas)

    def evaluate_tree(
        self,
        paths: Sequence[Dict[str, Sequence]],
    ) -> TreePathResult:
        """
        paths: list of dicts with keys draft_tokens, target_probs, draft_probs.
        Returns the path with the highest accepted-prefix log-score (sum log q).
        """
        if not paths:
            raise ValueError("paths must be non-empty")
        best: Optional[TreePathResult] = None
        for idx, path in enumerate(paths):
            result = self.verify_draft(
                path["draft_tokens"],
                path["target_probs"],
                path["draft_probs"],
            )
            score = 0.0
            for i in range(result.n_accepted):
                q = max(float(path["target_probs"][i]), 1e-12)
                score += math.log(q)
            candidate = TreePathResult(path_id=idx, result=result, score=score)
            if best is None or candidate.score > best.score or (
                candidate.score == best.score and candidate.result.n_accepted > best.result.n_accepted
            ):
                best = candidate
        assert best is not None
        return best

    def benchmark_acceptance(
        self,
        trials: int,
        draft_len: int,
        target_mean: float = 0.8,
        draft_mean: float = 0.7,
    ) -> Dict[str, float]:
        """Monte-Carlo mean acceptance rate under synthetic Beta-like probs."""
        rates: List[float] = []
        for t in range(trials):
            # deterministic synthetic probs from rng
            target = [min(0.99, max(0.01, self._rng.gauss(target_mean, 0.05))) for _ in range(draft_len)]
            draft = [min(0.99, max(0.01, self._rng.gauss(draft_mean, 0.05))) for _ in range(draft_len)]
            tokens = list(range(draft_len))
            res = self.verify_draft(tokens, target, draft)
            rates.append(res.acceptance_rate)
        mean = sum(rates) / len(rates) if rates else 0.0
        var = sum((r - mean) ** 2 for r in rates) / max(1, len(rates) - 1) if len(rates) > 1 else 0.0
        return {"mean_acceptance_rate": mean, "std": math.sqrt(var), "trials": float(trials)}
