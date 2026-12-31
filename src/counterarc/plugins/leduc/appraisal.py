"""Sunk-cost EV appraisal, credal branch builder, hindsight scoring, and config."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence

from pydantic import BaseModel, ConfigDict, Field

from counterarc.core.epistemic_ir import (
    ActionCandidate,
    ActionLikelihoodOp,
    CredalLeafSpec,
    OutcomeBranchSpec,
    PointLeafSpec,
)

from .engine import LEDUC_DECK_CODES
from .epistemics import pov_showdown_equity, public_action_card_likelihoods


class LeducScoringConfig(BaseModel):
    """Typed scoring and EV normalization parameters for Leduc Hold'em."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    action_ev_span_bb: float = Field(default=12.0, gt=0.0)
    duplicate_ev_span_bb: float = Field(default=8.0, gt=0.0)
    reasoning_fallback_penalty: float = Field(default=0.15, ge=0.0)
    duplicate_ev_weight: float = Field(default=0.85, ge=0.0, le=1.0)
    calibration_weight: float = Field(default=0.10, ge=0.0, le=1.0)
    clean_draft_weight: float = Field(default=0.05, ge=0.0, le=1.0)
    credal_half_width: float = Field(default=0.11, ge=0.0, le=0.5)
    raise_continue_upper_half_width: float = Field(default=0.12, ge=0.0, le=0.5)
    base_confidence: float = Field(default=0.80, ge=0.0, le=1.0)
    base_risk: float = Field(default=0.15, ge=0.0, le=1.0)
    horizon_alpha_preflop: float = Field(default=0.06, ge=0.0, le=1.0)
    horizon_alpha_postflop: float = Field(default=0.03, ge=0.0, le=1.0)

    def normalize_action_delta(self, delta_chips: float, big_blind: float) -> float:
        """Maps sunk-cost delta vs folding now onto ``[0, 1]`` centered at ``0.5``."""
        bb = max(1e-9, float(big_blind))
        val = 0.5 + (float(delta_chips) / bb) / float(self.action_ev_span_bb)
        if not math.isfinite(val):
            return 0.5
        return max(0.0, min(1.0, val))

    def normalize_duplicate_ev(self, p0_bb: float, p1_bb: float) -> float:
        """Maps duplicate-deal sum of BB payoffs onto ``[0, 1]`` (``0.5`` = breakeven)."""
        val = 0.5 + (float(p0_bb) + float(p1_bb)) / float(self.duplicate_ev_span_bb)
        if not math.isfinite(val):
            return 0.0
        return max(0.0, min(1.0, val))


DEFAULT_LEDUC_SCORING_CONFIG = LeducScoringConfig()


def _estimate_opponent_raise_response(
    *,
    my_card: str,
    public_card: str | None,
    opp_probs: Mapping[str, float],
    round_idx: int,
    raise_amt: float,
    raises_made: int,
    opp_call_count: int = 0,
    opp_fold_count: int = 0,
) -> tuple[float, float, dict[str, float], dict[str, float]]:
    """Analytical Bayes estimate of opponent fold/call response to a raise."""
    next_fold_l = public_action_card_likelihoods(
        "fold",
        public_card=public_card,
        round_idx=round_idx,
        to_call=int(raise_amt),
        raises_made=raises_made + 1,
    )
    next_call_l = public_action_card_likelihoods(
        "call",
        public_card=public_card,
        round_idx=round_idx,
        to_call=int(raise_amt),
        raises_made=raises_made + 1,
    )
    fold_mass = 0.0
    call_mass = 0.0
    called_probs: dict[str, float] = {}
    for c_code in LEDUC_DECK_CODES:
        if c_code == my_card or (public_card is not None and c_code == public_card):
            continue
        p_c = max(0.0, float(opp_probs.get(c_code, 0.0)))
        f_w = float(next_fold_l[c_code])
        c_w = float(next_call_l[c_code])
        denom = f_w + c_w
        p_fold_given_c = (f_w / denom) if denom > 0.0 else 0.25
        fold_mass += p_c * p_fold_given_c
        call_w = p_c * (1.0 - p_fold_given_c)
        call_mass += call_w
        called_probs[c_code] = call_w
    total_resp = fold_mass + call_mass
    raw_fold_prob = (fold_mass / total_resp) if total_resp > 0.0 else 0.25
    opp_faced = int(opp_call_count) + int(opp_fold_count)
    if opp_faced > 0:
        obs_fold_rate = float(opp_fold_count) / float(opp_faced)
        fold_prob = 0.75 * raw_fold_prob + 0.25 * obs_fold_rate
    else:
        fold_prob = raw_fold_prob
    eq_called = (
        pov_showdown_equity(my_card, public_card, called_probs)
        if call_mass > 0.0
        else pov_showdown_equity(my_card, public_card, opp_probs)
    )
    return float(fold_prob), float(eq_called), next_fold_l, next_call_l


def build_bet_action_candidates(
    *,
    actor_id: str,
    opponent_id: str,
    legal_actions: Sequence[str],
    my_card: str,
    public_card: str | None,
    opp_probs: Mapping[str, float],
    round_idx: int,
    pot: float,
    to_call: float,
    raise_amount: float,
    raises_made: int,
    big_blind: float,
    r1_checks: int,
    opp_call_count: int = 0,
    opp_fold_count: int = 0,
    scoring: LeducScoringConfig = DEFAULT_LEDUC_SCORING_CONFIG,
) -> tuple[ActionCandidate, ...]:
    """Constructs POV-strict typed ``ActionCandidate``s with sunk-cost EV & credal leaves."""
    legal = tuple(str(act) for act in legal_actions)
    eq = pov_showdown_equity(my_card, public_card, opp_probs)
    bb = float(big_blind)
    pot_odds = (to_call / (pot + to_call)) if to_call > 0.0 else 0.0
    equity_margin = eq - pot_odds

    fold_prob, eq_called, next_fold_l, next_call_l = _estimate_opponent_raise_response(
        my_card=my_card,
        public_card=public_card,
        opp_probs=opp_probs,
        round_idx=round_idx,
        raise_amt=raise_amount,
        raises_made=raises_made,
        opp_call_count=opp_call_count,
        opp_fold_count=opp_fold_count,
    )

    check_delta_ev = eq * pot
    call_delta_ev = eq * pot + (1.0 - eq) * (-to_call)
    raise_delta_win_called = pot + raise_amount
    raise_delta_lose_called = -(to_call + raise_amount)
    raise_delta_ev = fold_prob * pot + (1.0 - fold_prob) * (
        eq_called * raise_delta_win_called + (1.0 - eq_called) * raise_delta_lose_called
    )
    ev_delta_map = {
        "fold": 0.0,
        "check": check_delta_ev,
        "call": call_delta_ev,
        "raise": raise_delta_ev,
    }

    can_check = "check" in legal
    base_conf = float(scoring.base_confidence)
    base_risk = float(scoring.base_risk)
    credal_hw = float(scoring.credal_half_width)
    raise_upper_hw = float(scoring.raise_continue_upper_half_width)

    candidates: list[ActionCandidate] = []
    for action in legal:
        likelihoods = public_action_card_likelihoods(
            action,
            public_card=public_card,
            round_idx=round_idx,
            to_call=int(to_call),
            raises_made=raises_made,
        )
        is_free_fold = action == "fold" and can_check
        action_delta = float(ev_delta_map.get(action, 0.0))
        ev_delta_bb = action_delta / bb
        risk = 0.95 if is_free_fold else base_risk
        leaf_extra = {
            "round": round_idx,
            "pot": int(pot),
            "to_call": int(to_call),
            "pot_odds": round(pot_odds, 4),
            "pov_equity": round(eq, 4),
            "equity_margin": round(equity_margin, 4),
            "ev_vs_fold_bb": round(ev_delta_bb, 4),
            "is_postflop": public_card is not None,
        }
        if action == "fold":
            if is_free_fold:
                label = f"Fold (FREE FOLD - dominated by check! bayesian_eq={eq:.0%})"
                branches: tuple[tuple[str, float, float, float, float], ...] = (
                    ("free_fold", 1.0, 0.05, 0.99, 0.95),
                )
            else:
                label = (
                    f"Fold (cost=0, EV_vs_fold=+0.00 BB; "
                    f"pot_odds={pot_odds:.0%}, bayesian_eq={eq:.0%})"
                )
                v_fold = scoring.normalize_action_delta(0.0, bb)
                branches = (("fold_preserve_stack", 1.0, v_fold, base_conf, risk),)
        elif action == "check":
            label = (
                f"Check (cost=0 into pot={int(pot)}, bayesian_eq={eq:.0%}, "
                f"EV_vs_fold={ev_delta_bb:+.2f} BB)"
            )
            v_win = scoring.normalize_action_delta(pot, bb)
            v_lose = scoring.normalize_action_delta(0.0, bb)
            branches = (
                ("win_showdown", max(1e-4, eq), v_win, base_conf, risk),
                ("lose_showdown", max(1e-4, 1.0 - max(1e-4, eq)), v_lose, base_conf, risk),
            )
        elif action == "call":
            label = (
                f"Call {int(to_call)} (pot_odds={pot_odds:.0%}, bayesian_eq={eq:.0%}, "
                f"margin={equity_margin:+.0%}, EV_vs_fold={ev_delta_bb:+.2f} BB)"
            )
            v_win = scoring.normalize_action_delta(pot, bb)
            v_lose = scoring.normalize_action_delta(-to_call, bb)
            branches = (
                ("win_showdown", max(1e-4, eq), v_win, base_conf, risk),
                ("lose_showdown", max(1e-4, 1.0 - max(1e-4, eq)), v_lose, base_conf, risk),
            )
        else:  # raise
            label = (
                f"Raise +{int(raise_amount)} (total_add={int(to_call + raise_amount)}, "
                f"fold_eq={fold_prob:.0%}, called_eq={eq_called:.0%}, "
                f"EV_vs_fold={ev_delta_bb:+.2f} BB)"
            )
            v_fold = scoring.normalize_action_delta(pot, bb)
            v_called = scoring.normalize_action_delta(
                eq_called * raise_delta_win_called
                + (1.0 - eq_called) * raise_delta_lose_called,
                bb,
            )
            branches = (
                ("opponent_folds", max(1e-4, fold_prob), v_fold, base_conf, risk),
                (
                    "opponent_continues",
                    max(1e-4, 1.0 - max(1e-4, fold_prob)),
                    v_called,
                    base_conf,
                    risk,
                ),
            )

        bet_ctx = {
            "phase": "betting",
            "round": round_idx,
            "pot": int(pot),
            "to_call": int(to_call),
            "raise_amount": int(raise_amount),
            "raises_made": raises_made,
            "public_card": public_card,
            "is_postflop": public_card is not None,
        }
        ends_hand = (
            (action == "fold" and not is_free_fold)
            or (round_idx == 1 and action == "call" and to_call > 0.0)
            or (round_idx == 1 and action == "check" and r1_checks >= 1)
        )
        preview: ActionLikelihoodOp | None
        if ends_hand:
            preview = None
        elif is_free_fold:
            preview = ActionLikelihoodOp(
                actor_id=actor_id,
                action=action,
                legal_actions=legal,
                public_label_likelihoods=likelihoods,
                domain_context=bet_ctx,
                scope="public",
            )
        else:
            horizon_alpha = (
                scoring.horizon_alpha_preflop
                if round_idx == 0
                else scoring.horizon_alpha_postflop
            )
            preview_likelihoods = {
                card_code: 0.5 + horizon_alpha * (float(prob) - 0.5)
                for card_code, prob in likelihoods.items()
            }
            preview = ActionLikelihoodOp(
                actor_id=actor_id,
                action=action,
                legal_actions=legal,
                public_label_likelihoods=preview_likelihoods,
                exposure_labels=(),
                domain_context=bet_ctx,
                scope="public",
            )

        built_branches: list[OutcomeBranchSpec] = []
        for outcome, probability, value, confidence, branch_risk in branches:
            pt = PointLeafSpec(
                value=float(value),
                confidence=float(confidence),
                support=1.0,
                risk=float(branch_risk),
                terminal=False,
                domain_features=dict(leaf_extra),
            )
            leaf: PointLeafSpec | CredalLeafSpec
            if is_free_fold:
                leaf = pt
            else:
                upper_hw = (
                    raise_upper_hw
                    if (action == "raise" and outcome == "opponent_continues")
                    else credal_hw
                )
                pt_low = PointLeafSpec(
                    value=max(0.0, float(value) - credal_hw),
                    confidence=float(confidence),
                    support=1.0,
                    risk=float(branch_risk),
                    terminal=False,
                    domain_features=dict(leaf_extra),
                )
                pt_high = PointLeafSpec(
                    value=min(1.0, float(value) + upper_hw),
                    confidence=float(confidence),
                    support=1.0,
                    risk=float(branch_risk),
                    terminal=False,
                    domain_features=dict(leaf_extra),
                )
                leaf = CredalLeafSpec(expected=pt, lower=pt_low, upper=pt_high)

            obs_op: ActionLikelihoodOp | None = None
            if not ends_hand and action == "raise" and round_idx == 0:
                if outcome == "opponent_folds":
                    obs_op = ActionLikelihoodOp(
                        actor_id=opponent_id,
                        action="fold",
                        legal_actions=("fold", "call", "raise"),
                        public_label_likelihoods=next_fold_l,
                        domain_context=bet_ctx,
                        scope="public",
                    )
                elif outcome == "opponent_continues":
                    obs_op = ActionLikelihoodOp(
                        actor_id=opponent_id,
                        action="call",
                        legal_actions=("fold", "call", "raise"),
                        public_label_likelihoods=next_call_l,
                        domain_context=bet_ctx,
                        scope="public",
                    )
            built_branches.append(
                OutcomeBranchSpec(
                    outcome=outcome,
                    probability=probability,
                    terminal=False,
                    leaf=leaf,
                    observation_op=obs_op,
                )
            )
        candidates.append(
            ActionCandidate(
                action_id=action,
                actor_id=actor_id,
                label=label,
                terminal=False,
                catastrophic=is_free_fold,
                signaling_preview=preview,
                outcome_branches=tuple(built_branches),
                domain_features=dict(leaf_extra),
            )
        )
    return tuple(candidates)


def hindsight_action_utilities(
    *,
    legal_actions: Sequence[str],
    my_card: str,
    opp_card: str,
    public_card_at_step: str | None,
    round_idx: int,
    pot: float,
    to_call: float,
    raise_amount: float,
    raises_made: int,
    big_blind: float,
    scoring: LeducScoringConfig = DEFAULT_LEDUC_SCORING_CONFIG,
) -> tuple[dict[str, float], str]:
    """Omniscient showdown EV per legal action against the opponent's true hole card.

    Called exclusively post-episode inside ``LeducEnvPlugin.hindsight_targets()``.
    """
    legal = tuple(str(act) for act in legal_actions)
    if not legal:
        return {}, ""
    omniscient_opp = {opp_card: 1.0}
    true_eq = pov_showdown_equity(my_card, public_card_at_step, omniscient_opp)
    fold_prob, _eq_called, _nf, _nc = _estimate_opponent_raise_response(
        my_card=my_card,
        public_card=public_card_at_step,
        opp_probs=omniscient_opp,
        round_idx=round_idx,
        raise_amt=raise_amount,
        raises_made=raises_made,
    )
    bb = float(big_blind)
    can_check = "check" in legal

    raw_deltas = {
        "fold": 0.0,
        "check": true_eq * pot,
        "call": true_eq * pot + (1.0 - true_eq) * (-to_call),
        "raise": fold_prob * pot
        + (1.0 - fold_prob)
        * (
            true_eq * (pot + raise_amount)
            + (1.0 - true_eq) * (-(to_call + raise_amount))
        ),
    }

    utilities: dict[str, float] = {}
    for action in legal:
        if action == "fold" and can_check:
            utilities[action] = 0.0
        else:
            utilities[action] = round(
                scoring.normalize_action_delta(raw_deltas.get(action, 0.0), bb),
                6,
            )
    optimal = max(legal, key=lambda act: (utilities[act], act))
    return utilities, optimal


__all__ = [
    "DEFAULT_LEDUC_SCORING_CONFIG",
    "LeducScoringConfig",
    "build_bet_action_candidates",
    "hindsight_action_utilities",
]
