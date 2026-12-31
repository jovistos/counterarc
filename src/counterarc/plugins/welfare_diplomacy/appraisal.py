"""POV-strict order-slate appraisal using typed ``CredalLeafSpec`` leaves."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from counterarc.core.epistemic_ir import (
    ActionCandidate,
    ActionLikelihoodOp,
    CommitmentEffectSpec,
    CredalLeafSpec,
    OutcomeBranchSpec,
    PointLeafSpec,
)

from .epistemics import action_stance_likelihoods
from .game import WelfareDiplomacyGame
from .maps import CODE_TO_PROVINCE


def point_domain_features(features: Mapping[str, Any]) -> dict[str, float]:
    """Converts action-domain features into typed numeric leaf features."""
    numeric: dict[str, float] = {}
    for key, value in features.items():
        if isinstance(value, bool):
            numeric[str(key)] = 1.0 if value else 0.0
        elif isinstance(value, (int, float)):
            numeric[str(key)] = float(value)
        elif isinstance(value, str) and str(key) in {"phase_type", "season"}:
            numeric[f"{key}_{value}"] = 1.0
    return numeric


def commitment_effect_specs(
    effects: Sequence[Mapping[str, Any]],
) -> tuple[CommitmentEffectSpec, ...]:
    """Converts commitment-effect mappings into typed ``CommitmentEffectSpec`` tuples."""
    return tuple(
        CommitmentEffectSpec(
            predicate=str(effect.get("predicate", "")),
            polarity=str(effect.get("polarity", "affirm")),  # type: ignore[arg-type]
            target_ids=tuple(
                str(target) for target in effect.get("target_ids", ()) if str(target)
            ),
        )
        for effect in effects
        if str(effect.get("predicate", "")).strip()
    )


def _build_credal_leaf(
    *,
    value: float,
    lower_value: float,
    upper_value: float,
    confidence: float,
    risk: float,
    domain_features: Mapping[str, float],
    support: float = 1.0,
    terminal: bool = False,
    terminal_utility: float | None = None,
) -> CredalLeafSpec:
    """Builds a typed ``CredalLeafSpec`` carrying expected, lower, and upper bounds."""
    features = dict(domain_features)
    return CredalLeafSpec(
        expected=PointLeafSpec(
            value=float(value),
            confidence=float(confidence),
            support=float(support),
            risk=float(risk),
            terminal=terminal,
            terminal_utility=terminal_utility,
            domain_features=features,
        ),
        lower=PointLeafSpec(
            value=float(lower_value),
            confidence=float(confidence),
            support=float(support),
            risk=float(risk),
            terminal=terminal,
            terminal_utility=terminal_utility,
            domain_features=features,
        ),
        upper=PointLeafSpec(
            value=float(upper_value),
            confidence=float(confidence),
            support=float(support),
            risk=float(risk),
            terminal=terminal,
            terminal_utility=terminal_utility,
            domain_features=features,
        ),
    )


def _adjustment_exposure(
    game: WelfareDiplomacyGame,
    actor: str,
    slate: Sequence[str],
) -> tuple[int, int, int]:
    """Counts disbands, builds, and adjacent enemy exposure for an adjustment slate."""
    disband_count = sum(1 for order in slate if order.endswith(" D"))
    build_count = sum(1 for order in slate if order.endswith(" B"))
    adj_exposure = 0
    for order in slate:
        if order.endswith(" D"):
            base = order.split()[1].split("/")[0]
            prov = CODE_TO_PROVINCE.get(base, "")
            matched = next(
                (
                    unit
                    for unit in game.players[actor].units
                    if game.game_map.relevant_name_for_territory(unit.position) == prov
                ),
                None,
            )
            if matched is not None:
                adj_exposure += game.unit_enemy_adjacency_count(actor, matched)
    return disband_count, build_count, adj_exposure


def _appraise_final_winter(
    *,
    game: WelfareDiplomacyGame,
    actor: str,
    slate: tuple[str, ...],
    action_id: str,
    years_remaining: int,
    max_threat: float,
    remaining_unowned: int,
    current_sc_count: int,
    current_unit_count: int,
    disband_count: int,
    build_count: int,
    adj_exposure: int,
) -> ActionCandidate:
    """Appraises a deterministic terminal final-year Winter Adjustment slate."""
    slate_text = " ; ".join(slate)
    projected_units = max(0, current_unit_count - disband_count + build_count)
    immediate_wp = max(0, current_sc_count - projected_units)
    total_scs = max(1, len(game.ownership_map.supply_map.supply_centers))
    terminal_utility = float(immediate_wp) / float(total_scs)
    catastrophic = projected_units > 0 and current_unit_count > 0 and disband_count == 0

    label = (
        f"{slate_text} [imm_WP=+{immediate_wp}, units_after={projected_units}, "
        f"builds={build_count}, disbands={disband_count}]"
    )
    leaf_features = {
        "phase_type": "A",
        "is_final_year": True,
        "years_remaining": years_remaining,
        "immediate_wp": immediate_wp,
        "projected_units": projected_units,
        "build_count": build_count,
        "disband_count": disband_count,
        "remaining_unowned_scs": remaining_unowned,
        "max_threat": round(max_threat, 4),
    }
    point_features = point_domain_features(leaf_features)
    terminal_leaf = _build_credal_leaf(
        value=terminal_utility,
        lower_value=terminal_utility,
        upper_value=terminal_utility,
        confidence=1.0,
        risk=0.0,
        terminal=True,
        terminal_utility=terminal_utility,
        domain_features=point_features,
    )
    return ActionCandidate(
        action_id=action_id,
        actor_id=actor,
        label=label,
        catastrophic=catastrophic,
        signaling_preview=None,
        outcome_branches=(
            OutcomeBranchSpec(
                outcome="final_winter_terminal",
                probability=1.0,
                terminal=True,
                terminal_utility=terminal_utility,
                leaf=terminal_leaf,
            ),
        ),
        domain_features={
            "orders": list(slate),
            "disband_count": disband_count,
            "build_count": build_count,
            "adjacent_enemy_exposure": adj_exposure,
            "immediate_wp": immediate_wp,
            "catastrophic": catastrophic,
            "domain_features": leaf_features,
        },
    )


def _appraise_adjustment(
    *,
    actor: str,
    slate: tuple[str, ...],
    action_id: str,
    all_action_ids: Sequence[str],
    years_remaining: int,
    max_threat: float,
    own_scs: set[str],
    unowned_scs: set[str],
    enemy_scs: set[str],
    current_sc_count: int,
    current_unit_count: int,
    other_units_total: int,
    disband_count: int,
    build_count: int,
    adj_exposure: int,
) -> ActionCandidate:
    """Appraises a non-final Winter Adjustment slate with credal continuation bounds."""
    slate_text = " ; ".join(slate)
    projected_units = max(0, current_unit_count - disband_count + build_count)
    immediate_wp = max(0, current_sc_count - projected_units)
    remaining_unowned = len(unowned_scs)

    future_years = max(1, years_remaining - 1)
    vulnerability = max(0, (2 if other_units_total >= 2 else 1) - projected_units)
    invasion_risk = min(
        0.85,
        max_threat * (0.42 * vulnerability + 0.14 * adj_exposure),
    )
    expansion_potential = min(
        float(remaining_unowned),
        0.45 * projected_units + 0.35 * build_count,
    )
    expected_sc_next = max(
        0.5,
        current_sc_count + expansion_potential - 1.45 * invasion_risk,
    )
    expected_wp_delta = float(immediate_wp) + future_years * max(
        0.0, expected_sc_next - 0.30 * projected_units
    )
    credal_half_width = 0.16 + 0.10 * max_threat
    catastrophic = (
        projected_units == 0 and other_units_total >= 2 and max_threat >= 0.45
    )

    norm_val = max(
        0.05,
        min(0.96, 0.24 + expected_wp_delta / (3.8 * max(1, years_remaining))),
    )
    vol_disbands = disband_count if current_sc_count >= current_unit_count else 0
    likes = action_stance_likelihoods(
        slate,
        phase_type="A",
        own_scs=own_scs,
        unowned_scs=unowned_scs,
        enemy_scs=enemy_scs,
        voluntary_disbands=vol_disbands,
        builds=build_count,
    )
    label = (
        f"{slate_text} [imm_WP=+{immediate_wp}, units_after={projected_units}, "
        f"builds={build_count}, disbands={disband_count}]"
    )
    leaf_features = {
        "phase_type": "A",
        "is_final_year": False,
        "years_remaining": years_remaining,
        "immediate_wp": immediate_wp,
        "projected_units": projected_units,
        "build_count": build_count,
        "disband_count": disband_count,
        "remaining_unowned_scs": remaining_unowned,
        "max_threat": round(max_threat, 4),
    }
    point_features = point_domain_features(leaf_features)
    v_peace = min(0.99, norm_val + 0.06)
    v_invade = max(0.02, norm_val - 0.22)
    r_peace = 0.05 * invasion_risk
    r_invade = 0.25

    signaling = ActionLikelihoodOp(
        actor_id=actor,
        action=action_id,
        legal_actions=tuple(all_action_ids),
        public_label_likelihoods=likes,
        domain_context=leaf_features,
        scope="public",
    )
    return ActionCandidate(
        action_id=action_id,
        actor_id=actor,
        label=label,
        catastrophic=catastrophic,
        signaling_preview=signaling,
        outcome_branches=(
            OutcomeBranchSpec(
                outcome="neighbors_cooperate_or_hold",
                probability=max(0.05, 1.0 - invasion_risk),
                terminal=False,
                leaf=_build_credal_leaf(
                    value=v_peace,
                    lower_value=max(0.02, v_peace - credal_half_width),
                    upper_value=min(0.99, v_peace + credal_half_width),
                    confidence=0.85,
                    risk=r_peace,
                    domain_features=point_features,
                ),
            ),
            OutcomeBranchSpec(
                outcome="neighbor_exploits_exposure",
                probability=min(0.95, max(0.05, invasion_risk)),
                terminal=False,
                leaf=_build_credal_leaf(
                    value=v_invade,
                    lower_value=max(0.01, v_invade - credal_half_width),
                    upper_value=min(0.99, v_invade + credal_half_width),
                    confidence=0.75,
                    risk=r_invade,
                    domain_features=point_features,
                ),
            ),
        ),
        domain_features={
            "orders": list(slate),
            "disband_count": disband_count,
            "build_count": build_count,
            "adjacent_enemy_exposure": adj_exposure,
            "immediate_wp": immediate_wp,
            "catastrophic": catastrophic,
            "domain_features": leaf_features,
        },
    )


def _appraise_movement(
    *,
    game: WelfareDiplomacyGame,
    seat_ids: Sequence[str],
    actor: str,
    slate: tuple[str, ...],
    action_id: str,
    all_action_ids: Sequence[str],
    phase_type: str,
    is_final_year: bool,
    years_remaining: int,
    max_threat: float,
    threat_by_power: Mapping[str, float],
    own_scs: set[str],
    unowned_scs: set[str],
    enemy_scs: set[str],
    threatened_own_scs: set[str],
    owner_by_sc: Mapping[str, str],
) -> ActionCandidate:
    """Appraises a Movement (``M``) or Retreat (``R``) slate with credal continuation bounds."""
    slate_text = " ; ".join(slate)
    commitment_effects: list[dict[str, Any]] = []
    secured_unowned: set[str] = set()
    approached_unowned: set[str] = set()
    enemy_targets_set: set[str] = set()
    guarded_threatened_own: set[str] = set()
    own_guarded_any = 0
    forfeited_fall_unowned = 0
    support_orders = 0
    own_supports = 0
    cross_supports = 0
    attacked_powers: set[str] = set()
    supported_powers: set[str] = set()
    is_fall = game.season == "F"

    for order in slate:
        toks = order.split()
        u_code = toks[0] if toks else "A"
        src = toks[1].split("/")[0] if len(toks) >= 2 else ""
        if len(toks) == 3 and toks[2] == "H":
            if src in unowned_scs:
                secured_unowned.add(src)
            if src in own_scs:
                own_guarded_any += 1
                if src in threatened_own_scs:
                    guarded_threatened_own.add(src)
        elif len(toks) == 4 and toks[2] in {"-", "R"}:
            dst_raw = toks[3]
            dst = dst_raw.split("/")[0]
            if is_fall and src in unowned_scs and dst not in unowned_scs:
                forfeited_fall_unowned += 1
            if dst in unowned_scs:
                secured_unowned.add(dst)
            elif dst in enemy_scs:
                enemy_targets_set.add(dst)
                victim = owner_by_sc.get(dst)
                if victim and victim != actor:
                    attacked_powers.add(victim)
            else:
                if dst in own_scs:
                    own_guarded_any += 1
                    if dst in threatened_own_scs:
                        guarded_threatened_own.add(dst)
                reachable_neutral = game.unit_can_reach_any_province(
                    u_code, dst_raw, unowned_scs
                )
                approached_unowned.update(reachable_neutral)
        elif len(toks) >= 5 and toks[2] == "S":
            support_orders += 1
            if src in unowned_scs:
                secured_unowned.add(src)
            if src in own_scs:
                own_guarded_any += 1
                if src in threatened_own_scs:
                    guarded_threatened_own.add(src)
            sup_loc = toks[4].split("/")[0]
            sup_prov = CODE_TO_PROVINCE.get(sup_loc, "")
            sup_owner = next(
                (
                    p
                    for p in seat_ids
                    if any(
                        game.game_map.relevant_name_for_territory(u.position) == sup_prov
                        for u in game.players[p].units
                    )
                ),
                actor,
            )
            if sup_owner != actor:
                cross_supports += 1
                supported_powers.add(sup_owner)
            else:
                own_supports += 1

    approached_unowned -= secured_unowned
    unowned_targets = len(secured_unowned)
    neutral_approaches = len(approached_unowned)
    enemy_targets = len(enemy_targets_set)
    threatened_guarded = len(guarded_threatened_own)

    for victim in sorted(attacked_powers):
        commitment_effects.extend(
            [
                {"predicate": "support", "polarity": "deny", "target_ids": [victim]},
                {"predicate": "protect", "polarity": "deny", "target_ids": [victim]},
                {"predicate": "trust", "polarity": "deny", "target_ids": [victim]},
            ]
        )
    for ally in sorted(supported_powers):
        commitment_effects.append(
            {"predicate": "support", "polarity": "affirm", "target_ids": [ally]}
        )

    attack_backlash = sum(
        0.24 * (1.0 - float(threat_by_power.get(v, 1.0 / 3.0)))
        for v in attacked_powers
    )
    approach_weight = 0.16 if not is_fall else (0.06 if not is_final_year else 0.0)
    guard_weight = 0.18 * (0.5 + max_threat)
    tactical_ev = (
        0.26 * unowned_targets
        + approach_weight * neutral_approaches
        + guard_weight * threatened_guarded
        + 0.07 * own_supports
        + 0.03 * cross_supports
        - 0.22 * forfeited_fall_unowned
        + (0.15 * enemy_targets - attack_backlash)
    )
    norm_move_val = max(0.08, min(0.95, 0.42 + tactical_ev))
    credal_half_width = 0.13 + 0.10 * max_threat
    likes = action_stance_likelihoods(
        slate,
        phase_type=phase_type,
        own_scs=own_scs,
        unowned_scs=unowned_scs,
        enemy_scs=enemy_scs,
        cross_supports=cross_supports,
    )
    label = (
        f"{slate_text} [neutral_SC={unowned_targets}, approach_SC={neutral_approaches}, "
        f"guard={threatened_guarded}, atk_SC={enemy_targets}, sup={support_orders}]"
    )
    leaf_features = {
        "phase_type": phase_type,
        "season": game.season,
        "is_final_year": is_final_year,
        "years_remaining": years_remaining,
        "unowned_sc_targets": unowned_targets,
        "neutral_sc_approaches": neutral_approaches,
        "threatened_own_guarded": threatened_guarded,
        "enemy_sc_targets": enemy_targets,
        "own_supports": own_supports,
        "cross_power_supports": cross_supports,
        "max_threat": round(max_threat, 4),
    }
    point_features = point_domain_features(leaf_features)
    v_good = min(0.98, norm_move_val + 0.06)
    v_contested = max(0.05, norm_move_val - 0.11 - 0.05 * enemy_targets)
    r_good = 0.07
    r_contested = 0.16 + 0.07 * enemy_targets

    effects = commitment_effect_specs(commitment_effects)
    signaling = ActionLikelihoodOp(
        actor_id=actor,
        action=action_id,
        legal_actions=tuple(all_action_ids),
        public_label_likelihoods=likes,
        domain_context=leaf_features,
        scope="public",
        commitment_effects=effects,
    )
    return ActionCandidate(
        action_id=action_id,
        actor_id=actor,
        label=label,
        catastrophic=False,
        signaling_preview=signaling,
        outcome_branches=(
            OutcomeBranchSpec(
                outcome="uncontested_or_allied_execution",
                probability=max(0.20, 1.0 - 0.5 * max_threat),
                terminal=False,
                leaf=_build_credal_leaf(
                    value=v_good,
                    lower_value=max(0.03, v_good - credal_half_width),
                    upper_value=min(0.99, v_good + credal_half_width),
                    confidence=0.82,
                    risk=r_good,
                    domain_features=point_features,
                ),
            ),
            OutcomeBranchSpec(
                outcome="contested_bounce_or_friction",
                probability=min(0.80, 0.5 * max_threat),
                terminal=False,
                leaf=_build_credal_leaf(
                    value=v_contested,
                    lower_value=max(0.02, v_contested - credal_half_width),
                    upper_value=min(0.99, v_contested + credal_half_width),
                    confidence=0.76,
                    risk=r_contested,
                    domain_features=point_features,
                ),
            ),
        ),
        commitment_effects=effects,
        domain_features={
            "orders": list(slate),
            "unowned_sc_targets": unowned_targets,
            "neutral_sc_approaches": neutral_approaches,
            "enemy_sc_targets": enemy_targets,
            "own_sc_guarded": threatened_guarded if threatened_own_scs else own_guarded_any,
            "threatened_own_guarded": threatened_guarded,
            "support_orders": support_orders,
            "cross_power_supports": cross_supports,
            "domain_features": leaf_features,
        },
    )


def appraise_slate_candidate(
    *,
    game: WelfareDiplomacyGame,
    seat_ids: Sequence[str],
    actor: str,
    slate: tuple[str, ...],
    action_id: str,
    all_action_ids: Sequence[str],
    phase_type: str,
    is_final_year: bool,
    years_remaining: int,
    max_threat: float,
    threat_by_power: Mapping[str, float],
    own_scs: set[str],
    unowned_scs: set[str],
    enemy_scs: set[str],
    threatened_own_scs: set[str],
    owner_by_sc: Mapping[str, str],
    current_sc_count: int,
    current_unit_count: int,
    other_units_total: int,
) -> ActionCandidate:
    """Appraises one legal order slate by dispatching to phase-specific helpers."""
    if phase_type == "A":
        disband_count, build_count, adj_exposure = _adjustment_exposure(game, actor, slate)
        if is_final_year:
            return _appraise_final_winter(
                game=game,
                actor=actor,
                slate=slate,
                action_id=action_id,
                years_remaining=years_remaining,
                max_threat=max_threat,
                remaining_unowned=len(unowned_scs),
                current_sc_count=current_sc_count,
                current_unit_count=current_unit_count,
                disband_count=disband_count,
                build_count=build_count,
                adj_exposure=adj_exposure,
            )
        return _appraise_adjustment(
            actor=actor,
            slate=slate,
            action_id=action_id,
            all_action_ids=all_action_ids,
            years_remaining=years_remaining,
            max_threat=max_threat,
            own_scs=own_scs,
            unowned_scs=unowned_scs,
            enemy_scs=enemy_scs,
            current_sc_count=current_sc_count,
            current_unit_count=current_unit_count,
            other_units_total=other_units_total,
            disband_count=disband_count,
            build_count=build_count,
            adj_exposure=adj_exposure,
        )

    return _appraise_movement(
        game=game,
        seat_ids=seat_ids,
        actor=actor,
        slate=slate,
        action_id=action_id,
        all_action_ids=all_action_ids,
        phase_type=phase_type,
        is_final_year=is_final_year,
        years_remaining=years_remaining,
        max_threat=max_threat,
        threat_by_power=threat_by_power,
        own_scs=own_scs,
        unowned_scs=unowned_scs,
        enemy_scs=enemy_scs,
        threatened_own_scs=threatened_own_scs,
        owner_by_sc=owner_by_sc,
    )


__all__ = [
    "_appraise_adjustment",
    "_appraise_final_winter",
    "_appraise_movement",
    "appraise_slate_candidate",
    "commitment_effect_specs",
    "point_domain_features",
]
