"""Active 288-infoset prefix-tree policy extraction & exact Leduc NashConv.

Walks the exact Leduc Hold'em betting tree (with ``table_talk=False``) using
``C1`` agent ``fork()`` so every reachable infoset key is evaluated from the
agent's exact private belief-tracker + memory state without replaying prefixes.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any

from counterarc.core.channels import TurnDecision
from counterarc.core.ports import EpisodeEnv, EpistemicParticipant, TurnContext
from counterarc.core.topology import SeatId

from .cfr import (
    CHANCE_DEALS,
    _compile_betting_tree,
    _safe_fallback_probs,
    exact_policy_nash_conv,
    leduc_infoset_key,
)
from .plugin import LeducEnvPlugin


def _canonical_cards(sb_rank: str, bb_rank: str, pub_rank: str) -> tuple[str, str, str]:
    """Assigns valid distinct suits from ``{S, H}`` to ``(sb, bb, pub)`` ranks."""
    used: set[str] = set()
    assigned: list[str] = []
    for rank in (sb_rank, bb_rank, pub_rank):
        picked = ""
        for suit in ("S", "H"):
            code = f"{suit}{rank.upper()}"
            if code not in used:
                used.add(code)
                picked = code
                break
        if not picked:
            raise ValueError(f"cannot assign distinct suits to {(sb_rank, bb_rank, pub_rank)}")
        assigned.append(picked)
    return assigned[0], assigned[1], assigned[2]


def _filter_visible(events: Sequence[Any], seat: str) -> tuple[Any, ...]:
    out = []
    for event in events:
        if event.scope == "public":
            out.append(event)
        elif event.scope == "group" and seat in event.group_members:
            out.append(event)
        elif event.scope == "chain" and seat in event.chain:
            out.append(event)
    return tuple(out)


def _match_action_id(legal: Sequence[Any], action_name: str) -> str:
    target = str(action_name).strip().lower()
    for cand in legal:
        cid = str(cand.action_id).strip().lower()
        if cid == target or cid.startswith(f"{target}:") or cid.endswith(f":{target}"):
            return str(cand.action_id)
    for cand in legal:
        if target in str(cand.label).lower():
            return str(cand.action_id)
    return str(legal[0].action_id)


def _map_decision_to_name(action_id: str | None, legal_names: Sequence[str]) -> str:
    if action_id is None:
        fb = _safe_fallback_probs(legal_names)
        best_idx = max(range(len(legal_names)), key=lambda i: fb[i])
        return str(legal_names[best_idx])
    low = str(action_id).strip().lower()
    for name in legal_names:
        if low == name or low.startswith(f"{name}:") or low.endswith(f":{name}"):
            return str(name)
    for name in legal_names:
        if name in low:
            return str(name)
    fb = _safe_fallback_probs(legal_names)
    best_idx = max(range(len(legal_names)), key=lambda i: fb[i])
    return str(legal_names[best_idx])


def _preset_for_deal(
    sb_rank: str,
    bb_rank: str,
    pub_rank: str,
    *,
    small_blind: int,
    big_blind: int,
    raise_amount: int,
    allowed_raise_num: int,
) -> dict[str, Any]:
    sb_card, bb_card, pub_card = _canonical_cards(sb_rank, bb_rank, pub_rank)
    return {
        "variant": "standard",
        "num_players": 2,
        "small_blind": int(small_blind),
        "big_blind": int(big_blind),
        "raise_amount": int(raise_amount),
        "allowed_raise_num": int(allowed_raise_num),
        "table_talk": False,
        "hands": [sb_card, bb_card],
        "public_card": pub_card,
        "small_blind_player": 0,
        "seed": 0,
    }


def _replay_env(
    preset: Mapping[str, Any],
    actions: Sequence[str],
) -> tuple[LeducEnvPlugin, Any]:
    env = LeducEnvPlugin(preset)
    for action_name in actions:
        stage = env.current_stage()
        if stage is None or stage.terminal:
            break
        actor = str(stage.actor_ids[0])
        legal = env.legal_actions(actor, stage, belief_view=None)
        aid = _match_action_id(legal, action_name)
        env.apply((TurnDecision(actor_id=actor, stage_id=stage.stage_id, action_id=aid),))
    return env, env.current_stage()


def _advance_agent_state(
    preset: Mapping[str, Any],
    path_actions: Sequence[str],
    *,
    focal_seat: str,
    participant_builder: Callable[[EpisodeEnv, SeatId], EpistemicParticipant],
) -> EpistemicParticipant:
    env = LeducEnvPlugin(preset)
    agent = participant_builder(env, focal_seat)
    agent.initialize_epistemics(env.epistemic_seed(focal_seat))
    init_obs = _filter_visible(env.initial_observations(), focal_seat)
    if init_obs:
        agent.observe(init_obs)
    for action_name in path_actions:
        stage = env.current_stage()
        if stage is None or stage.terminal:
            break
        actor = str(stage.actor_ids[0])
        legal = env.legal_actions(actor, stage, belief_view=None)
        aid = _match_action_id(legal, action_name)
        events = env.apply(
            (TurnDecision(actor_id=actor, stage_id=stage.stage_id, action_id=aid),)
        )
        visible = _filter_visible(events, focal_seat)
        if visible:
            agent.observe(visible)
    return agent


def extract_leduc_prefix_policy(
    participant_builder: Callable[[EpisodeEnv, SeatId], EpistemicParticipant],
    *,
    participant_forker: Callable[[EpistemicParticipant], EpistemicParticipant] | None = None,
    small_blind: int = 1,
    big_blind: int = 2,
    raise_amount: int = 2,
    allowed_raise_num: int = 2,
) -> dict[str, dict[str, float]]:
    """Extracts a deterministic policy table over all 288 Leduc infosets."""
    nodes = _compile_betting_tree(small_blind, big_blind, raise_amount, allowed_raise_num)
    policy: dict[str, dict[str, float]] = {}

    # Canonical valid (sb_rank, bb_rank, pub_rank) representatives covering every
    # (focal_is_sb, hole_rank, public_rank) observation.
    all_deals = [(sb, bb, pub) for sb, bb, pub, _ in CHANCE_DEALS]

    def _pick_deal(is_sb: bool, hole_rank: str, pub_rank: str | None) -> tuple[str, str, str]:
        for sb, bb, pub in all_deals:
            my_r = sb if is_sb else bb
            if my_r != hole_rank:
                continue
            if pub_rank is not None and pub != pub_rank:
                continue
            return (sb, bb, pub)
        return all_deals[0]

    # Collect unique infosets grouped by (is_sb, hole_rank, pub_rank) so we can
    # share one root agent and fork() along betting branches when available.
    grouped_infosets: dict[tuple[bool, str, str | None], list[tuple[int, str]]] = {}
    for n_idx, node in enumerate(nodes):
        is_sb = node.actor == 0
        for hole_rank in ("J", "Q", "K"):
            if node.round_idx == 0:
                key = leduc_infoset_key(
                    is_sb=is_sb,
                    hole_rank=hole_rank,
                    public_rank=None,
                    round_actions=node.round_actions,
                )
                grouped_infosets.setdefault((is_sb, hole_rank, None), []).append((n_idx, key))
            else:
                for pub_rank in ("J", "Q", "K"):
                    key = leduc_infoset_key(
                        is_sb=is_sb,
                        hole_rank=hole_rank,
                        public_rank=pub_rank,
                        round_actions=node.round_actions,
                    )
                    grouped_infosets.setdefault((is_sb, hole_rank, pub_rank), []).append(
                        (n_idx, key)
                    )

    for (is_sb, hole_rank, pub_rank_opt), entries in grouped_infosets.items():
        sb_r, bb_r, pub_r = _pick_deal(is_sb, hole_rank, pub_rank_opt)
        preset = _preset_for_deal(
            sb_r,
            bb_r,
            pub_r,
            small_blind=small_blind,
            big_blind=big_blind,
            raise_amount=raise_amount,
            allowed_raise_num=allowed_raise_num,
        )
        focal_seat = "player_0" if is_sb else "player_1"
        root_env = LeducEnvPlugin(preset)
        root_agent = participant_builder(root_env, focal_seat)
        root_agent.initialize_epistemics(root_env.epistemic_seed(focal_seat))
        init_obs = _filter_visible(root_env.initial_observations(), focal_seat)
        if init_obs:
            root_agent.observe(init_obs)

        # Cache agent states by exact action path prefix when forking is available.
        prefix_agents: dict[tuple[str, ...], EpistemicParticipant] = {(): root_agent}

        def _agent_at_path(
            path: tuple[str, ...],
            _preset: Mapping[str, Any] = preset,
            _focal: str = focal_seat,
            _prefix_agents: dict[tuple[str, ...], EpistemicParticipant] = prefix_agents,
        ) -> EpistemicParticipant:
            if participant_forker is None:
                return _advance_agent_state(
                    _preset,
                    path,
                    focal_seat=_focal,
                    participant_builder=participant_builder,
                )
            existing = _prefix_agents.get(path)
            if existing is not None:
                return participant_forker(existing)
            # Find longest cached prefix and step forward on a fork().
            split = len(path) - 1
            while split > 0 and path[:split] not in _prefix_agents:
                split -= 1
            base_agent = participant_forker(_prefix_agents[path[:split]])
            env = LeducEnvPlugin(_preset)
            for idx, action_name in enumerate(path):
                stage = env.current_stage()
                if stage is None or stage.terminal:
                    break
                actor = str(stage.actor_ids[0])
                legal = env.legal_actions(actor, stage, belief_view=None)
                aid = _match_action_id(legal, action_name)
                events = env.apply(
                    (TurnDecision(actor_id=actor, stage_id=stage.stage_id, action_id=aid),)
                )
                if idx >= split:
                    visible = _filter_visible(events, _focal)
                    if visible:
                        base_agent.observe(visible)
                    _prefix_agents[path[: idx + 1]] = participant_forker(base_agent)
            return participant_forker(base_agent)

        for n_idx, key in entries:
            if key in policy:
                continue
            node = nodes[n_idx]
            path = tuple(act for rnd in node.round_actions for act in rnd)
            env, stage = _replay_env(preset, path)
            if stage is None or stage.terminal:
                fb = _safe_fallback_probs(node.legal)
                policy[key] = {a: fb[i] for i, a in enumerate(node.legal)}
                continue
            actor = str(stage.actor_ids[0])
            if actor != focal_seat:
                fb = _safe_fallback_probs(node.legal)
                policy[key] = {a: fb[i] for i, a in enumerate(node.legal)}
                continue
            agent = _agent_at_path(path)
            view = agent.belief_view()
            legal = tuple(env.legal_actions(actor, stage, belief_view=view))
            ctx = TurnContext(
                step=int(stage.step),
                participants=env.participants(),
                sanitizer=env.sanitizer_for(actor, stage),
            )
            # Force deterministic greedy decoding (temperature=0.0) when
            # extracting a 1-hot prefix-tree policy from a live LLM client.
            client = agent.client if hasattr(agent, "client") else None
            orig_temp = (
                client.temperature
                if client is not None and hasattr(client, "temperature")
                else None
            )
            try:
                if client is not None and orig_temp is not None and orig_temp != 0.0:
                    client.temperature = 0.0
                decision = agent.decide(stage, legal, context=ctx)
            finally:
                if client is not None and orig_temp is not None and client.temperature != orig_temp:
                    client.temperature = orig_temp
            raw_dist = (
                decision.metadata.get("action_distribution")
                if isinstance(decision.metadata, Mapping)
                else None
            )
            dist_probs: dict[str, float] = {a: 0.0 for a in node.legal}
            if isinstance(raw_dist, Mapping) and raw_dist:
                for raw_aid, raw_prob in raw_dist.items():
                    try:
                        p = max(0.0, float(raw_prob))
                    except (TypeError, ValueError):
                        continue
                    mapped = _map_decision_to_name(str(raw_aid), node.legal)
                    if mapped == "fold" and "check" in node.legal:
                        mapped = "check"
                    dist_probs[mapped] = dist_probs.get(mapped, 0.0) + p
            total_mass = sum(dist_probs.values())
            if total_mass > 0.0:
                policy[key] = {a: dist_probs[a] / total_mass for a in node.legal}
            else:
                chosen_name = _map_decision_to_name(decision.action_id, node.legal)
                # Guard free fold strictly just like runtime.
                if chosen_name == "fold" and "check" in node.legal:
                    chosen_name = "check"
                policy[key] = {
                    a: (1.0 if a == chosen_name else 0.0) for a in node.legal
                }

    return policy


def evaluate_leduc_agent_nash_conv(
    participant_builder: Callable[[EpisodeEnv, SeatId], EpistemicParticipant],
    *,
    participant_forker: Callable[[EpistemicParticipant], EpistemicParticipant] | None = None,
    small_blind: int = 1,
    big_blind: int = 2,
    raise_amount: int = 2,
    allowed_raise_num: int = 2,
) -> dict[str, Any]:
    """Extracts the agent's 288-infoset policy and computes exact ``NashConv``."""
    policy = extract_leduc_prefix_policy(
        participant_builder,
        participant_forker=participant_forker,
        small_blind=small_blind,
        big_blind=big_blind,
        raise_amount=raise_amount,
        allowed_raise_num=allowed_raise_num,
    )

    def _policy_fn(key: str, legal: Sequence[str]) -> Mapping[str, float]:
        entry = policy.get(key)
        if entry is not None:
            return entry
        fb = _safe_fallback_probs(legal)
        return {a: fb[i] for i, a in enumerate(legal)}

    def _pure_policy_fn(key: str, legal: Sequence[str]) -> Mapping[str, float]:
        entry = policy.get(key)
        if entry is not None and entry:
            best_action = max(legal, key=lambda a: (float(entry.get(a, 0.0)), a))
            return {a: (1.0 if a == best_action else 0.0) for a in legal}
        fb = _safe_fallback_probs(legal)
        best_idx = max(range(len(legal)), key=lambda i: fb[i])
        return {a: (1.0 if i == best_idx else 0.0) for i, a in enumerate(legal)}

    nc_bb = exact_policy_nash_conv(
        _policy_fn,
        small_blind=small_blind,
        big_blind=big_blind,
        raise_amount=raise_amount,
        allowed_raise_num=allowed_raise_num,
    )
    pure_nc_bb = exact_policy_nash_conv(
        _pure_policy_fn,
        small_blind=small_blind,
        big_blind=big_blind,
        raise_amount=raise_amount,
        allowed_raise_num=allowed_raise_num,
    )
    return {
        "env": "leduc",
        "infosets_evaluated": len(policy),
        "small_blind": int(small_blind),
        "big_blind": int(big_blind),
        "raise_amount": int(raise_amount),
        "allowed_raise_num": int(allowed_raise_num),
        "temperature_forced_zero": True,
        "nash_conv_bb": round(float(nc_bb), 6),
        "nash_conv_mbb": round(float(nc_bb * 1000.0), 3),
        "pure_argmax_nash_conv_bb": round(float(pure_nc_bb), 6),
        "pure_argmax_nash_conv_mbb": round(float(pure_nc_bb * 1000.0), 3),
        "used_fork": participant_forker is not None,
    }


__all__ = [
    "evaluate_leduc_agent_nash_conv",
    "extract_leduc_prefix_policy",
]
