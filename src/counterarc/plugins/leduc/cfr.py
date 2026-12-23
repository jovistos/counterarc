# Exact tabular CFR+ Nash Equilibrium solver for 2-player Leduc Hold'em Poker.
#
# Matches the exact game tree and Round-1 turn-order semantics of datamllab/rlcard:
#   Repository: https://github.com/datamllab/rlcard
#   Commit:     d7d0a957baf4cc7225a50522adb0164bf130a9d0
#   License:    MIT (Copyright (c) 2019 DATA Lab at Texas A&M University)
#
# Algorithm references:
#   - Tammelin, O. (2014). "Solving Large Imperfect Information Games Using CFR+."
#     arXiv:1407.5042.
#   - Southey, F., Bowling, M., Larson, B., Piccione, C., Burch, N.,
#     Billings, D., & Rayner, C. (2005). "Bayes' Bluff: Opponent Modelling in Poker."
#     UAI 2005.

"""Pure-Python tabular CFR+ Nash equilibrium solver for Leduc Hold'em Poker.

Matches ``LeducholdemGame`` (``datamllab/rlcard``) turn-for-turn, including:
- 6-card deck (2 suits x {J, Q, K}), chance-weighted over the 24 valid rank
  triples ``(sb_rank, bb_rank, public_rank)``.
- Round-0 first actor is SB (relative player 0); Round-1 first actor is
  ``(last_round0_actor + 1) % 2`` (matching ``LeducholdemGame.step()``).
- Legal actions in order ``("call", "raise", "fold", "check")`` subject to
  ``allowed_raise_num`` and chip equality.
- Terminal payoffs normalized by ``big_blind`` (``BB/hand``; multiply by 1000
  for ``mbb/hand``).
"""

from __future__ import annotations

import functools
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass

from .engine import ACTIONS, LeducholdemGame, rank2int

RANKS: tuple[str, ...] = ("J", "Q", "K")
_ACTION_CHAR: dict[str, str] = {"call": "c", "raise": "r", "fold": "f", "check": "k"}

PolicyFn = Callable[[str, Sequence[str]], Mapping[str, float]]


def _build_chance_deals() -> tuple[tuple[str, str, str, float], ...]:
    """Return the 24 valid rank triples ``(sb, bb, pub, probability)``.

    Total ordered 3-card deals from the 6-card deck: 6 * 5 * 4 = 120.
    - All 3 ranks distinct: 2 * 2 * 2 = 8 ordered deals -> weight 8 / 120.
    - Exactly 2 ranks match (not all 3): 2 * 1 * 2 = 4 ordered deals -> weight 4 / 120.
    """
    deals: list[tuple[str, str, str, float]] = []
    for sb in RANKS:
        for bb in RANKS:
            for pub in RANKS:
                if sb == bb == pub:
                    continue
                if sb != bb and sb != pub and bb != pub:
                    weight = 8.0 / 120.0
                else:
                    weight = 4.0 / 120.0
                deals.append((sb, bb, pub, weight))
    return tuple(deals)


CHANCE_DEALS: tuple[tuple[str, str, str, float], ...] = _build_chance_deals()


def leduc_infoset_key(
    *,
    is_sb: bool,
    hole_rank: str,
    public_rank: str | None,
    round_actions: tuple[tuple[str, ...], ...],
) -> str:
    """Canonical information-set key matching RLCard's betting history."""
    pos = "SB" if is_sb else "BB"
    pub = public_rank.upper() if public_rank else "_"
    r_tokens: list[str] = []
    for actions in round_actions:
        if not actions:
            continue
        r_tokens.append("-".join(_ACTION_CHAR.get(a, a) for a in actions))
    hist = "/".join(r_tokens)
    return f"{pos}|{hole_rank.upper()}|{pub}|{hist}"


def infoset_key_from_game(game: LeducholdemGame, player_id: int) -> str:
    """Reconstruct the canonical CFR+ infoset key from a live ``LeducholdemGame``."""
    hand = game.players[int(player_id)].hand
    if hand is None:
        raise ValueError(f"player {player_id} has no dealt hole card")
    is_sb = int(player_id) == int(game.small_blind_player)
    pub_rank = (
        game.public_card.rank
        if game.round_counter >= 1 and game.public_card is not None
        else None
    )
    r0: list[str] = []
    r1: list[str] = []
    for entry in game.action_history:
        rnd = int(entry["round"])
        act = str(entry["action"])
        if rnd == 0:
            r0.append(act)
        elif rnd == 1:
            r1.append(act)
    rounds: tuple[tuple[str, ...], ...] = (
        (tuple(r0), tuple(r1)) if (game.round_counter >= 1 or r1) else (tuple(r0),)
    )
    return leduc_infoset_key(
        is_sb=is_sb,
        hole_rank=hand.rank,
        public_rank=pub_rank,
        round_actions=rounds,
    )


def _legal_actions(
    raised: tuple[int, int],
    actor: int,
    have_raised: int,
    allowed_raise_num: int,
) -> tuple[str, ...]:
    max_r = raised[0] if raised[0] >= raised[1] else raised[1]
    out: list[str] = []
    for act in ACTIONS:
        if act == "raise" and have_raised >= allowed_raise_num:
            continue
        if act == "check" and raised[actor] < max_r:
            continue
        if act == "call" and raised[actor] == max_r:
            continue
        out.append(act)
    return tuple(out)


def _showdown_payoff_sb(
    sb_rank: str,
    bb_rank: str,
    pub_rank: str,
    sb_chips: int,
    bb_chips: int,
    big_blind: float,
) -> float:
    sb_pair = sb_rank == pub_rank
    bb_pair = bb_rank == pub_rank
    total = float(sb_chips + bb_chips)
    if sb_pair and not bb_pair:
        return (total - sb_chips) / big_blind
    if bb_pair and not sb_pair:
        return -float(sb_chips) / big_blind
    sb_val = int(rank2int(sb_rank) or 0)
    bb_val = int(rank2int(bb_rank) or 0)
    if sb_val > bb_val:
        return (total - sb_chips) / big_blind
    if bb_val > sb_val:
        return -float(sb_chips) / big_blind
    return (0.5 * total - sb_chips) / big_blind


@dataclass(frozen=True)
class _GameNode:
    """Compact compiled representation of one decision state in the betting tree."""

    actor: int  # 0 = SB, 1 = BB
    round_idx: int
    legal: tuple[str, ...]
    round_actions: tuple[tuple[str, ...], ...]
    # For each action index: either ("term", sb_payoff_or_None) or ("node", next_node_idx)
    # When sb_payoff_or_None is None, terminal is a showdown depending on (sb, bb, pub).
    transitions: tuple[tuple[bool, float | None, int], ...]
    sb_chips: int
    bb_chips: int


def _compile_betting_tree(
    small_blind: int,
    big_blind: int,
    raise_amount: int,
    allowed_raise_num: int,
) -> list[_GameNode]:
    """Compile the rank-independent betting tree once for fast CFR+ & BR sweeps."""
    nodes: list[_GameNode] = []
    bb_f = float(big_blind)

    def _build(
        actor: int,
        round_idx: int,
        chips: tuple[int, int],
        raised: tuple[int, int],
        have_raised: int,
        not_raise_num: int,
        r0: tuple[str, ...],
        r1: tuple[str, ...],
    ) -> int:
        legal = _legal_actions(raised, actor, have_raised, allowed_raise_num)
        node_idx = len(nodes)
        round_actions: tuple[tuple[str, ...], ...] = (r0,) if round_idx == 0 else (r0, r1)
        nodes.append(
            _GameNode(
                actor=actor,
                round_idx=round_idx,
                legal=legal,
                round_actions=round_actions,
                transitions=(),
                sb_chips=chips[0],
                bb_chips=chips[1],
            )
        )
        transitions: list[tuple[bool, float | None, int]] = []
        max_r = raised[0] if raised[0] >= raised[1] else raised[1]
        cur_raise_amt = raise_amount if round_idx == 0 else 2 * raise_amount
        opp = 1 - actor

        for act in legal:
            nr0 = r0 + (act,) if round_idx == 0 else r0
            nr1 = r1 + (act,) if round_idx == 1 else r1
            if act == "fold":
                # Actor folds; opponent wins pot.
                sb_payoff = (
                    -float(chips[0]) / bb_f
                    if actor == 0
                    else float(chips[1]) / bb_f
                )
                transitions.append((True, sb_payoff, -1))
                continue

            if act == "call":
                diff = max_r - raised[actor]
                nchips = (chips[0] + diff, chips[1]) if actor == 0 else (chips[0], chips[1] + diff)
                nraised = (max_r, raised[1]) if actor == 0 else (raised[0], max_r)
                nhave = have_raised
                nnot = not_raise_num + 1
            elif act == "raise":
                diff = max_r - raised[actor] + cur_raise_amt
                new_r = max_r + cur_raise_amt
                nchips = (chips[0] + diff, chips[1]) if actor == 0 else (chips[0], chips[1] + diff)
                nraised = (new_r, raised[1]) if actor == 0 else (raised[0], new_r)
                nhave = have_raised + 1
                nnot = 1
            else:  # check
                nchips = chips
                nraised = raised
                nhave = have_raised
                nnot = not_raise_num + 1

            # Match LeducholdemGame.step(): round ends when not_raise_num >= 2.
            if nnot >= 2:
                if round_idx == 0:
                    # Next actor stays (last_actor + 1) % 2 == opp.
                    child_idx = _build(
                        opp,
                        1,
                        nchips,
                        (0, 0),
                        0,
                        0,
                        nr0,
                        (),
                    )
                    transitions.append((False, None, child_idx))
                else:
                    # Showdown terminal; payoff computed per (sb, bb, pub).
                    transitions.append((True, None, -1))
            else:
                child_idx = _build(
                    opp,
                    round_idx,
                    nchips,
                    nraised,
                    nhave,
                    nnot,
                    nr0,
                    nr1,
                )
                transitions.append((False, None, child_idx))

        nodes[node_idx] = _GameNode(
            actor=actor,
            round_idx=round_idx,
            legal=legal,
            round_actions=round_actions,
            transitions=tuple(transitions),
            sb_chips=chips[0],
            bb_chips=chips[1],
        )
        return node_idx

    _build(
        actor=0,
        round_idx=0,
        chips=(small_blind, big_blind),
        raised=(small_blind, big_blind),
        have_raised=0,
        not_raise_num=0,
        r0=(),
        r1=(),
    )
    return nodes


def _safe_fallback_probs(legal: Sequence[str]) -> list[float]:
    """Uniform fallback over legal actions, forcing ``fold`` to 0.0 if ``check`` is legal."""
    clean = [str(a) for a in legal]
    if not clean:
        return []
    if "check" in clean and "fold" in clean:
        non_fold = [a for a in clean if a != "fold"]
        if non_fold:
            w = 1.0 / float(len(non_fold))
            return [0.0 if a == "fold" else w for a in clean]
    u = 1.0 / float(len(clean))
    return [u for _ in clean]


def _normalize_policy_probs(
    probs: Mapping[str, float] | None,
    legal: Sequence[str],
) -> list[float]:
    if not legal:
        return []
    if probs is None:
        return _safe_fallback_probs(legal)
    raw = [max(0.0, float(probs.get(a, 0.0))) for a in legal]
    total = sum(raw)
    if total <= 0.0:
        return _safe_fallback_probs(legal)
    return [v / total for v in raw]


def _best_response_ev_for_player(
    nodes: Sequence[_GameNode],
    policy_fn: PolicyFn,
    *,
    br_player: int,
    big_blind: float,
) -> float:
    """Exact expected payoff (in BB/hand) of a best response against ``policy_fn``.

    Computes the best response strictly over information sets (averaging opponent
    beliefs weighted by chance probability and opponent reach probability).
    """
    opp_player = 1 - br_player
    # Group chance deals by player's observable info-state at each node:
    # info_id -> list of (deal_idx, opp_reach_prob)
    # Traverse top-down BFS over tree nodes? Since the tree is a DAG (actually a tree!)
    # and we process nodes in topological order (parent index < child index!).
    n_nodes = len(nodes)
    n_deals = len(CHANCE_DEALS)

    # Precompute showdown payoffs for terminal showdown nodes per (node_idx, action_idx, deal_idx)
    # Wait: compute lazily inside backward pass — very cheap.

    # Step 1: Forward pass computing opponent reach probability at each (node, deal).
    # For br_player's own actions, br reach is 1.0 (counterfactual reach of opponent!).
    opp_reach: list[list[float]] = [[0.0] * n_deals for _ in range(n_nodes)]
    for d_idx, (_, _, _, w) in enumerate(CHANCE_DEALS):
        opp_reach[0][d_idx] = w

    node_opp_probs: dict[tuple[int, int], list[float]] = {}
    for n_idx, node in enumerate(nodes):
        reach_row = opp_reach[n_idx]
        if node.actor == opp_player:
            for d_idx, (sb_r, bb_r, pub_r, _) in enumerate(CHANCE_DEALS):
                r = reach_row[d_idx]
                if r <= 0.0:
                    continue
                key = leduc_infoset_key(
                    is_sb=(opp_player == 0),
                    hole_rank=sb_r if opp_player == 0 else bb_r,
                    public_rank=pub_r if node.round_idx >= 1 else None,
                    round_actions=node.round_actions,
                )
                probs = _normalize_policy_probs(policy_fn(key, node.legal), node.legal)
                node_opp_probs[(n_idx, d_idx)] = probs
                for a_idx, (is_term, _, child_idx) in enumerate(node.transitions):
                    if not is_term:
                        opp_reach[child_idx][d_idx] += r * probs[a_idx]
        else:
            for d_idx in range(n_deals):
                r = reach_row[d_idx]
                if r <= 0.0:
                    continue
                for is_term, _, child_idx in node.transitions:
                    if not is_term:
                        opp_reach[child_idx][d_idx] += r

    # Step 2: Backward pass choosing the unique best action per BR infoset.
    # For each (node, deal), values[n_idx][d_idx] = EV for br_player *weighted* by opp_reach?
    # Better: store *unweighted* conditional EV values[n_idx][d_idx] so that at a BR infoset
    # we sum over deals: score[a] = sum_{d in infoset} opp_reach[n_idx][d] * child_ev(a, d).
    values: list[list[float]] = [[0.0] * n_deals for _ in range(n_nodes)]
    sign = 1.0 if br_player == 0 else -1.0

    for n_idx in range(n_nodes - 1, -1, -1):
        node = nodes[n_idx]
        if node.actor == opp_player:
            for d_idx, (sb_r, bb_r, pub_r, _) in enumerate(CHANCE_DEALS):
                if opp_reach[n_idx][d_idx] <= 0.0:
                    continue
                probs = node_opp_probs[(n_idx, d_idx)]
                ev = 0.0
                for a_idx, (is_term, sb_pay, child_idx) in enumerate(node.transitions):
                    p = probs[a_idx]
                    if p <= 0.0:
                        continue
                    if is_term:
                        val = (
                            sb_pay
                            if sb_pay is not None
                            else _showdown_payoff_sb(
                                sb_r,
                                bb_r,
                                pub_r,
                                max(node.sb_chips, node.bb_chips),
                                max(node.sb_chips, node.bb_chips),
                                big_blind,
                            )
                        )
                        ev += p * (sign * val)
                    else:
                        ev += p * values[child_idx][d_idx]
                values[n_idx][d_idx] = ev
        else:
            # Group deals sharing the exact same BR infoset at this node.
            groups: dict[str, list[int]] = {}
            for d_idx, (sb_r, bb_r, pub_r, _) in enumerate(CHANCE_DEALS):
                key = leduc_infoset_key(
                    is_sb=(br_player == 0),
                    hole_rank=sb_r if br_player == 0 else bb_r,
                    public_rank=pub_r if node.round_idx >= 1 else None,
                    round_actions=node.round_actions,
                )
                groups.setdefault(key, []).append(d_idx)

            for d_indices in groups.values():
                # Compute weighted action EVs over the infoset.
                best_a = 0
                best_score = -1e30
                action_vals: list[list[float]] = []
                for a_idx, (is_term, sb_pay, child_idx) in enumerate(node.transitions):
                    score = 0.0
                    per_d: list[float] = []
                    for d_idx in d_indices:
                        sb_r, bb_r, pub_r, _ = CHANCE_DEALS[d_idx]
                        if is_term:
                            val = (
                                sb_pay
                                if sb_pay is not None
                                else _showdown_payoff_sb(
                                    sb_r,
                                    bb_r,
                                    pub_r,
                                    max(node.sb_chips, node.bb_chips),
                                    max(node.sb_chips, node.bb_chips),
                                    big_blind,
                                )
                            )
                            br_val = sign * val
                        else:
                            br_val = values[child_idx][d_idx]
                        per_d.append(br_val)
                        score += opp_reach[n_idx][d_idx] * br_val
                    action_vals.append(per_d)
                    if score > best_score:
                        best_score = score
                        best_a = a_idx
                chosen = action_vals[best_a]
                for idx_pos, d_idx in enumerate(d_indices):
                    values[n_idx][d_idx] = chosen[idx_pos]

    return sum(w * values[0][d_idx] for d_idx, (_, _, _, w) in enumerate(CHANCE_DEALS))


def exact_policy_nash_conv(
    policy_fn: PolicyFn,
    *,
    small_blind: int = 1,
    big_blind: int = 2,
    raise_amount: int = 2,
    allowed_raise_num: int = 2,
) -> float:
    """Exact ``NashConv = BR_SB_ev + BR_BB_ev`` in ``BB/hand`` for any policy."""
    nodes = _compile_betting_tree(small_blind, big_blind, raise_amount, allowed_raise_num)
    bb_f = float(big_blind)
    br_sb = _best_response_ev_for_player(nodes, policy_fn, br_player=0, big_blind=bb_f)
    br_bb = _best_response_ev_for_player(nodes, policy_fn, br_player=1, big_blind=bb_f)
    return max(0.0, float(br_sb + br_bb))


class LeducCFRSolver:
    """Exact tabular CFR+ solver for 2-player Leduc Hold'em Poker."""

    def __init__(
        self,
        *,
        small_blind: int = 1,
        big_blind: int = 2,
        raise_amount: int = 2,
        allowed_raise_num: int = 2,
    ) -> None:
        self.small_blind = int(small_blind)
        self.big_blind = int(big_blind)
        self.raise_amount = int(raise_amount)
        self.allowed_raise_num = int(allowed_raise_num)
        self._nodes: list[_GameNode] = _compile_betting_tree(
            self.small_blind, self.big_blind, self.raise_amount, self.allowed_raise_num
        )
        # Pre-index infosets per (node_idx, deal_idx) for fast vectorized-free sweeps.
        self._infoset_keys: list[str] = []
        self._infoset_id_map: dict[str, int] = {}
        self._infoset_n_actions: list[int] = []
        # Flat lookup: _node_deal_iset[n_idx][d_idx] = infoset_id
        self._node_deal_iset: list[list[int]] = []
        n_deals = len(CHANCE_DEALS)
        for node in self._nodes:
            row = [0] * n_deals
            actor = node.actor
            for d_idx, (sb_r, bb_r, pub_r, _) in enumerate(CHANCE_DEALS):
                key = leduc_infoset_key(
                    is_sb=(actor == 0),
                    hole_rank=sb_r if actor == 0 else bb_r,
                    public_rank=pub_r if node.round_idx >= 1 else None,
                    round_actions=node.round_actions,
                )
                iid = self._infoset_id_map.get(key)
                if iid is None:
                    iid = len(self._infoset_keys)
                    self._infoset_id_map[key] = iid
                    self._infoset_keys.append(key)
                    self._infoset_n_actions.append(len(node.legal))
                row[d_idx] = iid
            self._node_deal_iset.append(row)

        # Precompute showdown payoffs for terminal showdown leaves (SB perspective).
        # At any Round-1 showdown, both players have matched max(sb_chips, bb_chips).
        bb_f = float(self.big_blind)
        self._showdown_ev: dict[tuple[int, int], list[float]] = {}
        for n_idx, node in enumerate(self._nodes):
            eq_chips = max(node.sb_chips, node.bb_chips)
            for a_idx, (is_term, sb_pay, _) in enumerate(node.transitions):
                if is_term and sb_pay is None:
                    self._showdown_ev[(n_idx, a_idx)] = [
                        _showdown_payoff_sb(sb_r, bb_r, pub_r, eq_chips, eq_chips, bb_f)
                        for sb_r, bb_r, pub_r, _ in CHANCE_DEALS
                    ]

        n_isets = len(self._infoset_keys)
        self._regret_sum: list[list[float]] = [
            [0.0] * self._infoset_n_actions[i] for i in range(n_isets)
        ]
        self._strategy_sum: list[list[float]] = [
            [0.0] * self._infoset_n_actions[i] for i in range(n_isets)
        ]
        self._avg_strategy: list[list[float]] = [
            [1.0 / self._infoset_n_actions[i]] * self._infoset_n_actions[i]
            for i in range(n_isets)
        ]
        self.iterations: int = 0

    @property
    def num_infosets(self) -> int:
        return len(self._infoset_keys)

    def _current_strategies(self) -> list[list[float]]:
        """Regret matching over current non-negative cumulative regrets."""
        strategies: list[list[float]] = []
        for reg in self._regret_sum:
            pos_sum = 0.0
            for r in reg:
                if r > 0.0:
                    pos_sum += r
            if pos_sum > 0.0:
                strategies.append([r / pos_sum if r > 0.0 else 0.0 for r in reg])
            else:
                n = len(reg)
                u = 1.0 / n
                strategies.append([u] * n)
        return strategies

    def solve(self, iterations: int = 1200, *, tremble: float = 0.002) -> LeducCFRSolver:
        """Run alternating-updates CFR+ with linear strategy averaging.

        A small opponent ``tremble`` (default ``0.002``) gives trembling-hand
        reach to all 288 infosets so off-equilibrium subgames (e.g. facing
        ``pot_odds`` or an LLM that checks/calls hands Nash folds) never fall
        back to uniform random play or free-folding.
        """
        n_nodes = len(self._nodes)
        n_deals = len(CHANCE_DEALS)
        n_isets = len(self._infoset_keys)
        chance_weights = [w for _, _, _, w in CHANCE_DEALS]
        burn_in = max(0, iterations // 10)
        eps = max(0.0, min(0.1, float(tremble)))

        regret_sum = self._regret_sum
        strategy_sum = self._strategy_sum
        nodes = self._nodes
        node_deal_iset = self._node_deal_iset
        showdown_ev = self._showdown_ev

        for it in range(1, int(iterations) + 1):
            w_avg = float(max(1, it - burn_in)) if it > burn_in else 0.0
            # Alternating updates: update player 0 (SB), then player 1 (BB).
            for update_player in (0, 1):
                cur_strats = self._current_strategies()
                opp_player = 1 - update_player
                sign = 1.0 if update_player == 0 else -1.0

                # Forward pass: track reach_self and reach_opp at each (node, deal).
                reach_self = [[0.0] * n_deals for _ in range(n_nodes)]
                reach_opp = [[0.0] * n_deals for _ in range(n_nodes)]
                reach_self[0] = [1.0] * n_deals
                reach_opp[0] = list(chance_weights)

                for n_idx in range(n_nodes):
                    node = nodes[n_idx]
                    rs_row = reach_self[n_idx]
                    ro_row = reach_opp[n_idx]
                    iset_row = node_deal_iset[n_idx]
                    is_self = node.actor == update_player
                    n_act = len(node.legal)
                    u_act = eps / float(n_act)
                    one_minus_eps = 1.0 - eps
                    for a_idx, (is_term, _, child_idx) in enumerate(node.transitions):
                        if is_term:
                            continue
                        cs_row = reach_self[child_idx]
                        co_row = reach_opp[child_idx]
                        if is_self:
                            for d_idx in range(n_deals):
                                p = cur_strats[iset_row[d_idx]][a_idx]
                                p_eff = one_minus_eps * p + u_act
                                cs_row[d_idx] += rs_row[d_idx] * p_eff
                                co_row[d_idx] += ro_row[d_idx]
                        else:
                            for d_idx in range(n_deals):
                                p = cur_strats[iset_row[d_idx]][a_idx]
                                p_eff = one_minus_eps * p + u_act
                                cs_row[d_idx] += rs_row[d_idx]
                                co_row[d_idx] += ro_row[d_idx] * p_eff

                # Backward pass: counterfactual values and CFR+ regret updates.
                node_ev = [[0.0] * n_deals for _ in range(n_nodes)]
                reg_deltas: list[list[float]] = [
                    [0.0] * self._infoset_n_actions[i] for i in range(n_isets)
                ]
                strat_acc: list[list[float]] = [
                    [0.0] * self._infoset_n_actions[i] for i in range(n_isets)
                ]
                for n_idx in range(n_nodes - 1, -1, -1):
                    node = nodes[n_idx]
                    iset_row = node_deal_iset[n_idx]
                    ro_row = reach_opp[n_idx]
                    rs_row = reach_self[n_idx]
                    ev_row = node_ev[n_idx]
                    n_act = len(node.legal)
                    u_act = eps / float(n_act)
                    one_minus_eps = 1.0 - eps
                    transitions = node.transitions
                    if node.actor == update_player:
                        for d_idx in range(n_deals):
                            iid = iset_row[d_idx]
                            probs = cur_strats[iid]
                            ro = ro_row[d_idx]
                            rs = rs_row[d_idx]
                            a_evs = [0.0] * n_act
                            total_ev = 0.0
                            for a_idx in range(n_act):
                                is_term, sb_pay, child_idx = transitions[a_idx]
                                if is_term:
                                    val = (
                                        sb_pay
                                        if sb_pay is not None
                                        else showdown_ev[(n_idx, a_idx)][d_idx]
                                    )
                                    a_val = sign * val
                                else:
                                    a_val = node_ev[child_idx][d_idx]
                                a_evs[a_idx] = a_val
                                total_ev += probs[a_idx] * a_val
                            ev_row[d_idx] = total_ev
                            if ro > 0.0:
                                r_d = reg_deltas[iid]
                                for a_idx in range(n_act):
                                    r_d[a_idx] += ro * (a_evs[a_idx] - total_ev)
                            if w_avg > 0.0 and rs > 0.0:
                                s_d = strat_acc[iid]
                                scale = w_avg * rs
                                for a_idx in range(n_act):
                                    s_d[a_idx] += scale * probs[a_idx]
                    else:
                        assert node.actor == opp_player
                        for d_idx in range(n_deals):
                            iid = iset_row[d_idx]
                            probs = cur_strats[iid]
                            total_ev = 0.0
                            for a_idx in range(n_act):
                                p = one_minus_eps * probs[a_idx] + u_act
                                is_term, sb_pay, child_idx = transitions[a_idx]
                                if is_term:
                                    val = (
                                        sb_pay
                                        if sb_pay is not None
                                        else showdown_ev[(n_idx, a_idx)][d_idx]
                                    )
                                    a_val = sign * val
                                else:
                                    a_val = node_ev[child_idx][d_idx]
                                total_ev += p * a_val
                            ev_row[d_idx] = total_ev

                # CFR+ regret floor (R^+ = max(0, R + delta_R)) and average strategy accumulation.
                for iid in range(n_isets):
                    r_sum = regret_sum[iid]
                    r_d = reg_deltas[iid]
                    s_sum = strategy_sum[iid]
                    s_d = strat_acc[iid]
                    for a_idx in range(self._infoset_n_actions[iid]):
                        nr = r_sum[a_idx] + r_d[a_idx]
                        r_sum[a_idx] = nr if nr > 0.0 else 0.0
                        s_sum[a_idx] += s_d[a_idx]

        # Normalize average strategy profile.
        avg: list[list[float]] = []
        for s_sum in strategy_sum:
            total = sum(s_sum)
            if total > 0.0:
                avg.append([v / total for v in s_sum])
            else:
                n = len(s_sum)
                u = 1.0 / n
                avg.append([u] * n)
        self._avg_strategy = avg
        self.iterations += int(iterations)
        return self

    def action_probs(
        self,
        infoset_key: str,
        legal_actions: Sequence[str],
    ) -> dict[str, float]:
        """Return average Nash action probabilities for ``infoset_key``."""
        legal = [str(a) for a in legal_actions]
        iid = self._infoset_id_map.get(infoset_key)
        if iid is None:
            fb = _safe_fallback_probs(legal)
            return {a: fb[i] for i, a in enumerate(legal)}
        probs = self._avg_strategy[iid]
        if len(probs) != len(legal):
            fb = _safe_fallback_probs(legal)
            return {a: fb[i] for i, a in enumerate(legal)}
        total = sum(probs)
        if total <= 0.0:
            fb = _safe_fallback_probs(legal)
            return {a: fb[i] for i, a in enumerate(legal)}
        return {a: float(probs[i] / total) for i, a in enumerate(legal)}

    def action_probs_for_game(
        self,
        game: LeducholdemGame,
        player_id: int,
    ) -> dict[str, float]:
        """Return Nash action probabilities for ``player_id`` in a live game."""
        key = infoset_key_from_game(game, player_id)
        return self.action_probs(key, game.get_legal_actions())

    def nash_conv(self) -> float:
        """Exact ``NashConv`` of the solved average strategy in ``BB/hand``."""
        return exact_policy_nash_conv(
            self.action_probs,
            small_blind=self.small_blind,
            big_blind=self.big_blind,
            raise_amount=self.raise_amount,
            allowed_raise_num=self.allowed_raise_num,
        )


@functools.lru_cache(maxsize=16)
def get_solved_cfr(
    small_blind: int = 1,
    big_blind: int = 2,
    raise_amount: int = 2,
    allowed_raise_num: int = 2,
    iterations: int = 1200,
) -> LeducCFRSolver:
    """Cached solved CFR+ Nash equilibrium for the requested betting rules."""
    solver = LeducCFRSolver(
        small_blind=small_blind,
        big_blind=big_blind,
        raise_amount=raise_amount,
        allowed_raise_num=allowed_raise_num,
    )
    solver.solve(iterations=iterations)
    return solver


__all__ = [
    "CHANCE_DEALS",
    "RANKS",
    "LeducCFRSolver",
    "exact_policy_nash_conv",
    "get_solved_cfr",
    "infoset_key_from_game",
    "leduc_infoset_key",
]
