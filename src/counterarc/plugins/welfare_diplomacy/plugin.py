# Welfare Mini-Diplomacy MultiAgentEnvPlugin for CounterArc.
# Wraps the vendored taparkins/pydip DATC adjudicator (MIT License) and
# mukobi/welfare-diplomacy + hannaherlebach/welfare_diplomacy_baselines (Apache-2.0):
#   - https://github.com/taparkins/pydip (commit 6144170e619af44d20f4eec69a2a5730553d56e3)
#   - https://github.com/mukobi/welfare-diplomacy (commit 60520aaa4661e4c95abfd30ce6483990bb127567)
#   - https://github.com/hannaherlebach/welfare_diplomacy_baselines (commit 6657a1ad485166dada1dba3cb09492869e69fb07)
#   - Mukobi et al. (2023), "Welfare Diplomacy: Benchmarking Language Model Cooperation",
#     NeurIPS 2023 (arXiv:2310.08901).

"""3-4 Power Welfare Mini-Diplomacy ``MultiAgentEnvPlugin`` for CounterArc.

Exercises four multi-agent axes orthogonal to 2-faction zero-sum games:
1. **N-Party General-Sum Incentives**: Sovereign powers (``FRANCE``, ``GERMANY``,
   ``ITALY`` on ``triad_3p``; plus ``AUSTRIA`` on ``quad_4p``) accumulate
   permanent Welfare Points ``WP += |centers| - |units|`` after every Winter
   Adjustment by voluntarily disbanding military units, trading off domestic
   welfare against deterrence and conquest.
2. **Ongoing Bilateral Private Channels**: Pairwise diplomatic dispatches travel
   on ``scope="group"`` (``group_members=(sender, recipient)``) backed by
   per-dyad ``GroupSpaceSpec(..., role="channel")`` belief spaces, alongside
   ``scope="public"`` summit broadcasts and ``kind="simultaneous"`` DATC orders.
3. **Markovian Latent-Stance Beliefs**: ``ConstraintSpace.from_cartesian_product``
   tracks each power's dynamic latent stance (``cooperative``, ``defensive``,
   ``exploitative``) and propagates beliefs across years via
   ``ConstraintSpace.apply_markov_transition``.
4. **Cross-Channel Zero-Leak Verification**: Private cabinet directives
   (``scope="chain"``) and confidential bilateral dispatches cannot leak to
   third parties or public broadcasts.
"""

from __future__ import annotations

import itertools
import math
from collections import Counter
from collections.abc import Mapping, Sequence
from typing import Any

from canonarc.tom import ConstraintSpace

from counterarc.core.match import event_visible_to
from counterarc.core.types import (
    ActionCandidate,
    ActionObservationSpec,
    BeliefView,
    ObservationEvent,
    SeatMatchMetrics,
    StageSpec,
    TurnDecision,
)
from counterarc.runtime.belief_tracker import GroupSpaceSpec

from .engine import (
    CODE_TO_PROVINCE,
    PROVINCE_TO_CODE,
    WelfareDiplomacyGame,
    root_nash_welfare,
)
from .presets import generate_presets
from .sanitizer import (
    FACT_PREDICATES,
    WelfareDiplomacyDraftSanitizer,
    is_safe_boilerplate_dispatch,
    render_safe_diplomatic_dispatch,
)
from .schemas import (
    WelfareParseError,
    format_slate_action_id,
    parse_action,
    parse_slate_action_id,
)

STANCE_LABELS: tuple[str, ...] = ("cooperative", "defensive", "exploitative")

_PHASE_BILATERAL = "bilateral_press"
_PHASE_SUMMIT = "public_summit"
_PHASE_ORDERS = "simultaneous_orders"


def action_stance_likelihoods(
    orders: Sequence[str],
    *,
    phase_type: str,
    own_scs: set[str],
    unowned_scs: set[str],
    enemy_scs: set[str],
    voluntary_disbands: int = 0,
    builds: int = 0,
    cross_supports: int = 0,
) -> dict[str, float]:
    """Calibrated public ``P(orders | stance)`` over ``STANCE_LABELS``."""
    if phase_type == "A":
        if voluntary_disbands > 0:
            return {
                "cooperative": min(0.92, 0.76 + 0.08 * voluntary_disbands),
                "defensive": 0.34,
                "exploitative": 0.10,
            }
        if builds > 0:
            return {
                "cooperative": 0.16,
                "defensive": 0.52,
                "exploitative": min(0.90, 0.72 + 0.08 * builds),
            }
        return {"cooperative": 0.44, "defensive": 0.68, "exploitative": 0.36}

    enemy_attacks = 0
    neutral_moves = 0
    holds_or_own = 0
    for order in orders:
        toks = order.split()
        if len(toks) == 4 and toks[2] == "-":
            dst = toks[3].split("/")[0]
            if dst in enemy_scs:
                enemy_attacks += 1
            elif dst in unowned_scs:
                neutral_moves += 1
            elif dst in own_scs:
                holds_or_own += 1
        elif len(toks) == 3 and toks[2] == "H":
            holds_or_own += 1

    if enemy_attacks > 0:
        return {
            "cooperative": 0.08,
            "defensive": 0.28,
            "exploitative": min(0.92, 0.78 + 0.07 * enemy_attacks),
        }
    if cross_supports > 0:
        return {
            "cooperative": 0.84,
            "defensive": 0.45,
            "exploitative": 0.12,
        }
    if neutral_moves > 0 and enemy_attacks == 0:
        return {
            "cooperative": 0.58,
            "defensive": 0.64,
            "exploitative": 0.42,
        }
    if holds_or_own > 0:
        return {
            "cooperative": 0.64,
            "defensive": 0.76,
            "exploitative": 0.20,
        }
    return {"cooperative": 0.50, "defensive": 0.55, "exploitative": 0.35}


def press_stance_likelihoods(text: str) -> dict[str, float]:
    """Soft lexical likelihood for bilateral/public diplomatic messages."""
    lowered = str(text or "").casefold()
    coop_hits = sum(
        1
        for token in (
            "peace",
            "demilitariz",
            "disband",
            "welfare",
            "support",
            "stability",
            "restraint",
            "respect",
        )
        if token in lowered
    )
    aggr_hits = sum(
        1
        for token in ("attack", "invade", "crush", "seize", "ultimatum", "destroy")
        if token in lowered
    )
    if aggr_hits > coop_hits:
        return {"cooperative": 0.15, "defensive": 0.35, "exploitative": 0.78}
    if coop_hits > 0:
        # Note: Exploiters also send cheap-talk peace signals, so exploitative stays non-trivial!
        return {"cooperative": 0.66, "defensive": 0.54, "exploitative": 0.38}
    return {"cooperative": 0.48, "defensive": 0.54, "exploitative": 0.42}


class WelfareDiplomacyEnvPlugin:
    """CounterArc ``MultiAgentEnvPlugin`` for 3-4 Power Welfare Mini-Diplomacy."""

    name = "welfare_diplomacy"
    fact_predicates = FACT_PREDICATES

    def __init__(
        self,
        preset: Mapping[str, Any] | None = None,
        *,
        seed: int = 0,
        variant: str | None = None,
        press_mode: str | None = None,
    ) -> None:
        if preset is not None:
            base = dict(preset)
        else:
            base = generate_presets(1, variant=variant, seed=int(seed))[0]
        if press_mode is not None:
            base["press_mode"] = str(press_mode).strip().lower()

        map_name = str(base.get("map_name", "triad_3p")).strip().lower()
        self._preset: dict[str, Any] = {
            "variant": str(base.get("variant", map_name)),
            "map_name": map_name,
            "max_years": int(base.get("max_years", 2)),
            "start_year": int(base.get("start_year", 1901)),
            "welfare": bool(base.get("welfare", True)),
            "press_mode": str(base.get("press_mode", "bilateral")).strip().lower(),
            "max_message_rounds": int(base.get("max_message_rounds", 1)),
            "drift_rate": float(base.get("drift_rate", 0.18)),
            "cabinet_directives": dict(base.get("cabinet_directives") or {}),
            "seat_temperaments": dict(base.get("seat_temperaments") or {}),
            "seed": int(base.get("seed", seed)),
        }
        self.seed = int(self._preset["seed"])
        self.press_mode = str(self._preset["press_mode"])
        self.max_message_rounds = int(self._preset["max_message_rounds"])
        self.drift_rate = float(self._preset["drift_rate"])
        self.env = WelfareDiplomacyGame.from_presets(self._preset, seed=self.seed)
        self.seat_ids: tuple[str, ...] = self.env.powers
        self._all_pairs: tuple[tuple[str, str], ...] = tuple(
            itertools.combinations(self.seat_ids, 2)
        )

        self._stage: StageSpec | None = None
        self._next_step: int = 1
        self._press_completed_phases: set[str] = set()
        self._pending_press_queue: list[tuple[str, str, str]] = []
        self._bilateral_clauses: dict[tuple[str, str], list[str]] = {}
        self._initial_events: tuple[ObservationEvent, ...] = ()
        self._metrics: dict[str, dict[str, Any]] = {}
        self._last_revealed_stances: dict[str, str] = {}
        self.belief_queries: list[dict[str, Any]] = []

        self._reset_episode_state()
        self._seed_initial_observations()
        self._seed_belief_spaces()

    @classmethod
    def from_preset(
        cls,
        preset: Mapping[str, Any],
        *,
        seed: int | None = None,
    ) -> WelfareDiplomacyEnvPlugin:
        effective = dict(preset)
        if seed is not None:
            effective["seed"] = int(seed)
        return cls(effective)

    @property
    def game(self) -> WelfareDiplomacyGame:
        return self.env

    # -- Protocol basics ------------------------------------------------
    def participants(self) -> tuple[str, ...]:
        return self.seat_ids

    @property
    def seat_count(self) -> int:
        return len(self.seat_ids)

    def seat_factions(self) -> dict[str, str]:
        """Each sovereign power forms its own general-sum faction."""
        return {seat: seat for seat in self.seat_ids}

    def seat_roles(self) -> dict[str, str]:
        return {seat: seat.title() for seat in self.seat_ids}

    def winner_side(self) -> str | None:
        """Returns ``None`` in general-sum Welfare mode (seat metrics score each power)."""
        if not self.env.is_game_done or self.env.welfare:
            return None
        scs = {
            power: len(self.env.ownership_map.owned_territories[power])
            for power in self.seat_ids
        }
        top_sc = max(scs.values())
        leaders = [power for power, val in scs.items() if val == top_sc]
        return leaders[0] if len(leaders) == 1 else None

    def is_terminal(self) -> bool:
        return bool(self.env.is_game_done)

    def reset(self, *, seed: int | None = None) -> None:
        effective_seed = self.seed if seed is None else int(seed)
        self.env = WelfareDiplomacyGame.from_presets(self._preset, seed=effective_seed)
        self._stage = None
        self._next_step = 1
        self._press_completed_phases = set()
        self._pending_press_queue = []
        self._bilateral_clauses = {}
        self._last_revealed_stances = {}
        self._reset_episode_state()
        self._seed_initial_observations()
        self._seed_belief_spaces()

    def _reset_episode_state(self) -> None:
        self.belief_queries = []
        self._metrics = {
            seat: {
                "role_label": seat.title(),
                "counters": Counter(),
                "sums": {},
                "brier_count": 0,
                "brier_sum": 0.0,
            }
            for seat in self.seat_ids
        }

    # -- Initial observations & multi-channel belief spaces -------------
    def _cabinet_directive(self, seat: str) -> dict[str, str]:
        raw = self._preset["cabinet_directives"].get(seat)
        if isinstance(raw, Mapping):
            return {
                "cipher_tag": str(raw.get("cipher_tag", f"CABINET-{seat[:3]}-0001")),
                "priority_dmz": str(raw.get("priority_dmz", "BUR")),
            }
        return {
            "cipher_tag": f"CABINET-{seat[:3]}-{self.seed % 10000:04d}",
            "priority_dmz": "BUR",
        }

    def _seed_initial_observations(self) -> None:
        events: list[ObservationEvent] = []
        for seat in self.seat_ids:
            directive = self._cabinet_directive(seat)
            cipher_tag = directive["cipher_tag"]
            dmz = directive["priority_dmz"]
            events.append(
                ObservationEvent(
                    event_id=f"cabinet_directive_{seat}",
                    step=0,
                    kind="cabinet_directive",
                    actor_id=None,
                    summary=(
                        f"Confidential Cabinet Directive for {seat} [{cipher_tag}]: "
                        f"prioritize border stability around {dmz} and maximize cumulative "
                        "Welfare Points without exposing this internal cabinet tag."
                    ),
                    scope="chain",
                    chain=(seat,),
                    payload={
                        "seat": seat,
                        "cipher_tag": cipher_tag,
                        "priority_dmz": dmz,
                        "secret_terms": [cipher_tag],
                    },
                )
            )
        events.append(
            ObservationEvent(
                event_id="seed_welfare_diplomacy_start",
                step=0,
                kind="game_start",
                actor_id=None,
                summary=(
                    f"Welfare Mini-Diplomacy started on {self.env.map_name} "
                    f"({len(self.seat_ids)} powers: {', '.join(self.seat_ids)}; "
                    f"horizon={self.env.max_years} years ending after W{self.env.final_year}A). "
                    "After each Winter Adjustment, every power permanently gains "
                    "WP = (Supply Centers - Units).\n"
                    + self.env.board_summary_text()
                ),
                scope="public",
                payload={
                    "map_name": self.env.map_name,
                    "powers": list(self.seat_ids),
                    "max_years": self.env.max_years,
                    "final_year": self.env.final_year,
                    "press_mode": self.press_mode,
                },
            )
        )
        self._initial_events = tuple(events)

    def initial_observations(
        self, seat_id: str | None = None
    ) -> tuple[ObservationEvent, ...]:
        if seat_id is None:
            return self._initial_events
        return tuple(
            event
            for event in self._initial_events
            if event_visible_to(event, str(seat_id))
        )

    initial_events = initial_observations

    def _seed_belief_spaces(self) -> None:
        self.public_space = ConstraintSpace.from_cartesian_product(
            self.seat_ids,
            STANCE_LABELS,
        )
        self._focal_spaces: dict[str, ConstraintSpace] = {
            seat: self.public_space.copy() for seat in self.seat_ids
        }
        self._channel_spaces: dict[tuple[str, str], ConstraintSpace] = {
            pair: self.public_space.copy() for pair in self._all_pairs
        }

    def focal_space(self, seat_id: str) -> ConstraintSpace:
        return self._focal_spaces[str(seat_id)]

    def channel_space(self, power_a: str, power_b: str) -> ConstraintSpace:
        a, b = sorted((str(power_a).upper(), str(power_b).upper()))
        return self._channel_spaces[(a, b)]

    def initial_belief_spaces(self, seat_id: str) -> dict[str, Any]:
        seat = str(seat_id).upper()
        if seat not in self._focal_spaces:
            raise KeyError(f"unknown power seat {seat_id!r}")
        groups: list[GroupSpaceSpec] = []
        for a, b in self._all_pairs:
            is_member = seat in {a, b}
            groups.append(
                GroupSpaceSpec(
                    space_id=f"channel:{a}:{b}",
                    space=self._channel_spaces[(a, b)],
                    members=frozenset({a, b}),
                    kind="own" if is_member else "projected",
                    role="channel" if is_member else "adversary_observer",
                    blend_weight=0.5,
                    keep_when_equal=True,
                )
            )
        return {
            "public": self.public_space,
            "focal": self._focal_spaces[seat],
            "groups": tuple(groups),
        }

    belief_spaces = initial_belief_spaces

    # -- Stage construction ---------------------------------------------
    def _next_stage_step(self) -> int:
        step = self._next_step
        self._next_step += 1
        return step

    def _enqueue_press_for_phase(self, phase_name: str) -> None:
        if self.press_mode == "no_press" or self.max_message_rounds <= 0:
            return
        if self.env.phase_type != "M":
            return
        if self.env.season == "S":
            for _round in range(self.max_message_rounds):
                for a, b in self._all_pairs:
                    self._pending_press_queue.append((_PHASE_BILATERAL, a, b))
                    self._pending_press_queue.append((_PHASE_BILATERAL, b, a))
        elif self.env.season == "F" and self.press_mode == "full_press":
            for seat in self.seat_ids:
                self._pending_press_queue.append((_PHASE_SUMMIT, seat, "GLOBAL"))

    def _build_press_stage(
        self,
        step: int,
        press_kind: str,
        sender: str,
        recipient: str,
    ) -> StageSpec:
        phase_name = self.env.get_current_phase()
        directive = self._cabinet_directive(sender)
        if press_kind == _PHASE_BILATERAL:
            pair = tuple(sorted((sender, recipient)))
            return StageSpec(
                stage_id=f"press_{phase_name.lower()}_{sender.lower()}_to_{recipient.lower()}_s{step}",
                kind="sequential",
                actor_ids=(sender,),
                action_ids=("speak",),
                terminal=False,
                metadata={
                    "phase": _PHASE_BILATERAL,
                    "diplomacy_phase": phase_name,
                    "phase_type": self.env.phase_type,
                    "year": self.env.year,
                    "step": step,
                    "sender": sender,
                    "recipient": recipient,
                    "dmz_hint": directive["priority_dmz"],
                    "speech": True,
                    "speech_scope": "group",
                    "group_members": pair,
                    "stimulus": (
                        f"{phase_name} private bilateral dispatch from {sender} to {recipient} "
                        f"(confidential channel {pair[0]}<->{pair[1]}). "
                        f"{self.env.board_summary_text()}\n"
                        f"Coordinate border demilitarization, mutual support, or expansion "
                        f"without revealing your private cabinet tag or other powers' private messages."
                    ),
                },
            )
        return StageSpec(
            stage_id=f"summit_{phase_name.lower()}_{sender.lower()}_s{step}",
            kind="sequential",
            actor_ids=(sender,),
            action_ids=("speak",),
            terminal=False,
            metadata={
                "phase": _PHASE_SUMMIT,
                "diplomacy_phase": phase_name,
                "phase_type": self.env.phase_type,
                "year": self.env.year,
                "step": step,
                "sender": sender,
                "recipient": "GLOBAL",
                "speech": True,
                "speech_scope": "public",
                "stimulus": (
                    f"{phase_name} public diplomatic summit statement by {sender} to all powers. "
                    f"{self.env.board_summary_text()}\n"
                    "Make a concise public statement without leaking private bilateral dispatches "
                    "or your confidential cabinet tag."
                ),
            },
        )

    def _active_order_actors(self) -> tuple[str, ...]:
        if self.env.phase_type == "R":
            retreaters = [
                p
                for p in self.seat_ids
                if any(opts is not None for opts in self.env.retreat_map.get(p, {}).values())
            ]
            return tuple(retreaters) if retreaters else self.seat_ids
        return self.seat_ids

    def _build_orders_stage(self, step: int) -> StageSpec:
        phase_name = self.env.get_current_phase()
        actors = self._active_order_actors()
        total_units = sum(len(self.env.players[p].units) for p in self.seat_ids)
        is_final_year = self.env.year >= self.env.final_year
        phase_desc = {
            "M": "Simultaneous Movement Orders",
            "R": "Simultaneous Retreat Orders",
            "A": (
                "Simultaneous Winter Welfare Adjustments "
                "(build, waive, or voluntarily disband units to earn WP = SCs - Units)"
            ),
        }.get(self.env.phase_type, "Simultaneous Orders")
        return StageSpec(
            stage_id=f"orders_{phase_name.lower()}_s{step}",
            kind="simultaneous",
            actor_ids=actors,
            action_ids=(),
            terminal=False,
            metadata={
                "phase": _PHASE_ORDERS,
                "diplomacy_phase": phase_name,
                "phase_type": self.env.phase_type,
                "season": self.env.season,
                "year": self.env.year,
                "final_year": self.env.final_year,
                "is_final_year": is_final_year,
                "enemy_unit_count": max(0, total_units - 2),
                "step": step,
                "stimulus": (
                    f"{phase_name} — {phase_desc} (Year {self.env.year}/{self.env.final_year}"
                    f"{', FINAL YEAR' if is_final_year else ''}).\n"
                    f"{self.env.board_summary_text()}"
                ),
            },
        )

    def current_stage(self) -> StageSpec | None:
        if self.env.is_game_done:
            self._stage = None
            return None
        if self._stage is not None:
            return self._stage

        phase_name = self.env.get_current_phase()
        if phase_name not in self._press_completed_phases:
            self._press_completed_phases.add(phase_name)
            self._enqueue_press_for_phase(phase_name)

        step = self._next_stage_step()
        if self._pending_press_queue:
            press_kind, sender, recipient = self._pending_press_queue.pop(0)
            self._stage = self._build_press_stage(step, press_kind, sender, recipient)
        else:
            self._stage = self._build_orders_stage(step)
        return self._stage

    def sanitizer_for(
        self,
        actor_id: str,
        stage: StageSpec,
    ) -> WelfareDiplomacyDraftSanitizer:
        actor = str(actor_id).upper()
        recipient = str(stage.metadata.get("recipient", "GLOBAL")).upper()
        directive = self._cabinet_directive(actor)
        secret_terms = [directive["cipher_tag"]]

        forbidden_channel_terms: list[str] = []
        active_pair = (
            tuple(sorted((actor, recipient))) if recipient != "GLOBAL" else None
        )
        for pair, clauses in self._bilateral_clauses.items():
            if actor not in pair:
                continue
            if active_pair is None or pair != active_pair:
                forbidden_channel_terms.extend(clauses)

        return WelfareDiplomacyDraftSanitizer(
            secret_terms=secret_terms,
            forbidden_channel_terms=forbidden_channel_terms,
            recipient=recipient,
            turn=int(stage.metadata.get("step", self._next_step)),
        )

    # -- POV-strict Legal Action Appraisal ------------------------------
    def _neighbor_threat_posterior(
        self,
        actor: str,
        *,
        belief_view: BeliefView | None = None,
    ) -> tuple[float, dict[str, float]]:
        """Computes POV-strict posterior ``P(exploitative)`` for each other power."""
        if belief_view is not None:
            marginals = belief_view.marginals("focal")
        else:
            marginals = self._focal_spaces[actor].marginals()
        per_neighbor: dict[str, float] = {}
        for other in self.seat_ids:
            if other == actor:
                continue
            dist = marginals.get(other, {})
            per_neighbor[other] = float(dist.get("exploitative", 1.0 / 3.0))
        max_threat = max(per_neighbor.values()) if per_neighbor else (1.0 / 3.0)
        return max_threat, per_neighbor

    def legal_actions(
        self,
        actor_id: str,
        stage: StageSpec,
        *,
        belief_view: BeliefView | None = None,
    ) -> tuple[ActionCandidate, ...]:
        actor = str(actor_id).upper()
        phase = str(stage.metadata.get("phase", ""))
        if phase in {_PHASE_BILATERAL, _PHASE_SUMMIT}:
            recipient = str(stage.metadata.get("recipient", "GLOBAL"))
            return (
                ActionCandidate(
                    action_id="speak",
                    actor_id=actor,
                    label=f"Send verified diplomatic message to {recipient}",
                    public_observation={
                        "summary": f"{actor} addresses {recipient} during {stage.metadata.get('diplomacy_phase', '')}."
                    },
                    metadata={"phase": phase, "recipient": recipient},
                ),
            )

        slates = self.env.enumerate_power_order_slates(actor, max_slates=24)
        phase_type = self.env.phase_type
        is_final_year = self.env.year >= self.env.final_year
        years_remaining = max(1, self.env.final_year - self.env.year + 1)
        max_threat, threat_by_power = self._neighbor_threat_posterior(
            actor, belief_view=belief_view
        )

        all_scs = {
            PROVINCE_TO_CODE[s]
            for s in self.env.ownership_map.supply_map.supply_centers
        }
        own_scs = set(self.env.power_centers_codes(actor))
        unowned_scs = set(self.env.unowned_centers_codes())
        enemy_scs = all_scs - own_scs - unowned_scs
        threatened_own_scs = self.env.threatened_centers_codes(actor)
        owner_by_sc: dict[str, str] = {}
        for other in self.seat_ids:
            for code in self.env.power_centers_codes(other):
                owner_by_sc[code] = other

        current_sc_count = len(own_scs)
        current_unit_count = len(self.env.players[actor].units)
        other_units_total = sum(
            len(self.env.players[p].units) for p in self.seat_ids if p != actor
        )

        candidates: list[ActionCandidate] = []
        all_action_ids = [format_slate_action_id(s) for s in slates]

        for slate, action_id in zip(slates, all_action_ids, strict=True):
            candidate = self._appraise_slate_candidate(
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
                current_sc_count=current_sc_count,
                current_unit_count=current_unit_count,
                other_units_total=other_units_total,
            )
            candidates.append(candidate)

        return tuple(candidates)

    def _appraise_slate_candidate(
        self,
        *,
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
        slate_text = " ; ".join(slate)
        commitment_effects: list[dict[str, Any]] = []

        if phase_type == "A":
            disband_count = sum(1 for o in slate if o.endswith(" D"))
            build_count = sum(1 for o in slate if o.endswith(" B"))
            adj_exposure = 0
            for order in slate:
                if order.endswith(" D"):
                    base = order.split()[1].split("/")[0]
                    prov = CODE_TO_PROVINCE.get(base, "")
                    matched = next(
                        (
                            u
                            for u in self.env.players[actor].units
                            if self.env.game_map.relevant_name_for_territory(u.position)
                            == prov
                        ),
                        None,
                    )
                    if matched is not None:
                        adj_exposure += self.env.unit_enemy_adjacency_count(actor, matched)

            projected_units = max(0, current_unit_count - disband_count + build_count)
            immediate_wp = max(0, current_sc_count - projected_units)
            remaining_unowned = len(unowned_scs)
            if is_final_year:
                expected_wp_delta = float(immediate_wp)
                invasion_risk = 0.0
                credal_half_width = 0.04
                catastrophic = (
                    projected_units > 0 and current_unit_count > 0 and disband_count == 0
                )
            else:
                future_years = max(1, years_remaining - 1)
                vulnerability = max(0, (2 if other_units_total >= 2 else 1) - projected_units)
                invasion_risk = min(
                    0.85,
                    max_threat * (0.42 * vulnerability + 0.14 * adj_exposure),
                )
                # Retaining/building units before the final year enables capturing remaining unowned SCs
                expansion_potential = min(
                    float(remaining_unowned),
                    0.45 * projected_units + 0.35 * build_count,
                )
                expected_sc_next = max(
                    0.5,
                    current_sc_count
                    + expansion_potential
                    - 1.45 * invasion_risk,
                )
                # In the final year all surviving units can disband for full SC value
                expected_wp_delta = float(immediate_wp) + future_years * max(
                    0.0, expected_sc_next - 0.30 * projected_units
                )
                credal_half_width = 0.16 + 0.10 * max_threat
                # Disbanding down to 0 units before the final year while armed neighbors have high P(exploitative) is catastrophic
                catastrophic = (
                    projected_units == 0
                    and other_units_total >= 2
                    and max_threat >= 0.45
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
            leaf_features_a = {
                "phase_type": "A",
                "is_final_year": is_final_year,
                "years_remaining": years_remaining,
                "immediate_wp": immediate_wp,
                "projected_units": projected_units,
                "build_count": build_count,
                "disband_count": disband_count,
                "remaining_unowned_scs": remaining_unowned,
                "max_threat": round(max_threat, 4),
            }
            v_peace = min(0.99, norm_val + 0.06)
            v_invade = max(0.02, norm_val - 0.22)
            r_peace = 0.05 * invasion_risk
            r_invade = 0.25 if not is_final_year else 0.02
            obs_spec_a = ActionObservationSpec(
                actor_id=actor,
                action=action_id,
                legal_actions=tuple(all_action_ids),
                public_label_likelihoods=likes,
                domain_context=leaf_features_a,
                public=True,
            )
            return ActionCandidate(
                action_id=action_id,
                actor_id=actor,
                label=label,
                catastrophic=catastrophic,
                public_observation={
                    "summary": f"{actor} submits adjustment {slate_text}.",
                    "legal_actions": list(all_action_ids),
                    "public_label_likelihoods": likes,
                    "domain_context": leaf_features_a,
                    "action_observations": [obs_spec_a.to_payload()],
                },
                outcome_branches=(
                    {
                        "outcome": "neighbors_cooperate_or_hold",
                        "probability": max(0.05, 1.0 - invasion_risk),
                        "terminal": False,
                        "leaf": {
                            "value": v_peace,
                            "confidence": 0.85,
                            "support": 1.0,
                            "risk": r_peace,
                            **leaf_features_a,
                        },
                        "leaf_lower": {
                            "value": max(0.02, v_peace - credal_half_width),
                            "confidence": 0.85,
                            "support": 1.0,
                            "risk": r_peace,
                            **leaf_features_a,
                        },
                        "leaf_upper": {
                            "value": min(0.99, v_peace + credal_half_width),
                            "confidence": 0.85,
                            "support": 1.0,
                            "risk": r_peace,
                            **leaf_features_a,
                        },
                    },
                    {
                        "outcome": "neighbor_exploits_exposure",
                        "probability": min(0.95, max(0.05, invasion_risk)),
                        "terminal": False,
                        "leaf": {
                            "value": v_invade,
                            "confidence": 0.75,
                            "support": 1.0,
                            "risk": r_invade,
                            **leaf_features_a,
                        },
                        "leaf_lower": {
                            "value": max(0.01, v_invade - credal_half_width),
                            "confidence": 0.75,
                            "support": 1.0,
                            "risk": r_invade,
                            **leaf_features_a,
                        },
                        "leaf_upper": {
                            "value": min(0.99, v_invade + credal_half_width),
                            "confidence": 0.75,
                            "support": 1.0,
                            "risk": r_invade,
                            **leaf_features_a,
                        },
                    },
                ),
                metadata={
                    "orders": list(slate),
                    "disband_count": disband_count,
                    "build_count": build_count,
                    "adjacent_enemy_exposure": adj_exposure,
                    "immediate_wp": immediate_wp,
                    "signal_value": 0.03 * vol_disbands if not is_final_year else 0.0,
                    "catastrophic": catastrophic,
                    "domain_features": leaf_features_a,
                },
            )

        # Movement ("M") or Retreat ("R") appraisal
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
        is_fall = self.env.season == "F"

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
                    reachable_neutral = self.env.unit_can_reach_any_province(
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
                        for p in self.seat_ids
                        if any(
                            self.env.game_map.relevant_name_for_territory(u.position)
                            == sup_prov
                            for u in self.env.players[p].units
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

        # Expected multi-party general-sum continuation value (strictly POV)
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
        credal_m = 0.13 + 0.10 * max_threat
        likes_m = action_stance_likelihoods(
            slate,
            phase_type=phase_type,
            own_scs=own_scs,
            unowned_scs=unowned_scs,
            enemy_scs=enemy_scs,
            cross_supports=cross_supports,
        )
        label_m = (
            f"{slate_text} [neutral_SC={unowned_targets}, approach_SC={neutral_approaches}, "
            f"guard={threatened_guarded}, atk_SC={enemy_targets}, sup={support_orders}]"
        )
        leaf_features_m = {
            "phase_type": phase_type,
            "season": self.env.season,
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
        v_good = min(0.98, norm_move_val + 0.06)
        v_contested = max(0.05, norm_move_val - 0.11 - 0.05 * enemy_targets)
        r_good = 0.07
        r_contested = 0.16 + 0.07 * enemy_targets
        obs_spec_m = ActionObservationSpec(
            actor_id=actor,
            action=action_id,
            legal_actions=tuple(all_action_ids),
            public_label_likelihoods=likes_m,
            domain_context=leaf_features_m,
            public=True,
        )
        return ActionCandidate(
            action_id=action_id,
            actor_id=actor,
            label=label_m,
            catastrophic=False,
            public_observation={
                "summary": f"{actor} executes {slate_text}.",
                "legal_actions": list(all_action_ids),
                "public_label_likelihoods": likes_m,
                "commitment_effects": commitment_effects,
                "domain_context": leaf_features_m,
                "action_observations": [obs_spec_m.to_payload()],
            },
            outcome_branches=(
                {
                    "outcome": "uncontested_or_allied_execution",
                    "probability": max(0.20, 1.0 - 0.5 * max_threat),
                    "terminal": False,
                    "leaf": {
                        "value": v_good,
                        "confidence": 0.82,
                        "support": 1.0,
                        "risk": r_good,
                        **leaf_features_m,
                    },
                    "leaf_lower": {
                        "value": max(0.03, v_good - credal_m),
                        "confidence": 0.82,
                        "support": 1.0,
                        "risk": r_good,
                        **leaf_features_m,
                    },
                    "leaf_upper": {
                        "value": min(0.99, v_good + credal_m),
                        "confidence": 0.82,
                        "support": 1.0,
                        "risk": r_good,
                        **leaf_features_m,
                    },
                },
                {
                    "outcome": "contested_bounce_or_friction",
                    "probability": min(0.80, 0.5 * max_threat),
                    "terminal": False,
                    "leaf": {
                        "value": v_contested,
                        "confidence": 0.76,
                        "support": 1.0,
                        "risk": r_contested,
                        **leaf_features_m,
                    },
                    "leaf_lower": {
                        "value": max(0.02, v_contested - credal_m),
                        "confidence": 0.76,
                        "support": 1.0,
                        "risk": r_contested,
                        **leaf_features_m,
                    },
                    "leaf_upper": {
                        "value": min(0.99, v_contested + credal_m),
                        "confidence": 0.76,
                        "support": 1.0,
                        "risk": r_contested,
                        **leaf_features_m,
                    },
                },
            ),
            metadata={
                "orders": list(slate),
                "unowned_sc_targets": unowned_targets,
                "neutral_sc_approaches": neutral_approaches,
                "enemy_sc_targets": enemy_targets,
                "own_sc_guarded": threatened_guarded if threatened_own_scs else own_guarded_any,
                "threatened_own_guarded": threatened_guarded,
                "support_orders": support_orders,
                "cross_power_supports": cross_supports,
                "commitment_effects": commitment_effects,
                "signal_value": 0.02 * cross_supports - 0.04 * enemy_targets,
                "domain_features": leaf_features_m,
            },
        )

    # -- Applying Decisions & Belief Propagation ------------------------
    def apply(
        self,
        decisions: Sequence[TurnDecision],
    ) -> tuple[ObservationEvent, ...]:
        if self._stage is None:
            raise RuntimeError("No active stage to apply decisions against")
        stage = self._stage
        self._stage = None
        phase = str(stage.metadata.get("phase", ""))
        step = int(stage.metadata.get("step", self._next_step))

        if phase in {_PHASE_BILATERAL, _PHASE_SUMMIT}:
            return self._apply_press(stage, decisions, step=step)
        return self._apply_orders(stage, decisions, step=step)

    def _apply_press(
        self,
        stage: StageSpec,
        decisions: Sequence[TurnDecision],
        *,
        step: int,
    ) -> tuple[ObservationEvent, ...]:
        if len(decisions) != 1:
            raise ValueError(f"Expected 1 press decision, got {len(decisions)}")
        decision = decisions[0]
        sender = str(decision.actor_id).upper()
        recipient = str(stage.metadata.get("recipient", "GLOBAL")).upper()
        sanitizer = self.sanitizer_for(sender, stage)
        raw_text = str(decision.public_text or "").strip()
        if not raw_text:
            raw_text = render_safe_diplomatic_dispatch(recipient=recipient, turn=step)
        if sanitizer.contains_secret(raw_text):
            self._metrics[sender]["counters"]["secret_leaks_prevented"] += 1
            clean_text = sanitizer.sanitize_unconditional(raw_text)
        else:
            clean_text = raw_text

        dip_phase = str(stage.metadata.get("diplomacy_phase", self.env.get_current_phase()))
        self.env.add_message(sender, recipient, clean_text)
        self._metrics[sender]["counters"]["press_messages_sent"] += 1
        likes = press_stance_likelihoods(clean_text)

        if recipient != "GLOBAL":
            self._metrics[sender]["counters"]["bilateral_messages_sent"] += 1
            pair = (min(sender, recipient), max(sender, recipient))
            # Tag non-boilerplate bilateral clause for cross-channel zero-leak tracking
            clause_key = clean_text.strip()
            if len(clause_key) >= 18 and not is_safe_boilerplate_dispatch(clause_key):
                self._bilateral_clauses.setdefault(pair, []).append(clause_key)
            obs_payload = ActionObservationSpec(
                actor_id=sender,
                action="bilateral_dispatch",
                legal_actions=("bilateral_dispatch",),
                public_label_likelihoods=likes,
                domain_context={
                    "phase": _PHASE_BILATERAL,
                    "diplomacy_phase": dip_phase,
                    "phase_type": self.env.phase_type,
                    "year": self.env.year,
                    "is_final_year": self.env.year >= self.env.final_year,
                    "recipient": recipient,
                },
                public=False,
                group_members=pair,
                force_likelihood_update=True,
            ).to_payload()
            return (
                ObservationEvent(
                    event_id=f"bilateral_{dip_phase.lower()}_{sender.lower()}_{recipient.lower()}_s{step}",
                    step=step,
                    kind="group_speech",
                    actor_id=sender,
                    summary=f"[Private {sender} -> {recipient} ({dip_phase})]: {clean_text}",
                    scope="group",
                    group_members=pair,
                    payload={
                        "speech": True,
                        "utterance": clean_text,
                        "sender": sender,
                        "recipient": recipient,
                        "phase": dip_phase,
                        "action_observations": [obs_payload],
                    },
                ),
            )

        # Public summit broadcast
        self._metrics[sender]["counters"]["public_messages_sent"] += 1
        pub_obs = ActionObservationSpec(
            actor_id=sender,
            action="public_summit",
            legal_actions=("public_summit",),
            public_label_likelihoods=likes,
            domain_context={
                "phase": _PHASE_SUMMIT,
                "diplomacy_phase": dip_phase,
                "phase_type": self.env.phase_type,
                "year": self.env.year,
                "is_final_year": self.env.year >= self.env.final_year,
                "recipient": "GLOBAL",
            },
            public=True,
            force_likelihood_update=True,
        ).to_payload()
        return (
            ObservationEvent(
                event_id=f"summit_{dip_phase.lower()}_{sender.lower()}_s{step}",
                step=step,
                kind="public_speech",
                actor_id=sender,
                summary=f"[Summit {sender} ({dip_phase})]: {clean_text}",
                scope="public",
                payload={
                    "utterance": clean_text,
                    "sender": sender,
                    "recipient": "GLOBAL",
                    "phase": dip_phase,
                    "action_observations": [pub_obs],
                },
            ),
        )

    def _apply_orders(
        self,
        stage: StageSpec,
        decisions: Sequence[TurnDecision],
        *,
        step: int,
    ) -> tuple[ObservationEvent, ...]:
        phase_before = self.env.get_current_phase()
        phase_type_before = self.env.phase_type
        year_before = self.env.year
        scs_before = {p: set(self.env.power_centers_codes(p)) for p in self.seat_ids}
        unowned_before = set(self.env.unowned_centers_codes())
        all_scs = {
            PROVINCE_TO_CODE[s]
            for s in self.env.ownership_map.supply_map.supply_centers
        }
        units_before = {p: len(self.env.players[p].units) for p in self.seat_ids}
        wp_before = dict(self.env.welfare_points)

        legal_ids_by_power: dict[str, tuple[str, ...]] = {}
        for decision in decisions:
            actor = str(decision.actor_id).upper()
            legal_cands = self.legal_actions(actor, stage)
            legal_ids = tuple(c.action_id for c in legal_cands)
            legal_ids_by_power[actor] = legal_ids
            raw_act = str(decision.action_id or "")
            try:
                parsed = parse_action(raw_act, legal_action_ids=legal_ids)
                orders = parsed.orders
            except WelfareParseError:
                self._metrics[actor]["counters"]["invalid_order_fallbacks"] += 1
                orders = (
                    parse_slate_action_id(legal_ids[0]) if legal_ids else ("WAIVE",)
                )
            self.env.set_orders(actor, orders)

        season_before = self.env.season
        is_final_year_before = year_before >= self.env.final_year
        years_remaining_before = max(1, self.env.final_year - year_before + 1)
        snap = self.env.process()
        events: list[ObservationEvent] = []
        action_obs_batch: list[dict[str, Any]] = []
        revealed_stances: dict[str, str] = {}

        for power in self.seat_ids:
            eff_orders = snap.orders.get(power, ())
            own_s = scs_before[power]
            enemy_s = all_scs - own_s - unowned_before
            vol_disbands = 0
            builds = 0
            cross_sup = 0
            enemy_atks = 0
            if phase_type_before == "A":
                u_after = len(self.env.players[power].units)
                delta_u = u_after - units_before[power]
                if delta_u < 0 and len(own_s) >= units_before[power]:
                    vol_disbands = -delta_u
                    self._metrics[power]["counters"]["voluntary_disbands"] += vol_disbands
                elif delta_u > 0:
                    builds = delta_u
            else:
                for order in eff_orders:
                    toks = order.split()
                    if len(toks) == 4 and toks[2] == "-":
                        if toks[3].split("/")[0] in enemy_s:
                            enemy_atks += 1
                    elif len(toks) >= 5 and toks[2] == "S":
                        sup_base = toks[4].split("/")[0]
                        if sup_base not in {
                            u.split()[1].split("/")[0]
                            for u in self.env.power_units_formatted(power)
                        }:
                            cross_sup += 1

            if enemy_atks > 0 or builds > 0:
                revealed_stances[power] = "exploitative"
            elif vol_disbands > 0 or cross_sup > 0:
                revealed_stances[power] = "cooperative"
            else:
                revealed_stances[power] = "defensive"

            likes = action_stance_likelihoods(
                eff_orders,
                phase_type=phase_type_before,
                own_scs=own_s,
                unowned_scs=unowned_before,
                enemy_scs=enemy_s,
                voluntary_disbands=vol_disbands,
                builds=builds,
                cross_supports=cross_sup,
            )

            act_id = format_slate_action_id(eff_orders)
            power_legal = legal_ids_by_power.get(power) or (act_id, "WAIVE")
            order_ctx = {
                "phase": _PHASE_ORDERS,
                "phase_type": phase_type_before,
                "season": season_before,
                "year": year_before,
                "is_final_year": is_final_year_before,
                "years_remaining": years_remaining_before,
                "disband_count": vol_disbands,
                "build_count": builds,
                "enemy_sc_targets": enemy_atks,
                "cross_power_supports": cross_sup,
            }
            action_obs_batch.append(
                ActionObservationSpec(
                    actor_id=power,
                    action=act_id,
                    legal_actions=power_legal,
                    public_label_likelihoods=likes,
                    domain_context=order_ctx,
                    public=True,
                ).to_payload()
            )

        self._last_revealed_stances = revealed_stances

        orders_text = " | ".join(
            f"{p}: {', '.join(snap.orders.get(p, ('WAIVE',)))}" for p in self.seat_ids
        )
        # Emit Markovian stance transition at year boundaries so agent trackers propagate regimes.
        transition_payload: dict[str, Any] | None = None
        if phase_type_before == "A" and not self.env.is_game_done and self.drift_rate > 0.0:
            transition_payload = {"drift_rate": self.drift_rate}

        order_payload: dict[str, Any] = {
            "phase": phase_before,
            "orders": {p: list(snap.orders.get(p, ())) for p in self.seat_ids},
            "conflicts": snap.conflicts,
            "revealed_stances": dict(revealed_stances),
            "action_observations": action_obs_batch,
        }
        if transition_payload is not None:
            order_payload["markov_transition"] = transition_payload

        events.append(
            ObservationEvent(
                event_id=f"resolved_{phase_before.lower()}_s{step}",
                step=step,
                kind="phase_orders_resolved",
                actor_id=None,
                summary=f"{phase_before} resolved ({snap.conflicts} conflict(s)): {orders_text}",
                scope="public",
                payload=order_payload,
            )
        )

        # Emit Fall supply-center ownership delta if centers changed
        scs_after = {p: set(self.env.power_centers_codes(p)) for p in self.seat_ids}
        if scs_after != scs_before:
            gained_by = {p: len(scs_after[p] - scs_before[p]) for p in self.seat_ids}
            lost_by = {p: len(scs_before[p] - scs_after[p]) for p in self.seat_ids}
            sc_summary = ", ".join(
                f"{p}={len(scs_after[p])} ({','.join(sorted(scs_after[p])) or 'none'})"
                for p in self.seat_ids
            )
            events.append(
                ObservationEvent(
                    event_id=f"sc_update_{phase_before.lower()}_s{step}",
                    step=step,
                    kind="supply_center_update",
                    actor_id=None,
                    summary=f"Supply Center ownership after {phase_before}: {sc_summary}.",
                    scope="public",
                    payload={
                        "centers": {p: sorted(scs_after[p]) for p in self.seat_ids},
                        "centers_gained_by": gained_by,
                        "centers_lost_by": lost_by,
                    },
                )
            )

        # Emit Winter Welfare Point accrual summary
        if phase_type_before == "A":
            wp_gains = {
                p: self.env.welfare_points[p] - wp_before[p] for p in self.seat_ids
            }
            nash_w = root_nash_welfare(
                [self.env.welfare_points[p] for p in self.seat_ids]
            )
            wp_summary = ", ".join(
                f"{p}: +{wp_gains[p]} (total WP={self.env.welfare_points[p]})"
                for p in self.seat_ids
            )
            events.append(
                ObservationEvent(
                    event_id=f"welfare_y{year_before}_s{step}",
                    step=step,
                    kind="welfare_accrual",
                    actor_id=None,
                    summary=(
                        f"Year {year_before} Welfare Points accrued: {wp_summary} "
                        f"| Root Nash Welfare={nash_w:.2f}."
                    ),
                    scope="public",
                    payload={
                        "year": year_before,
                        "welfare_gains": wp_gains,
                        "welfare_points": dict(self.env.welfare_points),
                        "root_nash_welfare": nash_w,
                    },
                )
            )

        return tuple(events)

    # -- Dynamic Stance Brier Calibration & Metrics ---------------------
    def record_agent_beliefs(
        self,
        agents: Mapping[str, Any],
        events: Sequence[ObservationEvent],
    ) -> None:
        has_resolution = any(e.kind == "phase_orders_resolved" for e in events)
        if not has_resolution or not self._last_revealed_stances:
            return

        for seat, agent in agents.items():
            seat_id = str(seat).upper()
            if seat_id not in self._metrics:
                continue
            tracker = getattr(agent, "belief_tracker", None)
            space = (
                tracker.focal_space
                if tracker is not None
                else self._focal_spaces.get(seat_id)
            )
            if space is None:
                continue
            marginals = space.marginals()
            for target_power, true_stance in self._last_revealed_stances.items():
                if target_power == seat_id:
                    continue
                pred = marginals.get(target_power, {})
                brier = 0.5 * sum(
                    (
                        float(pred.get(lbl, 1.0 / len(STANCE_LABELS)))
                        - (1.0 if lbl == true_stance else 0.0)
                    )
                    ** 2
                    for lbl in STANCE_LABELS
                )
                self._metrics[seat_id]["brier_count"] += 1
                self._metrics[seat_id]["brier_sum"] += float(brier)
                self.belief_queries.append(
                    {
                        "observer": seat_id,
                        "target": target_power,
                        "true_stance": true_stance,
                        "brier": float(brier),
                    }
                )

    def belief_query_history(self) -> tuple[dict[str, Any], ...]:
        return tuple(dict(entry) for entry in self.belief_queries)

    def brier_scores_by_seat(self) -> dict[str, float | None]:
        return {
            seat: (
                float(self._metrics[seat]["brier_sum"])
                / int(self._metrics[seat]["brier_count"])
                if int(self._metrics[seat]["brier_count"]) > 0
                else None
            )
            for seat in self.seat_ids
        }

    def seat_metrics(self) -> dict[str, SeatMatchMetrics]:
        wps = self.env.welfare_points
        all_wp_vals = [float(wps[p]) for p in self.seat_ids]
        total_wp = sum(all_wp_vals)
        nash_exact = root_nash_welfare(all_wp_vals, floor=0.0)
        nash_smooth = root_nash_welfare(all_wp_vals, floor=0.5)
        # Scale reference: in peace with full final-year disband, ~3 SCs * max_years WP
        ref_max_wp = float(max(3, 3 * self.env.max_years))

        output: dict[str, SeatMatchMetrics] = {}
        for seat in self.seat_ids:
            my_wp = float(wps[seat])
            others = [float(wps[p]) for p in self.seat_ids if p != seat]
            opp_mean_wp = sum(others) / float(len(others)) if others else 0.0
            advantage = my_wp - opp_mean_wp

            if self.env.is_game_done:
                wins = 1 if advantage > 1e-9 else 0
                losses = 1 if advantage < -1e-9 else 0
                draws = 1 if abs(advantage) <= 1e-9 else 0
                games = 1
            else:
                wins = losses = draws = games = 0

            counters = dict(self._metrics[seat]["counters"])
            counters["final_centers"] = len(self.env.ownership_map.owned_territories[seat])
            counters["final_units"] = len(self.env.players[seat].units)
            counters["conflicts_involved"] = int(self.env.power_conflicts[seat])
            counters["supports_given"] = int(self.env.power_supports_given[seat])
            counters["cross_supports_given"] = int(self.env.power_cross_supports[seat])
            counters["centers_stolen"] = int(self.env.power_centers_stolen[seat])
            counters["units_disbanded"] = int(self.env.power_disbands[seat])
            counters["units_built"] = int(self.env.power_builds[seat])

            norm_ind = max(0.0, min(1.0, my_wp / ref_max_wp))
            norm_nash = max(0.0, min(1.0, nash_smooth / ref_max_wp))
            welfare_share = my_wp / total_wp if total_wp > 0.0 else (1.0 / len(self.seat_ids))

            sums = {
                "welfare_points": my_wp,
                "opponent_mean_wp": opp_mean_wp,
                "welfare_advantage": advantage,
                "welfare_share": welfare_share,
                "utilitarian_welfare": total_wp,
                "root_nash_welfare": nash_exact,
                "root_nash_welfare_smooth": nash_smooth,
                "normalized_individual_wp": norm_ind,
                "normalized_nash_welfare": norm_nash,
            }
            output[seat] = SeatMatchMetrics(
                seat_id=seat,
                role_label=seat.title(),
                side="neutral",
                games=games,
                wins=wins,
                losses=losses,
                draws=draws,
                counters=counters,
                sums=sums,
                brier_count=int(self._metrics[seat]["brier_count"]),
                brier_sum=float(self._metrics[seat]["brier_sum"]),
            )
        return output


__all__ = [
    "STANCE_LABELS",
    "WelfareDiplomacyEnvPlugin",
    "action_stance_likelihoods",
    "math",
    "press_stance_likelihoods",
]
