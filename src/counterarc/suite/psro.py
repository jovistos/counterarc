"""PSRO league coordinator over stationary anchors and live equilibrium mixtures."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import TYPE_CHECKING, Any

from counterarc.core.genome import HarnessGenome
from counterarc.league.metagame import MetaGameLeague
from counterarc.league.runner import EvaluationSummary

from .package import EnvironmentPackage

if TYPE_CHECKING:
    from .evaluator import DealSummary

EvaluateMatchupFn = Callable[
    [HarnessGenome, Sequence[Mapping[str, Any]], str | None, HarnessGenome | None, str, str],
    tuple[tuple["DealSummary", ...], EvaluationSummary, dict[str, Any]],
]


class PSROCoordinator:
    """Manages MetaGameLeague persistence, opponent selection, and matchup scoring."""

    def __init__(
        self,
        package: EnvironmentPackage,
        *,
        seed: int = 0,
        concurrency: int = 1,
        archive: Any | None = None,
        league: MetaGameLeague | None = None,
    ) -> None:
        self.package = package
        self.seed = int(seed)
        self.concurrency = max(1, int(concurrency))
        self.archive = archive
        self.league = league
        self._league_loaded = False
        self._league_genomes: dict[str, HarnessGenome] = {}

    def resolve_policy_genome(self, policy_id: str) -> HarnessGenome | None:
        if policy_id in self._league_genomes:
            return self._league_genomes[policy_id]
        if self.archive is None:
            return None
        try:
            for row in self.archive.ledger():
                if str(row.get("genome_id")) == str(policy_id):
                    candidate_id = str(row.get("candidate_id"))
                    genome = self.archive.load_genome(candidate_id)
                    if isinstance(genome, HarnessGenome):
                        self._league_genomes[policy_id] = genome
                        return genome
        except (FileNotFoundError, KeyError, ValueError):
            return None
        return None

    def ensure_league(self, presets: Sequence[Mapping[str, Any]]) -> MetaGameLeague:
        if self.league is None:
            league: MetaGameLeague | None = None
            if self.archive is not None and not self._league_loaded:
                state = self.archive.read_metagame_state()
                if state:
                    try:
                        league = MetaGameLeague.from_dict(state)
                    except (KeyError, TypeError, ValueError):
                        league = None
            if league is None:
                if not presets:
                    raise ValueError("presets must be non-empty")
                topology = self.package.env_factory(presets[0], self.seed).topology()
                league = MetaGameLeague(
                    payoff_kind=topology.payoff_kind,
                    baseline_utility=topology.baseline_utility,
                    anchor_policy_ids=self.package.psro_anchor_opponents,
                    seed=self.seed,
                )
            self.league = league
        self._league_loaded = True
        for name in self.package.psro_anchor_opponents:
            if name not in self.league.policy_ids:
                self.league.add_policy(name)
        return self.league

    def run_psro_deals(
        self,
        genome: HarnessGenome,
        presets: Sequence[Mapping[str, Any]],
        *,
        evaluate_matchup: EvaluateMatchupFn,
        record_in_league: bool = True,
        anchor_only: bool = False,
    ) -> tuple[tuple[DealSummary, ...], EvaluationSummary, dict[str, Any]]:
        clean_presets = tuple(dict(preset) for preset in presets)
        if not clean_presets:
            raise ValueError("presets must be non-empty")
        league = self.ensure_league(clean_presets)
        candidate_policy_id = genome.genome_id

        # Select matchup opponents *before* inserting candidate_policy_id so an
        # unplayed baseline-padded row never distorts the equilibrium mixture.
        if anchor_only:
            selected = tuple(
                name
                for name in self.package.psro_anchor_opponents
                if name != candidate_policy_id
            )
        else:
            selected = league.select_matchup_opponents(
                exclude=(candidate_policy_id,), max_support=3
            )
        if record_in_league and candidate_policy_id not in league.policy_ids:
            league.add_policy(candidate_policy_id)
        if record_in_league:
            self._league_genomes[candidate_policy_id] = genome
        if not selected:
            selected = tuple(
                name
                for name in self.package.psro_anchor_opponents
                if name != candidate_policy_id
            )[:1] or (self.package.default_opponent,)

        all_summaries: list[DealSummary] = []
        usages: list[Mapping[str, Any]] = []
        for opponent_policy_id in selected:
            opponent_genome = self.resolve_policy_genome(opponent_policy_id)
            if (
                opponent_policy_id not in self.package.opponents
                and opponent_genome is None
            ):
                continue
            deal_summaries, summary, usage = evaluate_matchup(
                genome,
                clean_presets,
                opponent_policy_id if opponent_genome is None else None,
                opponent_genome,
                candidate_policy_id,
                opponent_policy_id,
            )
            usages.append(usage)
            if record_in_league:
                league.record_evaluation(
                    focal_policy_id=candidate_policy_id,
                    opponent_policy_id=opponent_policy_id,
                    candidate_by_faction=summary.candidate_by_faction,
                    opponent_mean_normalized_utility=summary.opponent.mean_normalized_utility,
                    opponent_by_faction=summary.opponent_by_faction,
                )
            all_summaries.extend(deal_summaries)

        if record_in_league and self.archive is not None:
            self.archive.write_metagame_state(league)

        from .evaluator import merge_compute_usages

        compute_usage = merge_compute_usages(usages, concurrency=self.concurrency)
        total_tokens = int(
            dict(compute_usage.get("total", {})).get("total_tokens", 0)
        )
        n_deals = max(1, len(all_summaries))
        tokens_per_deal = total_tokens / float(n_deals)
        wall_time_s_per_deal = (
            sum(
                float(u.get("wall_time_s_per_deal", 0.0)) * int(u.get("deals", 0))
                for u in usages
            )
            / float(n_deals)
        )
        compute_usage["tokens_per_deal"] = round(tokens_per_deal, 3)
        compute_usage["wall_time_s_per_deal"] = round(wall_time_s_per_deal, 6)
        all_deals = tuple(item.deal for item in all_summaries)
        combined = EvaluationSummary.from_deals(all_deals).with_cost_metrics(
            tokens_per_deal=tokens_per_deal,
            wall_time_s_per_deal=wall_time_s_per_deal,
        )
        return tuple(all_summaries), combined, compute_usage


__all__ = ["PSROCoordinator"]
