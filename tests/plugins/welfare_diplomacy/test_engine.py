from __future__ import annotations

import random
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

from counterarc.plugins.welfare_diplomacy.adjudicator import (
    ConvoyMoveCommand,
    ConvoyTransportCommand,
    HoldCommand,
    Map,
    MoveCommand,
    Player,
    RetreatMoveCommand,
    SupportCommand,
    UnitTypes,
    resolve_retreats,
    resolve_turn,
)
from counterarc.plugins.welfare_diplomacy.game import (
    WelfareDiplomacyConfig,
    WelfareDiplomacyGame,
    root_nash_welfare,
)
from counterarc.plugins.welfare_diplomacy.maps import (
    MAP_SPECS,
    build_map_from_spec,
)
from counterarc.plugins.welfare_diplomacy.presets import (
    SPLIT_NAMES,
    VARIANT_NAMES,
    build_split_decks,
    generate_presets,
    split_deck,
)
from counterarc.plugins.welfare_diplomacy.schemas import (
    WelfareParseError,
    format_slate_action_id,
    parse_action,
    parse_slate_action_id,
)


def test_datc_circular_movement_support_cut_and_retreats() -> None:
    # 1. Circular 3-unit movement (DATC 6.C.1): A->B, B->C, C->A all succeed!
    tri_map = Map(
        [
            {"name": "Alpha", "coasts": []},
            {"name": "Beta", "coasts": []},
            {"name": "Gamma", "coasts": []},
        ],
        [("Alpha", "Beta"), ("Beta", "Gamma"), ("Gamma", "Alpha")],
    )
    p1 = Player("P1", tri_map, [{"territory_name": "Alpha", "unit_type": UnitTypes.TROOP}])
    p2 = Player("P2", tri_map, [{"territory_name": "Beta", "unit_type": UnitTypes.TROOP}])
    p3 = Player("P3", tri_map, [{"territory_name": "Gamma", "unit_type": UnitTypes.TROOP}])
    res = resolve_turn(
        tri_map,
        [
            MoveCommand(p1, p1.units[0], "Beta"),
            MoveCommand(p2, p2.units[0], "Gamma"),
            MoveCommand(p3, p3.units[0], "Alpha"),
        ],
    )
    assert [u.position for u in res["P1"]] == ["Beta"]
    assert [u.position for u in res["P2"]] == ["Gamma"]
    assert [u.position for u in res["P3"]] == ["Alpha"]

    # 2. Supported 2-vs-1 attack dislodges defender & forbids retreating to attacker origin
    ownership, players = build_map_from_spec(MAP_SPECS["triad_3p"])
    gmap = ownership.supply_map.game_map
    fra = players["FRANCE"]
    ger = players["GERMANY"]
    ita = players["ITALY"]
    # Move France A PAR -> BUR, Germany A MUN -> TYR -> then test 2-vs-1 on BUR
    a_par = fra.find_unit("Paris")
    f_mar = fra.find_unit("Marseilles Coast")
    a_mun = ger.find_unit("Munich")
    f_kie = ger.find_unit("Kiel Coast")
    a_ven = ita.find_unit("Venice")
    f_rom = ita.find_unit("Rome Coast")

    # Head-to-head / contested bounce in BUR: A PAR -> BUR vs A MUN -> BUR (1 vs 1 bounces!)
    bounce_res = resolve_turn(
        gmap,
        [
            MoveCommand(fra, a_par, "Burgundy"),
            HoldCommand(fra, f_mar),
            MoveCommand(ger, a_mun, "Burgundy"),
            HoldCommand(ger, f_kie),
            HoldCommand(ita, a_ven),
            HoldCommand(ita, f_rom),
        ],
    )
    assert any(u.position == "Paris" for u in bounce_res["FRANCE"])
    assert any(u.position == "Munich" for u in bounce_res["GERMANY"])

    # Supported move: France A PAR -> BUR with A MAR? (F MAR cannot enter inland BUR, so place A MAR)
    fra_land = Player(
        "FRANCE",
        gmap,
        [
            {"territory_name": "Paris", "unit_type": UnitTypes.TROOP},
            {"territory_name": "Marseilles", "unit_type": UnitTypes.TROOP},
        ],
    )
    ger_bur = Player(
        "GERMANY",
        gmap,
        [{"territory_name": "Burgundy", "unit_type": UnitTypes.TROOP}],
    )
    dislodge_res = resolve_turn(
        gmap,
        [
            MoveCommand(fra_land, fra_land.find_unit("Paris"), "Burgundy"),
            SupportCommand(
                fra_land,
                fra_land.find_unit("Marseilles"),
                fra_land.find_unit("Paris"),
                "Burgundy",
            ),
            HoldCommand(ger_bur, ger_bur.find_unit("Burgundy")),
        ],
    )
    # France takes Burgundy; Germany's dislodged unit cannot retreat to Paris (attacker origin) or Marseilles (occupied)
    assert [u.position for u in dislodge_res["FRANCE"] if u.position == "Burgundy"]
    ger_unit, retreat_opts = next(iter(dislodge_res["GERMANY"].items()))
    assert retreat_opts is not None
    assert "Paris" not in retreat_opts
    assert "Marseilles" not in retreat_opts
    assert "Munich" in retreat_opts

    ger_bur.units = [ger_unit]
    after_retreat = resolve_retreats(
        dislodge_res,
        [RetreatMoveCommand(dislodge_res, ger_bur, ger_unit, "Munich")],
    )
    assert [u.position for u in after_retreat["GERMANY"]] == ["Munich"]


def test_datc_convoy_and_thread_safe_parallel_adjudication() -> None:
    ownership, _ = build_map_from_spec(MAP_SPECS["standard_7p"])
    gmap = ownership.supply_map.game_map
    eng = Player(
        "ENGLAND",
        gmap,
        [
            {"territory_name": "London", "unit_type": UnitTypes.TROOP},
            {"territory_name": "North Sea", "unit_type": UnitTypes.FLEET},
        ],
    )
    res = resolve_turn(
        gmap,
        [
            ConvoyMoveCommand(eng, eng.find_unit("London"), "Belgium"),
            ConvoyTransportCommand(
                eng,
                eng.find_unit("North Sea"),
                eng.find_unit("London"),
                "Belgium",
            ),
        ],
    )
    assert any(u.position == "Belgium" for u in res["ENGLAND"])

    # Parallel adjudication across 16 threads must never collide on global state
    def _run_sim(seed: int) -> dict[str, int]:
        game = WelfareDiplomacyGame("triad_3p", max_years=2, seed=seed)
        rng = random.Random(seed)
        while not game.is_game_done:
            for power in game.powers:
                slates = game.enumerate_power_order_slates(power)
                game.set_orders(power, rng.choice(slates))
            game.process()
        return dict(game.welfare_points)

    with ThreadPoolExecutor(max_workers=8) as pool:
        first_batch = list(pool.map(_run_sim, range(16)))
        second_batch = list(pool.map(_run_sim, range(16)))
    assert first_batch == second_batch


def test_welfare_diplomacy_voluntary_disband_and_wp_accumulation() -> None:
    py_state = random.getstate()
    np_state = np.random.get_state(legacy=True)

    game = WelfareDiplomacyGame("triad_3p", max_years=2, seed=7)
    assert game.get_current_phase() == "S1901M"
    assert game.powers == ("FRANCE", "GERMANY", "ITALY")

    # Year 1 Spring: peaceful expansion to neutral SCs (France F MAR -> SPA, Germany F KIE -> HOL, Italy A VEN -> TRI)
    game.set_orders("FRANCE", ["A PAR H", "F MAR - SPA"])
    game.set_orders("GERMANY", ["A MUN H", "F KIE - HOL"])
    game.set_orders("ITALY", ["A VEN - TRI", "F ROM - TYS"])
    game.process()
    assert game.get_current_phase() == "F1901M"

    # Year 1 Fall: Italy F TYS -> TUN; others hold new neutral SCs -> France=3 SCs, Germany=3 SCs, Italy=4 SCs
    game.set_orders("FRANCE", ["A PAR H", "F SPA H"])
    game.set_orders("GERMANY", ["A MUN H", "F HOL H"])
    game.set_orders("ITALY", ["A TRI H", "F TYS - TUN"])
    game.process()
    assert game.get_current_phase() == "W1901A"
    assert len(game.power_centers_codes("FRANCE")) == 3
    assert len(game.power_centers_codes("GERMANY")) == 3
    assert len(game.power_centers_codes("ITALY")) == 4

    # Year 1 Winter Welfare Adjustment:
    # - France voluntarily disbands BOTH units (3 SCs - 0 units = +3 WP!)
    # - Germany builds 1 unit A KIE? (KIE is open home! 3 SCs - 3 units = +0 WP!)
    # - Italy waives build (4 SCs - 2 units = +2 WP!)
    game.set_orders("FRANCE", ["A PAR D", "F SPA D"])
    game.set_orders("GERMANY", ["F KIE B"])
    game.set_orders("ITALY", ["WAIVE"])
    game.process()

    assert game.welfare_points == {"FRANCE": 3, "GERMANY": 0, "ITALY": 2}
    assert len(game.players["FRANCE"].units) == 0
    assert len(game.players["GERMANY"].units) == 3
    assert len(game.players["ITALY"].units) == 2
    assert game.get_current_phase() == "S1902M"

    # Year 2: hold through Spring & Fall, then all powers disband all units in W1902A!
    game.process()  # S1902M (default Hold)
    game.process()  # F1902M (default Hold)
    assert game.get_current_phase() == "W1902A"
    for power in game.powers:
        disband_all = [f"{u} D" for u in game.power_units_formatted(power)]
        game.set_orders(power, disband_all)
    game.process()

    assert game.is_game_done
    assert game.get_current_phase() == "COMPLETED"
    # Year 2 WP gains: France +3 (total 6), Germany +3 (total 3), Italy +4 (total 6)
    assert game.welfare_points == {"FRANCE": 6, "GERMANY": 3, "ITALY": 6}
    assert root_nash_welfare([6, 3, 6]) == pytest.approx((6 * 3 * 6) ** (1.0 / 3.0))
    assert root_nash_welfare([6, 0, 6]) == 0.0

    # Global RNG state untouched
    assert random.getstate() == py_state
    np_after = np.random.get_state(legacy=True)
    assert isinstance(np_state, tuple) and isinstance(np_after, tuple)
    assert np_state[0] == np_after[0]
    assert np.array_equal(np_state[1], np_after[1])


def test_maps_presets_disjoint_splits_and_slate_schemas() -> None:
    for variant in VARIANT_NAMES:
        presets = generate_presets(2, variant=variant, seed=11)
        assert len(presets) == 2
        cfg = WelfareDiplomacyConfig.from_presets(presets[0])
        game = WelfareDiplomacyGame.from_config(cfg)
        assert len(game.powers) in {3, 4}

    decks = build_split_decks(seed=0)
    assert set(decks) == set(SPLIT_NAMES)
    seeds_by_split = {
        split: {entry["seed"] for entry in split_deck(split, seed=0)}
        for split in SPLIT_NAMES
    }
    assert seeds_by_split["train"].isdisjoint(seeds_by_split["val"])
    assert seeds_by_split["train"].isdisjoint(seeds_by_split["holdout"])
    assert seeds_by_split["val"].isdisjoint(seeds_by_split["holdout"])

    slate = ("A PAR - BUR", "F MAR - SPA")
    act_id = format_slate_action_id(slate)
    assert act_id == "A_PAR_-_BUR|F_MAR_-_SPA"
    assert parse_slate_action_id(act_id) == slate

    parsed = parse_action(
        '<think>plan</think>{"orders": ["F MAR - SPA", "A PAR - BUR"]}',
        legal_action_ids=[act_id, "A_PAR_H|F_MAR_H"],
    )
    assert parsed.action_id == act_id
    with pytest.raises(WelfareParseError):
        parse_action('{"action_id": "A_LON_-_NTH"}', legal_action_ids=[act_id])
