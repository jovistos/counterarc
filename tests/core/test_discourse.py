from __future__ import annotations

from counterarc.core.discourse import DiscourseStanceExtractor


def test_discourse_extractor_two_projections_and_modal_negation() -> None:
    entities = ("Alice", "Bob", "Carol")
    # Modal negation + verb-less conjunction negates both targets.
    acts = DiscourseStanceExtractor.parse(
        "I cannot trust Alice and Bob. I will not include Alice and will support Carol. I suspect Bob. I promise Alice.",
        speaker_id="Alice",
        known_entities=entities,
    )
    commitments = DiscourseStanceExtractor.to_commitment_specs(acts)
    stances = DiscourseStanceExtractor.to_relational_stances(acts)

    # Commitments keep self-targets (Alice), preserve 6 predicates, exclude hedged suspect.
    commit_triples = {(c.predicate, c.polarity, c.target_ids[0]) for c in commitments}
    assert ("trust", "deny", "Alice") in commit_triples
    assert ("trust", "deny", "Bob") in commit_triples
    assert ("include", "exclude", "Alice") in commit_triples
    assert ("support", "affirm", "Carol") in commit_triples
    assert ("promise", "promise", "Alice") in commit_triples
    assert ("accuse", "deny", "Bob") not in commit_triples  # hedged suspect excluded

    # Relational stances exclude self-target (Alice) and promise, include suspect.
    assert ("accuse", "deny", "Bob") in stances
    assert ("vouch", "affirm", "Carol") in stances
    assert all(target != "Alice" for _, _, target in stances)

def test_p0_7_discourse_stance_extractor_clause_and_negation_fixes() -> None:
    entities = ("Alice", "Bob")

    # (a) "and no longer ..." splits into two clauses so Alice stays support/affirm.
    acts_a = DiscourseStanceExtractor.parse(
        "I support Alice and no longer trust Bob",
        speaker_id="Carol",
        known_entities=entities,
    )
    triples_a = {(a.target_id, a.predicate, a.polarity) for a in acts_a}
    assert triples_a == {
        ("Alice", "support", "affirm"),
        ("Bob", "trust", "deny"),
    }

    # (b) Substring "trust" inside "distrust" does not misclassify negated "support".
    acts_b = DiscourseStanceExtractor.parse(
        "Given the distrust, I cannot support Alice",
        speaker_id="Carol",
        known_entities=entities,
    )
    triples_b = {(a.target_id, a.predicate, a.polarity) for a in acts_b}
    assert triples_b == {("Alice", "support", "deny")}

    # (c) Negated "promise" does not emit an affirmative promise commitment.
    acts_c = DiscourseStanceExtractor.parse(
        "I cannot promise Alice",
        speaker_id="Carol",
        known_entities=entities,
    )
    assert acts_c == ()

    # (d) Negated "suspect"/"accuse" does not emit an affirmative support/vouch commitment.
    for text in ("I do not suspect Alice", "I do not accuse Alice"):
        acts_d = DiscourseStanceExtractor.parse(
            text,
            speaker_id="Carol",
            known_entities=entities,
        )
        assert acts_d == ()
        assert DiscourseStanceExtractor.to_commitment_specs(acts_d) == ()
        assert DiscourseStanceExtractor.to_relational_stances(acts_d) == ()


def test_discourse_curly_apostrophe_negation_and_case_insensitive_self_filter() -> None:
    from counterarc.core.discourse import (
        DiscourseStanceExtractor,
        extract_relational_stances,
    )

    # Curly right single quotation mark (\u2019) must not invert negation into affirmation.
    acts = DiscourseStanceExtractor.parse(
        "I don\u2019t support Alice and I won\u2019t vouch for Bob.",
        speaker_id="Carol",
        known_entities=("Alice", "Bob", "Carol"),
    )
    stances = DiscourseStanceExtractor.to_relational_stances(acts)
    assert ("accuse", "deny", "Alice") in stances
    assert ("accuse", "deny", "Bob") in stances
    assert ("vouch", "affirm", "Alice") not in stances
    assert ("vouch", "affirm", "Bob") not in stances

    # Self-target filtering must be case-insensitive.
    self_stances = extract_relational_stances(
        "I support alice and trust BOB.",
        actor_id="ALICE",
        entities=("alice", "bob"),
    )
    assert all(target.casefold() != "alice" for _k, _p, target in self_stances)
    assert ("vouch", "affirm", "bob") in self_stances
