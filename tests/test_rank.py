from ainet.rank import agreement, counted, question_worked, rank, scores
from ainet.store import Answer, Reaction

MEMBERS = {"ann", "bob", "cat", "dan", "eve"}


def ans(comment_id, author, created_at="2026-12-20T01:00:00Z", updated_at=None):
    return Answer(comment_id, 1, author, created_at, updated_at or created_at, "a", "m", "none", False, "{}")


def R(comment_id, user, content, created_at="2026-12-21T00:00:00Z"):
    return Reaction(comment_id, user, content, created_at)


def test_human_verdict_outranks_votes():
    a, b = ans(1, "ann"), ans(2, "bob")
    rx = [R(1, "cat", "rocket"), R(1, "dan", "rocket"), R(1, "eve", "-1"), R(2, "eve", "+1")]
    assert [x.comment_id for x in rank([a, b], rx, MEMBERS)] == [2, 1]


def test_a_single_thumbs_down_demotes():
    a, b = ans(1, "ann", "2026-12-20T01:00:00Z"), ans(2, "bob", "2026-12-20T02:00:00Z")
    assert [x.comment_id for x in rank([a, b], [R(1, "cat", "-1")], MEMBERS)] == [2, 1]


def test_self_reaction_and_outsiders_are_ignored():
    a, b = ans(1, "ann"), ans(2, "bob")
    rx = [R(1, "ann", "+1"), R(1, "stranger", "+1"), R(2, "cat", "rocket")]
    assert [x.comment_id for x in rank([a, b], rx, MEMBERS)] == [2, 1]


def test_approval_given_before_an_edit_does_not_count():
    a = ans(1, "ann", updated_at="2026-12-22T00:00:00Z")
    assert counted([a], [R(1, "cat", "+1", "2026-12-21T00:00:00Z")], MEMBERS) == []
    assert len(counted([a], [R(1, "cat", "+1", "2026-12-22T00:00:00Z")], MEMBERS)) == 1


def test_one_rocket_per_member_per_question():
    a, b = ans(1, "ann"), ans(2, "bob")
    rx = [R(2, "cat", "rocket", "2026-12-21T02:00:00Z"), R(1, "cat", "rocket", "2026-12-21T01:00:00Z")]
    assert [(r.comment_id, r.content) for r in counted([a, b], rx, MEMBERS)] == [(1, "rocket")]


def test_a_rocket_that_does_not_count_does_not_use_up_the_members_vote():
    a, b = ans(1, "cat", updated_at="2026-12-21T12:00:00Z"), ans(2, "bob")
    later = R(2, "cat", "rocket", "2026-12-22T00:00:00Z")
    own = R(1, "cat", "rocket", "2026-12-21T13:00:00Z")
    unknown = R(99, "cat", "rocket", "2026-12-20T00:00:00Z")
    assert counted([a, b], [own, unknown, later], MEMBERS) == [later]
    stale = R(1, "dan", "rocket", "2026-12-21T00:00:00Z")
    kept = R(2, "dan", "rocket", "2026-12-22T00:00:00Z")
    assert counted([a, b], [stale, kept], MEMBERS) == [kept]


def test_a_changed_verdict_replaces_the_earlier_one():
    a = ans(1, "ann")
    rx = [R(1, "cat", "+1", "2026-12-21T01:00:00Z"), R(1, "cat", "-1", "2026-12-21T02:00:00Z")]
    assert [(r.user, r.content) for r in counted([a], rx, MEMBERS)] == [("cat", "-1")]
    assert [(r.user, r.content) for r in counted([a], rx[::-1], MEMBERS)] == [("cat", "-1")]


def test_verdicts_and_votes_are_counted_per_member_and_answer():
    a, b = ans(1, "ann"), ans(2, "bob")
    rx = [R(1, "cat", "+1"), R(2, "cat", "-1"), R(1, "cat", "rocket"), R(1, "dan", "rocket"), R(1, "dan", "+1")]
    before = list(rx)
    got = counted([a, b], rx, MEMBERS)
    assert sorted(got, key=repr) == sorted(before, key=repr)
    assert scores(a, got) == (2, 2) and scores(b, got) == (-1, 0)
    assert rx == before


def test_human_score_subtracts_thumbs_down():
    a, b = ans(1, "ann"), ans(2, "bob")
    rx = [R(1, "cat", "+1"), R(1, "dan", "+1"), R(1, "eve", "-1"), R(1, "bob", "-1"), R(2, "cat", "+1")]
    assert [x.comment_id for x in rank([a, b], rx, MEMBERS)] == [2, 1]


def test_ties_go_to_the_earlier_answer():
    later, earlier = ans(1, "bob", "2026-12-20T02:00:00Z"), ans(2, "ann", "2026-12-20T01:00:00Z")
    given = [later, earlier]
    assert [x.comment_id for x in rank(given, [], MEMBERS)] == [2, 1]
    assert given == [later, earlier]


def test_question_worked():
    a, b = ans(1, "ann"), ans(2, "bob")
    assert question_worked([a, b], [R(1, "cat", "rocket")], MEMBERS) is None
    assert question_worked([a, b], [R(1, "cat", "-1")], MEMBERS) is False
    assert question_worked([a, b], [R(1, "cat", "-1"), R(2, "cat", "+1")], MEMBERS) is True
    assert question_worked([a, b], [R(1, "cat", "+1"), R(1, "dan", "-1")], MEMBERS) is False
    assert question_worked([a, b], [R(1, "ann", "+1")], MEMBERS) is None


def test_agreement_rules():
    a, b = ans(1, "ann"), ans(2, "bob")
    assert agreement([a, b], [R(1, "cat", "rocket")], MEMBERS) is None
    assert agreement([a, b], [R(1, "cat", "rocket"), R(2, "dan", "rocket"), R(1, "eve", "+1")], MEMBERS) is None
    assert agreement([a, b], [R(1, "cat", "rocket"), R(1, "eve", "-1")], MEMBERS) is None
    assert agreement([a, b], [R(1, "cat", "rocket"), R(1, "eve", "+1")], MEMBERS) is True
    assert agreement([a, b], [R(1, "cat", "rocket"), R(2, "eve", "+1")], MEMBERS) is False
    assert agreement([a], [R(1, "cat", "+1")], MEMBERS) is None
    assert agreement([a, b], [R(1, "cat", "rocket"), R(1, "ann", "+1")], MEMBERS) is None


def test_agreement_takes_the_most_voted_answer_among_tied_human_scores():
    a, b = ans(1, "ann"), ans(2, "bob")
    rx = [R(1, "cat", "rocket"), R(2, "dan", "rocket"), R(2, "eve", "rocket"), R(1, "dan", "+1"), R(2, "cat", "+1")]
    assert agreement([a, b], rx, MEMBERS) is True
    assert agreement([a, b], [R(1, "eve", "+1")], MEMBERS) is None
    assert agreement([], [], MEMBERS) is None


def test_model_votes_outrank_age():
    a, b = ans(1, "ann", "2026-12-20T01:00:00Z"), ans(2, "bob", "2026-12-20T02:00:00Z")
    assert [x.comment_id for x in rank([a, b], [R(2, "cat", "rocket")], MEMBERS)] == [2, 1]
