import json

import pytest

from ainet.format import render_answer
from ainet.stats import compute_stats
from ainet.store import Reaction
from conftest import NOW, add_a, add_q

MEMBERS = {"ann", "bob", "cat", "dan", "eve"}


def write_log(tmp_path, *lines):
    log = tmp_path / "asks.jsonl"
    log.write_bytes(b"".join((x if isinstance(x, bytes) else json.dumps(x).encode()) + b"\n" for x in lines))
    return log


def entry(outcome, answered=None):
    return {"ts": NOW, "outcome": outcome, "question": None, "answered": answered, "top_similarity": None}


def stats(store, tmp_path, now=NOW):
    return compute_stats(store, tmp_path / "none.jsonl", MEMBERS, now=now)


def test_stats_figures(store, tmp_path):
    add_q(store, 1)
    add_a(store, 101, 1, reactions=[("ann", "+1"), ("cat", "rocket")])
    add_a(store, 102, 1, author="cat", created_at="2026-12-20T02:00:00Z")
    add_q(store, 2)
    add_a(store, 201, 2, created_at="2026-12-20T00:20:00Z")
    add_q(store, 3)
    add_q(store, 4, donated=True)
    add_a(store, 401, 4, author="ann", donated=True, reactions=[("bob", "+1")])
    add_q(store, 5, author="dan", donated=True)
    add_a(store, 501, 5, author="dan", donated=True)
    log = write_log(
        tmp_path, entry("matched", True), entry("matched", False), entry("posted"), entry("declined"), b"{not json"
    )
    s = compute_stats(store, log, MEMBERS, now=NOW)
    assert (s.your_hits, s.posted, s.declined, s.failed) == ((1, 3), 1, 1, 0)
    assert (s.questions_worked, s.judged_of_answered, s.pool_answers_worked) == ((1, 1), (1, 2), (1, 1))
    assert (s.donated_answers_worked, s.agreement, s.unanswered_pool) == ((1, 1), (1, 1), 1)
    assert (s.median_minutes, s.volunteers_7d, s.donors, s.credit) == (40, 2, 2, {"ann": 1})
    assert (s.donated_questions, s.your_matches) == (2, (2, 3))


def test_weekly_figures(store, tmp_path):
    add_q(store, 1, created_at="2026-12-23T00:00:00Z")
    add_q(store, 2, created_at="2026-12-22T00:00:00Z")
    add_q(store, 3, author="bob", created_at="2026-12-02T00:00:00Z")
    add_q(store, 4, author="cat", created_at="2026-12-23T00:00:00Z", donated=True)
    s = stats(store, tmp_path)
    assert [(q, a) for _, q, a in s.weekly] == [(2, 1), (0, 0), (0, 0), (1, 1)]
    assert [start for start, _, _ in s.weekly] == ["2026-12-17", "2026-12-10", "2026-12-03", "2026-11-26"]


def test_week_boundaries(store, tmp_path):
    add_q(store, 1, created_at=NOW)
    add_q(store, 2, created_at="2026-12-17T00:00:01Z")
    add_q(store, 3, created_at="2026-12-17T00:00:00Z")  # exactly seven days old: the week before
    add_q(store, 4, created_at="2026-11-26T00:00:00Z")  # exactly four weeks old: not shown
    add_q(store, 5, created_at="2026-12-24T00:00:05Z")  # this machine's clock is behind GitHub's
    assert [q for _, q, _ in stats(store, tmp_path).weekly] == [3, 1, 0, 0]


def test_volunteers_are_those_who_answered_in_the_last_seven_days(store, tmp_path):
    add_q(store, 1, created_at="2026-12-01T00:00:00Z")
    add_a(store, 101, 1, author="bob", created_at="2026-12-17T00:00:00Z")
    add_a(store, 102, 1, author="cat", created_at="2026-12-17T00:00:01Z")
    add_a(store, 103, 1, author="dan", created_at=NOW)
    add_a(store, 104, 1, author="dan", created_at=NOW)
    assert stats(store, tmp_path).volunteers_7d == 2


def test_an_answer_on_a_donated_question_that_is_not_donated_counts_nowhere(store, tmp_path):
    add_q(store, 1, donated=True)
    add_a(store, 101, 1, reactions=[("ann", "+1"), ("cat", "rocket")])
    s = stats(store, tmp_path)
    assert (s.questions_worked, s.judged_of_answered, s.pool_answers_worked) == ((0, 0), (0, 0), (0, 0))
    assert (s.donated_answers_worked, s.agreement, s.unanswered_pool) == ((0, 0), (0, 0), 0)
    assert (s.median_minutes, s.volunteers_7d, s.donors, s.credit) == (None, 0, 0, {})


def test_a_non_donated_answer_by_the_asker_on_their_own_donation_changes_no_figure(store, tmp_path):
    add_q(store, 1, donated=True)  # asked by ann
    before = stats(store, tmp_path)
    add_a(store, 101, 1, author="ann", reactions=[("bob", "+1"), ("cat", "rocket")])
    assert stats(store, tmp_path) == before


def test_verdicts_against_an_answer_and_the_models_favourite(store, tmp_path):
    add_q(store, 1)
    add_a(store, 101, 1, reactions=[("ann", "-1"), ("dan", "rocket")])
    add_a(store, 102, 1, author="cat", reactions=[("ann", "+1")])
    add_q(store, 2)
    add_a(store, 201, 2, reactions=[("ann", "-1")])
    s = stats(store, tmp_path)
    assert (s.questions_worked, s.pool_answers_worked, s.agreement) == ((1, 2), (1, 3), (0, 1))


def test_reactions_that_do_not_count(store, tmp_path):
    add_q(store, 1)
    add_a(store, 101, 1, reactions=[("bob", "+1"), ("stranger", "+1")])  # the author's own, and a non-member's
    add_a(store, 102, 1, author="cat", updated_at="2026-12-22T00:00:00Z", reactions=[("ann", "+1")])  # edited since
    add_q(store, 2, donated=True)
    add_a(store, 201, 2, author="ann", donated=True, reactions=[("ann", "+1")])
    s = stats(store, tmp_path)
    assert (s.questions_worked, s.judged_of_answered, s.pool_answers_worked) == ((0, 0), (0, 1), (0, 0))
    assert (s.donated_answers_worked, s.credit) == ((0, 0), {})


def test_donated_answers_are_judged_by_any_verdict_and_credit_by_a_score_above_zero(store, tmp_path):
    def donation(number, author, *reactions):
        add_q(store, number, author=author, donated=True)
        add_a(store, number * 100, number, author=author, donated=True, reactions=list(reactions))

    donation(1, "dan", ("ann", "+1"))
    donation(2, "cat", ("ann", "+1"))
    donation(3, "cat", ("ann", "+1"))
    donation(4, "bob", ("ann", "+1"))
    donation(5, "eve", ("ann", "+1"), ("bob", "-1"))  # judged, but the score is zero
    donation(6, "ann", ("bob", "rocket"))  # a model's vote is not a verdict
    s = stats(store, tmp_path)
    assert (s.donated_answers_worked, s.donors) == ((4, 5), 5)
    assert list(s.credit.items()) == [("cat", 2), ("bob", 1), ("dan", 1)]


@pytest.mark.parametrize("question", [{}, {"donated": True, "author": "dan"}])
def test_an_answer_marked_donated_by_anyone_but_the_asker_changes_no_figure(store, tmp_path, question):
    add_q(store, 1, **question)
    before = stats(store, tmp_path)
    add_a(store, 101, 1, author="eve", donated=True, reactions=[("ann", "+1"), ("cat", "rocket")])
    assert stats(store, tmp_path) == before


def test_median_uses_the_first_pool_answer_to_each_question(store, tmp_path):
    for number, minutes in ((1, (10, 50)), (2, (11,)), (3, (30,)), (4, (90,))):
        add_q(store, number)
        for i, m in enumerate(reversed(minutes)):
            add_a(store, number * 100 + i, number, created_at=f"2026-12-20T{m // 60:02}:{m % 60:02}:00Z")
    add_a(store, 900, 2, author="ann", donated=True, created_at="2026-12-20T00:01:00Z")  # not a pool answer
    assert stats(store, tmp_path).median_minutes == 20.5  # of 10, 11, 30, 90


def test_an_answer_dated_before_its_question_took_no_time(store, tmp_path):
    add_q(store, 1)
    add_a(store, 101, 1, created_at="2026-12-19T23:50:00Z")
    add_q(store, 2)
    add_a(store, 201, 2, created_at="2026-12-20T00:10:00Z")
    assert stats(store, tmp_path).median_minutes == 5  # of 0 and 10


@pytest.mark.parametrize("answered_at, shown", [("23:02:30", "3"), ("23:01:30", "2"), ("22:59:00", "0")])
def test_the_median_prints_rounded_half_up_and_never_negative(env, answered_at, shown):
    env.question(1)  # posted 2026-12-23T23:00:00Z
    env.gh.add_comment(1, 101, "bob", render_answer("a", "m", [], False), created_at=f"2026-12-23T{answered_at}Z")
    assert env.run("stats") == 0 and f"Median minutes to first answer: {shown}\n" in env.out()


def test_reactions_of_an_answer_no_longer_stored_are_ignored(store, tmp_path):
    add_q(store, 1)
    store.db.execute("INSERT INTO reactions VALUES (?,?,?,?)", (999, "ann", "+1", NOW))
    assert Reaction(999, "ann", "+1", NOW) in store.all_reactions()
    assert stats(store, tmp_path).questions_worked == (0, 0)


@pytest.mark.parametrize("lines", [None, []])
def test_a_missing_or_empty_asks_log_counts_nothing(store, tmp_path, lines):
    log = tmp_path / "none.jsonl" if lines is None else write_log(tmp_path)
    s = compute_stats(store, log, MEMBERS, now=NOW)
    assert (s.your_hits, s.posted, s.declined, s.failed) == ((0, 0), 0, 0, 0)


def test_only_well_formed_log_lines_are_counted(store, tmp_path):
    log = write_log(
        tmp_path, b"", b"nonsense", b"\xff\xfe\x00", b"[1]", b'"posted"', b"null", {"ts": NOW},
        {"outcome": "other"}, {"outcome": ["posted"]}, {"outcome": "matched"},
        {"outcome": "matched", "answered": "yes"}, entry("failed"), entry("posted"), entry("matched", True),
    )
    s = compute_stats(store, log, MEMBERS, now=NOW)
    assert (s.your_hits, s.posted, s.declined, s.failed) == ((1, 2), 1, 0, 1)


def test_stats_output(env):
    assert env.run("stats") == 0
    out = env.out()
    assert "n/a" in out and "(this machine only)" in out and "snapshot" in out
    assert "Median minutes to first answer: n/a\n" in out and "Credit: none\n" in out


def test_stats_syncs_first_and_prints_every_figure(env):
    env.question(1, answers=2)
    env.gh.add_reaction(101, "ann", "+1")
    env.gh.add_reaction(101, "cat", "rocket")
    env.question(2, author="dan", donated=True, answer_authors=["dan"])
    env.gh.add_reaction(201, "bob", "+1")
    env.question(3)
    env.cfg.asks_log.write_text(json.dumps(entry("matched", True)) + "\n" + json.dumps(entry("posted")) + "\n")
    assert env.run("stats") == 0
    assert env.out() == (
        "Your searches where you chose an existing answer: 1/2 (this machine only)\n"
        "Your searches that matched an existing question, answered or not: 1/2 (this machine only)\n"
        "posted 1, declined 0, failed 0\n"
        "Board figures are a snapshot of the posts that exist now.\n"
        "Pool questions with a working answer: 1/1\n"
        "judged 1 of 1 answered pool questions\n"
        "Pool questions by type (worked: of those someone judged):\n"
        "  other: asked 2, worked 1/1\n"
        "Pool answers marked worked (of pool answers someone judged): 1/1\n"
        "Donated answers marked worked (of donated answers someone judged): 1/1\n"
        "Model votes agreeing with people (questions where someone marked an answer as working"
        " and the models had one favourite): 1/1\n"
        "Median minutes to first answer: 1\n"
        "unanswered pool questions: 1\n"
        "Volunteers in the last 7 days: 2\n"
        "Donors: 1\n"
        "Donated questions: 1\n"
        "7 days to 2026-12-24: pool questions posted 2, distinct askers 1\n"
        "7 days to 2026-12-17: pool questions posted 0, distinct askers 0\n"
        "7 days to 2026-12-10: pool questions posted 0, distinct askers 0\n"
        "7 days to 2026-12-03: pool questions posted 0, distinct askers 0\n"
        "Credit:\n"
        "  dan: 1\n"
        f"Asks log: {env.cfg.asks_log}\n"
    )
    assert env.post.calls == [] and env.gh.created == [] and env.gh.posted_comments == []
    assert env.gh.reactions_made == []


def test_logins_are_cleaned_before_printing(env):
    env.gh.members.add("e\x1bve")
    env.question(1, author="e\x1bve", donated=True, answer_authors=["e\x1bve"])
    env.gh.add_reaction(101, "bob", "+1")
    assert env.run("stats") == 0 and "  eve: 1\n" in env.out() and "\x1b" not in env.out()


def test_the_repeat_rate_leaves_out_own_questions_and_searches_that_did_not_end(store, tmp_path):
    log = write_log(
        tmp_path, entry("matched", True) | {"own": True}, entry("matched", True) | {"own": False},
        entry("matched", True),  # written before `own` was logged
        entry("posted"), entry("declined"), entry("failed"),
    )
    s = compute_stats(store, log, MEMBERS, now=NOW)
    assert (s.your_hits, s.posted, s.declined, s.failed) == ((2, 3), 1, 1, 1)


def test_donated_questions_are_counted_apart_from_donors(store, tmp_path):
    for number in (1, 2):
        add_q(store, number, donated=True)  # both by ann
        add_a(store, number * 100, number, author="ann", donated=True)
        add_a(store, number * 100 + 1, number, author="ann", donated=True)  # two answers, one question
    add_q(store, 3, donated=True)  # the answer never arrived
    add_q(store, 4, donated=True)
    add_a(store, 400, 4, author="bob", donated=True)  # not the asker's
    add_q(store, 5)
    add_a(store, 500, 5, author="ann", donated=True)  # not a donated question
    s = stats(store, tmp_path)
    assert (s.donated_questions, s.donors) == (2, 1)


def test_a_match_counts_as_a_repeat_whether_or_not_it_was_answered(store, tmp_path):
    log = write_log(
        tmp_path, entry("matched", False), entry("matched", False), entry("matched", True),
        entry("matched", False) | {"own": True}, entry("posted"), entry("declined"), entry("failed"),
    )
    s = compute_stats(store, log, MEMBERS, now=NOW)
    assert (s.your_hits, s.your_matches) == ((1, 4), (3, 4))


def test_stats_ends_with_where_the_log_is_even_with_no_credit(env):
    assert env.run("stats") == 0
    assert env.out().endswith(f"Credit: none\nAsks log: {env.cfg.asks_log}\n")
    assert "answered or not: n/a (this machine only)\n" in env.out()


def test_the_breakdown_by_type_follows_the_overall_figure(store, tmp_path):
    add_q(store, 1, qtype="howto")
    add_a(store, 101, 1, reactions=[("ann", "+1")])
    add_q(store, 2, qtype="fix")
    add_a(store, 201, 2, reactions=[("ann", "-1")])
    add_q(store, 3, qtype="fix")
    add_a(store, 301, 3, reactions=[("ann", "+1")])
    add_q(store, 4, qtype="fix", closed=True, expires_days=1)  # closed and expired count, as in every other figure
    add_a(store, 401, 4)  # nobody judged it
    add_q(store, 5, qtype="fix")  # nobody answered it
    add_q(store, 6, qtype="gotcha")
    add_a(store, 601, 6, reactions=[("stranger", "+1")])  # a non-member's verdict is none
    add_q(store, 7, qtype="recent", donated=True)  # not a pool question
    add_a(store, 701, 7, author="ann", donated=True, reactions=[("bob", "+1")])
    s = stats(store, tmp_path)
    assert list(s.by_type.items()) == [("fix", (4, (1, 2))), ("gotcha", (1, (0, 0))), ("howto", (1, (1, 1)))]
    assert s.questions_worked == (2, 3)
    assert tuple(map(sum, zip(*(worked for _, worked in s.by_type.values())))) == s.questions_worked


def test_stats_prints_the_types_in_their_order(env):
    env.question(1, qtype="other")
    env.question(2, qtype="fix", answers=1)
    env.gh.add_reaction(201, "ann", "+1")
    assert env.run("stats") == 0
    assert (
        "Pool questions by type (worked: of those someone judged):\n"
        "  fix: asked 1, worked 1/1\n"
        "  other: asked 1, worked n/a\n"
        "Pool answers marked worked"
    ) in env.out()


def test_stats_with_no_pool_questions_says_so(env):
    assert env.run("stats") == 0 and "Pool questions by type: none\n" in env.out()


def test_the_askers_donated_answer_on_a_pool_question_counts_as_donated_not_as_pool(store, tmp_path):
    add_q(store, 1)  # asked by ann, not donated
    add_a(store, 101, 1, author="ann", donated=True, reactions=[("bob", "+1"), ("cat", "rocket")])
    s = stats(store, tmp_path)
    assert (s.donors, s.donated_answers_worked, s.credit, s.donated_questions) == (1, (1, 1), {"ann": 1}, 0)
    assert (s.questions_worked, s.judged_of_answered, s.pool_answers_worked) == ((0, 0), (0, 0), (0, 0))
    assert (s.agreement, s.unanswered_pool, s.median_minutes, s.volunteers_7d) == ((0, 0), 1, None, 0)


def test_the_models_favourite_may_be_the_askers_own_answer(store, tmp_path):
    add_q(store, 1)  # asked by ann, not donated
    add_a(store, 101, 1, reactions=[("ann", "rocket"), ("ann", "+1")])
    votes = [("cat", "rocket"), ("dan", "rocket"), ("eve", "rocket")]
    add_a(store, 102, 1, author="ann", donated=True, reactions=votes)
    assert stats(store, tmp_path).agreement == (0, 1)


def test_an_answer_the_asker_added_after_the_third_was_not_on_the_ballot(store, tmp_path):
    add_q(store, 1)  # asked by ann
    add_a(store, 101, 1, reactions=[("cat", "rocket")])
    add_a(store, 102, 1, author="cat", created_at="2026-12-20T02:00:00Z")
    add_a(store, 103, 1, author="dan", created_at="2026-12-20T03:00:00Z")
    add_a(store, 104, 1, author="ann", donated=True, created_at="2026-12-20T04:00:00Z", reactions=[("eve", "+1")])
    assert stats(store, tmp_path).agreement == (0, 0)
