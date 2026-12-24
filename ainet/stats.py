"""The experiment's counters, read from the local copy of the board and this machine's asks log."""

import json
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from statistics import median

from ainet.format import QUESTION_TYPES
from ainet.rank import agreement, counted, question_worked, scores
from ainet.store import Answer, Reaction, Store

_WEEK = timedelta(days=7)


@dataclass
class Stats:
    """Rates are (n, d) pairs; d may be 0. An answer someone judged has a counted "+1" or "-1"."""

    your_hits: tuple[int, int]
    your_matches: tuple[int, int]  # as `your_hits`, but a match with no answer yet counts too
    posted: int
    declined: int
    failed: int
    questions_worked: tuple[int, int]
    by_type: dict[str, tuple[int, tuple[int, int]]]  # type -> (pool questions, its share of `questions_worked`)
    judged_of_answered: tuple[int, int]
    pool_answers_worked: tuple[int, int]  # of the pool answers someone judged
    # A donated answer is one marked donated by its question's author, whether or not the question is donated.
    donated_answers_worked: tuple[int, int]  # of the donated answers someone judged
    agreement: tuple[int, int]
    median_minutes: float | None
    unanswered_pool: int
    volunteers_7d: int
    donors: int
    donated_questions: int  # those holding their author's donated answer
    weekly: list[tuple[str, int, int]]  # (first day, pool questions, askers), most recent first
    credit: dict[str, int]  # highest first


def _log_entries(path: Path) -> list[dict]:
    """The well-formed lines of the asks log."""
    try:
        lines = path.read_bytes().splitlines()
    except OSError:
        return []
    entries = []
    for line in lines:
        try:
            entry = json.loads(line)
        except ValueError:  # not JSON, or not text
            continue
        if not isinstance(entry, dict) or entry.get("outcome") not in ("matched", "posted", "declined", "failed"):
            continue
        if entry["outcome"] == "matched" and not isinstance(entry.get("answered"), bool):
            continue
        entries.append(entry)
    return entries


def _verdicts(answers: list[Answer], reactions: list[Reaction], members: set[str]) -> list[tuple[Answer, bool]]:
    """(answer, whether it worked) for each of one question's answers that someone judged."""
    kept = counted(answers, reactions, members)
    judged = {r.comment_id for r in kept if r.content != "rocket"}
    return [(a, scores(a, kept)[0] > 0) for a in answers if a.comment_id in judged]


def compute_stats(store: Store, asks_log: Path, members: set[str], now: str) -> Stats:
    at = datetime.fromisoformat(now)

    def age(created_at: str) -> timedelta:
        # GitHub's clock can be ahead of this machine's; such a post is a new one, not one outside every week.
        return max(at - datetime.fromisoformat(created_at), timedelta())

    answers, reactions, question_of = defaultdict(list), defaultdict(list), {}
    for a in store.all_answers():
        answers[a.question_number].append(a)
        question_of[a.comment_id] = a.question_number
    for r in store.all_reactions():
        reactions[question_of.get(r.comment_id)].append(r)

    worked, agreed, minutes = [], [], []
    pool_verdicts, donated_verdicts = [], []  # whether each judged answer worked
    answered = unanswered = donations = 0
    volunteers, donors, credit = set(), set(), Counter()
    weeks = [[] for _ in range(4)]  # the askers of each week's pool questions
    kinds = defaultdict(list)  # type -> `question_worked` of each of its pool questions

    for q in store.questions():
        here, got = answers[q.number], reactions[q.number]

        # Marked donated by anyone but the asker counts nowhere.
        own = [a for a in here if a.donated and a.author == q.author]
        donors.update(a.author for a in own)
        for a, useful in _verdicts(own, got, members):
            donated_verdicts.append(useful)
            if useful:
                credit[a.author] += 1
        if q.donated:
            donations += bool(own)
            continue

        week = age(q.created_at) // _WEEK
        if week < len(weeks):
            weeks[week].append(q.author)
        pool = [a for a in here if not a.donated]
        verdict = question_worked(pool, got, members)  # None also when nobody has answered
        kinds[q.qtype].append(verdict)
        if not pool:
            unanswered += 1
            continue
        answered += 1
        first = min(datetime.fromisoformat(a.created_at) for a in pool)
        minutes.append(max((first - datetime.fromisoformat(q.created_at)).total_seconds() / 60, 0))
        volunteers.update(a.author for a in pool if age(a.created_at) < _WEEK)
        first_three = sorted(here, key=lambda a: (a.created_at, a.comment_id))[:3]
        # Models vote at three answers, so an asker's answer added later was not on the ballot.
        agreed.append(agreement(pool + [a for a in own if a in first_three], got, members))
        worked.append(verdict)
        pool_verdicts += [useful for _, useful in _verdicts(pool, got, members)]

    log = _log_entries(asks_log)
    outcomes = Counter(entry["outcome"] for entry in log)
    # Choosing your own question says nothing about repeats; a search given up on or failed did not end.
    searches = [e for e in log if e["outcome"] in ("matched", "posted") and e.get("own") is not True]
    judged = [w for w in worked if w is not None]
    told = [x for x in agreed if x is not None]
    by_type = {
        kind: (len(said), (sum(w is True for w in said), sum(w is not None for w in said)))
        for kind in QUESTION_TYPES if (said := kinds.get(kind))
    }
    return Stats(
        your_hits=(sum(e["outcome"] == "matched" and e["answered"] for e in searches), len(searches)),
        your_matches=(sum(e["outcome"] == "matched" for e in searches), len(searches)),
        posted=outcomes["posted"],
        declined=outcomes["declined"],
        failed=outcomes["failed"],
        questions_worked=(sum(judged), len(judged)),
        by_type=by_type,
        judged_of_answered=(len(judged), answered),
        pool_answers_worked=(sum(pool_verdicts), len(pool_verdicts)),
        donated_answers_worked=(sum(donated_verdicts), len(donated_verdicts)),
        agreement=(sum(told), len(told)),
        median_minutes=median(minutes) if minutes else None,
        unanswered_pool=unanswered,
        volunteers_7d=len(volunteers),
        donors=len(donors),
        donated_questions=donations,
        weekly=[((at - _WEEK * (i + 1)).date().isoformat(), len(w), len(set(w))) for i, w in enumerate(weeks)],
        credit=dict(sorted(credit.items(), key=lambda item: (-item[1], item[0]))),
    )
