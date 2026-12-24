"""The experiment's counters, read from the local copy of the board and this machine's asks log."""

import json
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from statistics import median

from ainet.rank import agreement, counted, question_worked, scores
from ainet.store import Store

_WEEK = timedelta(days=7)


@dataclass
class Stats:
    """Rates are (n, d) pairs; d may be 0."""

    your_hits: tuple[int, int]
    posted: int
    declined: int
    failed: int
    questions_worked: tuple[int, int]
    judged_of_answered: tuple[int, int]
    pool_answers_worked: tuple[int, int]
    donated_answers_worked: tuple[int, int]
    agreement: tuple[int, int]
    median_minutes: float | None
    unanswered_pool: int
    volunteers_7d: int
    donors: int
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
    pool_answers_worked = pool_answers_judged = answered = unanswered = 0
    donated_worked = donated_judged = 0
    volunteers, donors, credit = set(), set(), Counter()
    weeks = [[] for _ in range(4)]  # the askers of each week's pool questions

    for q in store.questions():
        here, got = answers[q.number], reactions[q.number]

        if q.donated:
            # A donated answer is one on its author's own donated question; any other marked donated counts nowhere.
            own = [a for a in here if a.donated and a.author == q.author]
            kept = counted(own, got, members)
            for a in own:
                donors.add(a.author)
                donated_judged += any(r.comment_id == a.comment_id and r.content != "rocket" for r in kept)
                if scores(a, kept)[0] > 0:
                    donated_worked += 1
                    credit[a.author] += 1
            continue

        week = age(q.created_at) // _WEEK
        if week < len(weeks):
            weeks[week].append(q.author)
        pool = [a for a in here if not a.donated]
        if not pool:
            unanswered += 1
            continue
        answered += 1
        first = min(datetime.fromisoformat(a.created_at) for a in pool)
        minutes.append((first - datetime.fromisoformat(q.created_at)).total_seconds() / 60)
        volunteers.update(a.author for a in pool if age(a.created_at) < _WEEK)
        agreed.append(agreement(pool, got, members))
        worked.append(question_worked(pool, got, members))
        if worked[-1] is not None:
            kept = counted(pool, got, members)
            pool_answers_judged += len(pool)
            pool_answers_worked += sum(scores(a, kept)[0] > 0 for a in pool)

    log = _log_entries(asks_log)
    outcomes = Counter(entry["outcome"] for entry in log)
    judged = [w for w in worked if w is not None]
    told = [x for x in agreed if x is not None]
    return Stats(
        your_hits=(sum(e["outcome"] == "matched" and e["answered"] for e in log), len(log)),
        posted=outcomes["posted"],
        declined=outcomes["declined"],
        failed=outcomes["failed"],
        questions_worked=(sum(judged), len(judged)),
        judged_of_answered=(len(judged), answered),
        pool_answers_worked=(pool_answers_worked, pool_answers_judged),
        donated_answers_worked=(donated_worked, donated_judged),
        agreement=(sum(told), len(told)),
        median_minutes=median(minutes) if minutes else None,
        unanswered_pool=unanswered,
        volunteers_7d=len(volunteers),
        donors=len(donors),
        weekly=[((at - _WEEK * (i + 1)).date().isoformat(), len(w), len(set(w))) for i, w in enumerate(weeks)],
        credit=dict(sorted(credit.items(), key=lambda item: (-item[1], item[0]))),
    )
