"""Make the local store a copy of the members' posts on the board. Posts read from GitHub are untrusted."""

import json
import re
from dataclasses import dataclass

from ainet.format import Post, parse_post
from ainet.gh import REACTIONS, GitHub
from ainet.store import Answer, Question, Reaction, Store


@dataclass
class SyncResult:
    questions: int
    answers: int
    removed: tuple[int, int]


def _member_post(item: dict, members: set[str], kind: str) -> tuple[str, Post] | None:
    """The author and parsed body of an issue or comment, if a member wrote a post of this kind."""
    login = item["user"]["login"].lower() if item["user"] else None
    post = parse_post(item["body"])
    if login not in members or post is None or post.kind != kind:
        return None
    return login, post


def _expires_days(value: str) -> int:
    # At most three digits: int() raises on a very long digit string.
    days = int(value) if re.fullmatch(r"[0-9]{1,3}", value) else 0
    return days if 1 <= days <= 365 else 90


def _reactions(gh: GitHub, comment_id: int) -> list[Reaction]:
    return [
        Reaction(comment_id, r["user"]["login"].lower(), r["content"], r["created_at"])
        for r in gh.list_reactions(comment_id)
        if r["user"] and r["content"] in REACTIONS
    ]


def sync(gh: GitHub, store: Store, now: str) -> SyncResult:
    members = gh.get_members()
    store.set_meta("members", "\n".join(sorted(members)))
    # shortcut: lists the whole board on every sync, fine below about 2,000 posts; switch to incremental listing after that
    issues = gh.list_questions()
    comments = gh.list_all_comments()

    questions, answers = set(), set()
    for issue in issues:
        if not (found := _member_post(issue, members, "question")):
            continue
        author, post = found
        number = issue["number"]
        store.upsert_question(
            Question(
                number, author, issue["created_at"], issue["title"], post.text,
                _expires_days(post.fields.get("expires-days", "")),
                issue["state"] == "closed", post.fields.get("donated") == "true",
            )
        )
        questions.add(number)

    for comment in comments:
        url = re.search(r"/issues/([0-9]+)\Z", comment["issue_url"])
        if not url or int(url[1]) not in questions or not (found := _member_post(comment, members, "answer")):
            continue
        author, post = found
        comment_id = comment["id"]
        counts = {content: (comment.get("reactions") or {}).get(content, 0) for content in REACTIONS}
        answer = Answer(
            comment_id, int(url[1]), author, comment["created_at"], comment["updated_at"], post.text,
            post.fields.get("model", ""), post.fields.get("sources", "none"),
            post.fields.get("donated") == "true", json.dumps(counts, sort_keys=True),
        )
        stored = store.answer(comment_id)
        # shortcut: a reaction removed and another added between two syncs leaves the counts equal and is not noticed; add a periodic full refresh if verdicts are ever disputed
        if not any(counts.values()):
            reactions = []
        elif stored and stored.reaction_sig == answer.reaction_sig:
            reactions = None  # unchanged: keep what is stored
        else:
            reactions = _reactions(gh, comment_id)
        store.save_answer(answer, reactions)
        answers.add(comment_id)

    # Reached only when every GitHub call above succeeded.
    removed = store.delete_missing(
        {q.number for q in store.questions()} - questions,
        {a.comment_id for a in store.all_answers()} - answers,
    )
    return SyncResult(len(questions), len(answers), removed)
