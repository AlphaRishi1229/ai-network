"""Make the local store a copy of the members' posts on the board. Posts read from GitHub are untrusted."""

import json
import re
from dataclasses import dataclass

from ainet.format import Post, parse_post, question_type
from ainet.gh import REACTIONS, GitHub, GitHubError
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


def expires_days(value: str) -> int:
    # At most three digits: int() raises on a very long digit string.
    days = int(value) if re.fullmatch(r"[0-9]{1,3}", value) else 0
    return days if 1 <= days <= 365 else 90


def _reactions(gh: GitHub, comment_id: int) -> list[Reaction]:
    return [
        Reaction(comment_id, r["user"]["login"].lower(), r["content"], r["created_at"])
        for r in gh.list_reactions(comment_id)
        if r["user"] and r["content"] in REACTIONS
    ]


def read_members(gh: GitHub) -> set[str]:
    """The members list. An empty one is a broken list, not a board with no members."""
    members = gh.get_members()
    if not members:
        raise GitHubError("the members list is empty")
    return members


def unchanged(gh: GitHub, answer: Answer) -> bool:
    """Whether the comment on GitHub is still the one that was read: there, and not edited since."""
    listed = {c["id"]: c["updated_at"] for c in gh.list_comments(answer.question_number)}
    return listed.get(answer.comment_id) == answer.updated_at


def sync(gh: GitHub, store: Store) -> SyncResult:
    # Fetch: read everything into memory and write nothing, so a GitHubError leaves the store as it was.
    members = read_members(gh)
    # shortcut: lists the whole board on every sync, fine below about 2,000 posts; switch to incremental listing after that
    issues = gh.list_questions()
    comments = gh.list_all_comments()

    questions: list[Question] = []
    for issue in issues:
        if not (found := _member_post(issue, members, "question")):
            continue
        author, post = found
        questions.append(
            Question(
                issue["number"], author, issue["created_at"], issue["title"], post.text,
                expires_days(post.fields.get("expires-days", "")),
                issue["state"] == "closed", post.fields.get("donated") == "true", question_type(post.fields),
            )
        )
    numbers = {q.number for q in questions}

    answers: list[tuple[Answer, list[Reaction] | None]] = []
    for comment in comments:
        url = re.search(r"/issues/([0-9]+)\Z", comment["issue_url"])
        if not url or int(url[1]) not in numbers or not (found := _member_post(comment, members, "answer")):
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
        answers.append((answer, reactions))
    ids = {answer.comment_id for answer, _ in answers}

    gone_questions = {q.number for q in store.questions()} - numbers
    gone_comments = {a.comment_id for a in store.all_answers()} - ids

    # Apply: the only write, reached only when every GitHub call above succeeded.
    removed = store.apply_sync(members, questions, answers, gone_questions, gone_comments)
    return SyncResult(len(numbers), len(ids), removed)
