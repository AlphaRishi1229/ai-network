"""Which reactions count, and how they order a question's answers. No I/O."""

from ainet.store import Answer, Reaction


def counted(answers: list[Answer], reactions: list[Reaction], members: set[str]) -> list[Reaction]:
    """The reactions that count, given one question's answers."""
    by_id = {a.comment_id: a for a in answers}
    kept = {}
    for r in sorted(reactions, key=lambda r: r.created_at):
        a = by_id.get(r.comment_id)
        if not a or r.user not in members or r.user == a.author or r.created_at < a.updated_at:
            continue
        if r.content == "rocket":
            kept.setdefault(r.user, r)  # one vote per question: the earliest
        else:
            kept[r.comment_id, r.user] = r  # one verdict per answer: the latest
    return list(kept.values())


def scores(answer: Answer, counted_reactions: list[Reaction]) -> tuple[int, int]:
    """(human score, model votes) for one answer."""
    got = [r.content for r in counted_reactions if r.comment_id == answer.comment_id]
    return got.count("+1") - got.count("-1"), got.count("rocket")


def rank(answers: list[Answer], reactions: list[Reaction], members: set[str]) -> list[Answer]:
    """Best first: human score, then model votes, then the earlier answer."""
    kept = counted(answers, reactions, members)

    def key(a: Answer) -> tuple[int, int, str]:
        human, votes = scores(a, kept)
        return -human, -votes, a.created_at

    return sorted(answers, key=key)


def question_worked(answers: list[Answer], reactions: list[Reaction], members: set[str]) -> bool | None:
    """Whether people found any answer worked; None when nobody has said."""
    kept = counted(answers, reactions, members)
    if all(r.content == "rocket" for r in kept):
        return None
    return any(scores(a, kept)[0] > 0 for a in answers)


def agreement(answers: list[Answer], reactions: list[Reaction], members: set[str]) -> bool | None:
    """Whether the models' one favourite is among the answers people rate highest; None when that cannot be told."""
    kept = counted(answers, reactions, members)
    by_answer = [scores(a, kept) for a in answers]
    best_human = max((human for human, _ in by_answer), default=0)
    most_votes = max((votes for _, votes in by_answer), default=0)
    favourites = [human for human, votes in by_answer if votes == most_votes]
    if best_human <= 0 or most_votes == 0 or len(favourites) != 1:
        return None
    return favourites[0] == best_human
