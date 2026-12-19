def build_search_query(
    question: str,
    history: list[dict],
) -> str:

    if not history:
        return question

    user_msgs = [m["content"] for m in history if m["role"] == "user"][-2:]
    
    return "\n".join(user_msgs + [question])
