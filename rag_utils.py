def truncate_reranker_query(query: str, tokenizer, max_tokens: int) -> str:
    """Zachowuje początek i koniec długiego zapytania dla rerankera."""
    if max_tokens < 1:
        raise ValueError("Limit tokenów zapytania musi być dodatni.")
    tokens = tokenizer(query, add_special_tokens=False)["input_ids"]
    if len(tokens) <= max_tokens:
        return query
    head = (max_tokens + 1) // 2
    tail = max_tokens - head
    shortened = tokens[:head] + (tokens[-tail:] if tail else [])
    return tokenizer.decode(shortened, skip_special_tokens=True)


def generation_token_budget(requested: int, context_length: int, input_length: int) -> int:
    """Ogranicza liczbę nowych tokenów do wolnego miejsca w kontekście."""
    if requested < 1:
        raise ValueError("Limit generowania musi być dodatni.")
    available = context_length - input_length
    if available <= 0:
        raise ValueError(
            "Prompt przekracza maksymalną długość kontekstu modelu; skróć historię lub kontekst prawny."
        )
    return min(requested, available)
