"""Short explanations shown under each recommendation. Stored as small integer codes in Postgres."""
REASON_LABELS = [
    "Recommended for you",
    "Bought before",
    "New colour of a favourite",
    "Matches your style",
    "Shoppers like you bought this",
    "Often bought by similar customers",
    "Trending this week",
]
REASON_CODE = {r: i for i, r in enumerate(REASON_LABELS)}
