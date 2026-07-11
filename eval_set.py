EVAL_QUESTIONS = [
    {"question": "Is the company currently hiring software engineers?", "expected_category": "hiring"},
    {"question": "What roles is the company recruiting for right now?", "expected_category": "hiring"},
    {"question": "Are there open positions in engineering or product teams?", "expected_category": "hiring"},

    {"question": "What new products or features has the company recently launched?", "expected_category": "product"},
    {"question": "What is the company's product roadmap or direction?", "expected_category": "product"},
    {"question": "What technical capabilities has the company added to its offerings?", "expected_category": "product"},

    {"question": "What recent news or announcements has the company made?", "expected_category": "news"},
    {"question": "Has the company formed any new partnerships recently?", "expected_category": "news"},
    {"question": "What major developments have happened with the company lately?", "expected_category": "news"},

    {"question": "Has the company raised a new round of funding?", "expected_category": "funding"},
    {"question": "What is the company's current valuation?", "expected_category": "funding"},
    {"question": "Who are the company's investors?", "expected_category": "funding"},

    {"question": "How do employees rate their experience working at the company?", "expected_category": "public_sentiment"},
    {"question": "What is the public perception or reputation of the company right now?", "expected_category": "public_sentiment"},
    {"question": "How is the company viewed on platforms like Glassdoor or social media?", "expected_category": "public_sentiment"},
]