"""Synthetic SEO keyword data: 6 themes x modifiers x subjects."""
import itertools

import numpy as np
import pandas as pd

THEMES = {
    "running shoes": ["running shoes", "trail running shoes", "marathon sneakers"],
    "coffee": ["coffee machine", "espresso maker", "coffee grinder"],
    "online courses": ["online python course", "data science course", "coding bootcamp"],
    "travel": ["cheap flights", "hotel booking", "travel insurance"],
    "video editing": ["video editing software", "video editor app", "youtube editing tool"],
    "home fitness": ["home workout equipment", "adjustable dumbbells", "yoga mat"],
}
MODIFIERS = {  # intent: templates
    "informational": ["how to choose {}", "what is the best {}", "{} guide", "{} for beginners"],
    "commercial": ["best {}", "{} review", "top {} 2026", "{} comparison"],
    "transactional": ["buy {}", "{} discount", "{} price", "{} deals"],
}


def generate(seed: int = 4) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for (theme, subjects), (intent, templates), suffix in itertools.product(
            THEMES.items(), MODIFIERS.items(), ["", " near me", " online"]):
        for subject, template in itertools.product(subjects, templates):
            extra = rng.choice(["", " small", " for students", " for women", " singapore", " for home", " cheap"])
            query = template.format(subject) + str(extra) + suffix
            rows.append({"query": " ".join(query.split()), "theme": theme, "intent": intent,
                         "search_volume": int(rng.lognormal(6.5, 1.1)) * 10,
                         "competition": round(float(rng.beta(4 if intent == "transactional" else 2, 3)), 2)})
    return pd.DataFrame(rows).drop_duplicates("query").reset_index(drop=True)


if __name__ == "__main__":
    data = generate()
    data.to_csv("search_queries.csv", index=False)
    print(f"Wrote {len(data)} queries")
