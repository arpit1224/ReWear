"""
RESALE PRICING (transparent, rule-based)
========================================
    Suggested price = Base price x Condition factor x Brand factor

Factors live in config.yaml -> pricing. They are preliminary design assumptions
and have NOT been validated against real resale sales data.
"""

TIER_ALIASES = {
    "budget": "budget", "low": "budget", "economy": "budget",
    "mid": "mid-range", "mid-range": "mid-range", "midrange": "mid-range", "mid range": "mid-range",
    "premium": "premium", "high": "premium", "luxury": "premium",
}


def normalise_tier(tier, factors):
    key = TIER_ALIASES.get(str(tier).strip().lower(), str(tier).strip().lower())
    if key not in factors:
        raise ValueError(f"Unknown brand tier '{tier}'. Use one of: {', '.join(factors)}")
    return key


def _money(x, symbol):
    return f"{symbol}{x:,.2f}".replace(".00", "")


def suggest_price(base_price, grade, brand_tier, config):
    p = config["pricing"]
    if base_price is None or float(base_price) <= 0:
        raise ValueError("Base price must be a positive number.")
    base = float(base_price)
    tier = normalise_tier(brand_tier, p["brand_factors"])
    cf, bf = p["condition_factors"][grade], p["brand_factors"][tier]
    price = base * cf * bf
    s = p["currency_symbol"]
    return {
        "base_price": base,
        "grade": grade,
        "condition_factor": cf,
        "brand_tier": tier,
        "brand_factor": bf,
        "suggested_price": round(price, 2),
        "calculation": f"{_money(base, s)} x {cf:.2f} (Grade {grade}) x {bf:.2f} ({tier}) = {_money(price, s)}",
    }


def price_with_uncertainty(base_price, grade_result, brand_tier, config):
    """Price for the main grade, plus the range across all possible grades when uncertain."""
    main = suggest_price(base_price, grade_result["grade"], brand_tier, config)
    alts = [suggest_price(base_price, g, brand_tier, config) for g in grade_result["possible_grades"]]
    prices = [a["suggested_price"] for a in alts]
    main["price_range_if_uncertain"] = None
    if len(prices) > 1:
        s = config["pricing"]["currency_symbol"]
        main["price_range_if_uncertain"] = {
            "min": min(prices), "max": max(prices),
            "text": f"{_money(min(prices), s)} - {_money(max(prices), s)} (grades {', '.join(grade_result['possible_grades'])})",
        }
    main["note"] = "Factors are preliminary assumptions, not yet validated against resale sales data."
    return main
