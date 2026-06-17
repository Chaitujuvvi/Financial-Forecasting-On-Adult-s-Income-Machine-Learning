"""
financial_advisor.py
----------------------
Generates simple, rule-based "personalized financial advice and investment
suggestions" based on the predicted income bracket and the user's submitted
profile. This is intentionally a transparent rule-based layer (not a black
box) so it's easy to explain in a viva/demo: predicted income bracket +
basic personal-finance heuristics (emergency fund, retirement savings,
diversification) -> tailored suggestions.
"""


def generate_advice(predicted_income_bracket: str, probability_high_income: float, profile: dict) -> dict:
    """
    Build a small set of personalized financial tips.

    Parameters
    ----------
    predicted_income_bracket : str
        Either "<=50K" or ">50K"
    probability_high_income : float
        Model's predicted probability of being in the >50K bracket (0-1)
    profile : dict
        The raw form input (age, hours_per_week, occupation, marital_status, etc.)

    Returns
    -------
    dict with keys: summary, budgeting_tips, savings_tips, investment_tips
    """
    age = int(profile.get("age", 30))
    hours = int(profile.get("hours_per_week", 40))
    marital_status = profile.get("marital_status", "")

    high_income = predicted_income_bracket == ">50K"

    # --- Summary ---
    if high_income:
        summary = (
            f"Based on the profile provided, the model estimates a "
            f"{probability_high_income*100:.1f}% likelihood of earning above $50K annually. "
            "This places the individual in a relatively stronger position to focus on "
            "wealth-building rather than only essential expenses."
        )
    else:
        summary = (
            f"Based on the profile provided, the model estimates a "
            f"{(1-probability_high_income)*100:.1f}% likelihood of earning at or below $50K annually. "
            "The recommendations below emphasize building financial stability and "
            "gradually increasing long-term savings."
        )

    # --- Budgeting tips ---
    budgeting_tips = []
    if high_income:
        budgeting_tips.append("Follow a 50/30/20 budget: 50% needs, 30% wants, 20% savings/investments.")
    else:
        budgeting_tips.append("Prioritize a lean budget (e.g. 60% needs, 20% wants, 20% savings) until an emergency fund is built.")
    if hours >= 50:
        budgeting_tips.append("High working hours detected — factor in the cost of convenience spending (food delivery, transport) that often rises with long work hours.")
    budgeting_tips.append("Track recurring expenses monthly to identify avoidable subscriptions or fees.")

    # --- Savings tips ---
    savings_tips = []
    savings_tips.append("Build an emergency fund covering 3–6 months of essential expenses before investing aggressively.")
    if age < 30:
        savings_tips.append("Starting early gives compounding more time to work — even small, consistent monthly savings matter more than the amount right now.")
    elif age < 50:
        savings_tips.append("This is typically peak earning and saving years — consider maximizing retirement account contributions if available.")
    else:
        savings_tips.append("Focus on capital preservation alongside growth, and review retirement readiness.")
    if "Married" in marital_status:
        savings_tips.append("Consider joint financial planning and shared emergency funds with your spouse.")

    # --- Investment tips ---
    investment_tips = []
    if high_income:
        investment_tips.append("With stronger income potential, consider a diversified portfolio (index funds, mutual funds) alongside tax-advantaged retirement accounts.")
        investment_tips.append("Evaluate whether additional income can be directed toward long-term equity investments given a longer time horizon.")
    else:
        investment_tips.append("Start with low-cost, diversified index funds or SIPs (Systematic Investment Plans) for small, consistent contributions.")
        investment_tips.append("Avoid high-risk speculative investments until a stable financial cushion is established.")
    investment_tips.append("This tool provides general educational suggestions only and is not a substitute for advice from a certified financial advisor.")

    return {
        "summary": summary,
        "budgeting_tips": budgeting_tips,
        "savings_tips": savings_tips,
        "investment_tips": investment_tips,
    }
