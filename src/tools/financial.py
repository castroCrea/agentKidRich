"""
Financial calculation tools used by the agentKidRich advisor.

These functions are exposed as LLM tool-calls so the AI can perform
precise French-law-aware computations and return structured results.
"""

from __future__ import annotations

import json
from typing import Any

# ---------------------------------------------------------------------------
# French Livret A – reference rate (updated manually or via API)
# ---------------------------------------------------------------------------
LIVRET_A_RATE: float = 0.03  # 3 % as of February 2025


# ---------------------------------------------------------------------------
# 1. Livret A projection
# ---------------------------------------------------------------------------

def livret_a_projection(
    monthly_deposit: float,
    years: int,
    initial_capital: float = 0.0,
    rate: float = LIVRET_A_RATE,
) -> dict[str, Any]:
    """
    Project the final capital on a Livret A given monthly deposits.

    Args:
        monthly_deposit: Monthly contribution in euros.
        years: Investment horizon in years.
        initial_capital: Starting capital already on the account (default 0).
        rate: Annual interest rate as a decimal (default: current Livret A rate).

    Returns:
        dict with keys: total_deposited, interest_earned, final_capital,
        annual_rate_pct, years.
    """
    monthly_rate = rate / 12
    n = years * 12
    # Future value of initial capital
    fv_initial = initial_capital * (1 + monthly_rate) ** n
    # Future value of monthly annuity
    if monthly_rate > 0:
        fv_annuity = monthly_deposit * (((1 + monthly_rate) ** n - 1) / monthly_rate)
    else:
        fv_annuity = monthly_deposit * n

    final_capital = fv_initial + fv_annuity
    total_deposited = initial_capital + monthly_deposit * n
    interest_earned = final_capital - total_deposited

    return {
        "total_deposited": round(total_deposited, 2),
        "interest_earned": round(interest_earned, 2),
        "final_capital": round(final_capital, 2),
        "annual_rate_pct": round(rate * 100, 2),
        "years": years,
    }


# ---------------------------------------------------------------------------
# 2. Investment comparison (Livret A vs alternative portfolio)
# ---------------------------------------------------------------------------

def compare_investment_strategies(
    monthly_deposit: float,
    years: int,
    initial_capital: float = 0.0,
    alternative_annual_rate: float = 0.06,
) -> dict[str, Any]:
    """
    Compare Livret A performance with an alternative investment strategy.

    Args:
        monthly_deposit: Monthly contribution in euros.
        years: Investment horizon in years.
        initial_capital: Starting capital in euros.
        alternative_annual_rate: Expected annualised return of the alternative
            strategy (e.g. 0.06 for 6 %).

    Returns:
        dict with livret_a and alternative projections plus the gain difference.
    """
    livret = livret_a_projection(monthly_deposit, years, initial_capital)
    alternative = livret_a_projection(
        monthly_deposit, years, initial_capital, rate=alternative_annual_rate
    )
    gain_difference = round(
        alternative["final_capital"] - livret["final_capital"], 2
    )
    return {
        "livret_a": livret,
        "alternative": {
            **alternative,
            "annual_rate_pct": round(alternative_annual_rate * 100, 2),
            "strategy_description": _strategy_description(alternative_annual_rate),
        },
        "gain_difference_vs_livret_a": gain_difference,
    }


def _strategy_description(rate: float) -> str:
    """Return a French description label for a given expected rate."""
    if rate <= 0.035:
        return "Fonds en euros (assurance-vie)"
    if rate <= 0.055:
        return "Portefeuille diversifié – profil prudent (ETF obligataire + actions)"
    if rate <= 0.075:
        return "Portefeuille diversifié – profil équilibré (ETF monde)"
    return "Portefeuille dynamique – profil offensif (ETF actions monde / small caps)"


# ---------------------------------------------------------------------------
# 3. French inheritance tax calculator (abattements 2024)
# ---------------------------------------------------------------------------

# Abattements légaux (Article 779 CGI) in euros
_ABATTEMENTS: dict[str, int] = {
    "enfant": 100_000,          # parent → enfant (par parent, par enfant)
    "conjoint_partenaire": 0,   # exonéré totalement
    "frere_soeur": 15_932,
    "neveu_niece": 7_967,
    "autre": 1_594,
}

# Barème progressif (art. 777 CGI) – part nette taxable enfant/descendant
_BAREME_ENFANT: list[tuple[int, float]] = [
    (8_072,    0.05),
    (12_109,   0.10),
    (15_932,   0.15),
    (552_324,  0.20),
    (902_838,  0.30),
    (1_805_677, 0.40),
    (int(9e18), 0.45),
]


def _compute_tax(taxable_amount: float, bareme: list[tuple[int, float]]) -> float:
    """Compute French inheritance tax using a progressive tax schedule."""
    tax = 0.0
    prev_limit = 0
    for limit, rate in bareme:
        if taxable_amount <= prev_limit:
            break
        slice_amount = min(taxable_amount, limit) - prev_limit
        tax += slice_amount * rate
        prev_limit = limit
    return round(tax, 2)


def inheritance_tax_estimate(
    estate_value: float,
    relationship: str = "enfant",
    number_of_heirs: int = 1,
    donations_already_made: float = 0.0,
    assurance_vie_capital: float = 0.0,
) -> dict[str, Any]:
    """
    Estimate French inheritance tax (droits de succession) for one heir.

    Args:
        estate_value: Total estate value in euros (before any split).
        relationship: Relationship to deceased: "enfant", "conjoint_partenaire",
            "frere_soeur", "neveu_niece", "autre".
        number_of_heirs: Number of heirs sharing the estate equally.
        donations_already_made: Previous tax-free donations already consumed
            from the allowance (rappel fiscal 15 ans).
        assurance_vie_capital: Capital in life-insurance policies (excluded from
            estate up to €152,500 per beneficiary – art. 990I CGI).

    Returns:
        dict with heir_share, abattement, taxable_amount, tax_due, effective_rate_pct,
        assurance_vie_benefit, and optimisation_tips list.
    """
    if relationship == "conjoint_partenaire":
        return {
            "heir_share": round(estate_value / number_of_heirs, 2),
            "abattement": "Exonération totale (conjoint/partenaire PACS)",
            "taxable_amount": 0.0,
            "tax_due": 0.0,
            "effective_rate_pct": 0.0,
            "assurance_vie_benefit": min(assurance_vie_capital, 152_500),
            "optimisation_tips": [],
        }

    heir_share = estate_value / number_of_heirs
    abattement = _ABATTEMENTS.get(relationship, _ABATTEMENTS["autre"])
    remaining_abattement = max(0.0, abattement - donations_already_made)
    taxable_amount = max(0.0, heir_share - remaining_abattement)
    tax_due = _compute_tax(taxable_amount, _BAREME_ENFANT)
    effective_rate = (tax_due / heir_share * 100) if heir_share > 0 else 0.0

    # Assurance-vie benefit: up to €152,500 exempt per beneficiary
    av_exempt = min(assurance_vie_capital, 152_500)
    av_tax_above = max(0.0, assurance_vie_capital - 152_500) * 0.20

    tips = _build_optimisation_tips(
        heir_share=heir_share,
        remaining_abattement=remaining_abattement,
        assurance_vie_capital=assurance_vie_capital,
        relationship=relationship,
    )

    return {
        "heir_share": round(heir_share, 2),
        "abattement_restant": round(remaining_abattement, 2),
        "taxable_amount": round(taxable_amount, 2),
        "tax_due": round(tax_due, 2),
        "effective_rate_pct": round(effective_rate, 2),
        "assurance_vie_exempt": round(av_exempt, 2),
        "assurance_vie_tax_above_cap": round(av_tax_above, 2),
        "optimisation_tips": tips,
    }


def _build_optimisation_tips(
    heir_share: float,
    remaining_abattement: float,
    assurance_vie_capital: float,
    relationship: str,
) -> list[str]:
    tips: list[str] = []
    if relationship == "enfant":
        if heir_share > remaining_abattement:
            tips.append(
                "Effectuez des donations de votre vivant : jusqu'à 100 000 € par parent "
                "par enfant tous les 15 ans, sans droits de succession."
            )
        if assurance_vie_capital < 152_500:
            headroom = 152_500 - assurance_vie_capital
            tips.append(
                f"Vous pouvez encore placer {headroom:,.0f} € en assurance-vie "
                "(art. 990I CGI) pour bénéficier de l'exonération totale."
            )
        tips.append(
            "Souscrivez un PER (Plan d'Épargne Retraite) : les sommes versées "
            "sortent hors succession si le décès survient avant 70 ans."
        )
        if heir_share > 500_000:
            tips.append(
                "Envisagez un démembrement de propriété (donation nue-propriété) "
                "pour réduire l'assiette taxable dès maintenant."
            )
    return tips


# ---------------------------------------------------------------------------
# 4. Monthly savings capacity estimator
# ---------------------------------------------------------------------------

def monthly_savings_capacity(
    monthly_income: float,
    monthly_expenses: float,
    emergency_fund_target: float = 3.0,
    current_savings: float = 0.0,
) -> dict[str, Any]:
    """
    Estimate how much a family can afford to invest monthly for their child.

    Args:
        monthly_income: Total household net monthly income (€).
        monthly_expenses: Total monthly fixed + variable expenses (€).
        emergency_fund_target: Desired emergency fund in months of expenses.
        current_savings: Current liquid savings (€).

    Returns:
        dict with surplus, emergency_fund_gap, investable_amount, and advice.
    """
    surplus = monthly_income - monthly_expenses
    target_emergency = emergency_fund_target * monthly_expenses
    emergency_gap = max(0.0, target_emergency - current_savings)

    if emergency_gap > 0:
        # Prioritise filling emergency fund – invest only half the surplus
        investable = max(0.0, surplus * 0.5)
        advice = (
            f"Votre fonds d'urgence est insuffisant ({current_savings:,.0f} € disponibles, "
            f"objectif {target_emergency:,.0f} €). Nous recommandons d'allouer 50 % de "
            f"votre surplus ({investable:,.0f} €/mois) à l'investissement pour votre enfant "
            "et 50 % au fonds d'urgence."
        )
    else:
        investable = max(0.0, surplus * 0.8)
        advice = (
            f"Votre fonds d'urgence est constitué. Vous pouvez investir jusqu'à "
            f"{investable:,.0f} €/mois (80 % de votre surplus) pour votre enfant."
        )

    return {
        "monthly_surplus": round(surplus, 2),
        "emergency_fund_gap": round(emergency_gap, 2),
        "investable_amount_per_month": round(investable, 2),
        "advice": advice,
    }


# ---------------------------------------------------------------------------
# Tool schema registry (used by the agent for LLM tool-calling)
# ---------------------------------------------------------------------------

TOOLS: list[dict[str, Any]] = [
    {
        "name": "livret_a_projection",
        "description": (
            "Calcule la projection du capital final sur un Livret A avec des "
            "versements mensuels réguliers sur une durée donnée."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "monthly_deposit": {
                    "type": "number",
                    "description": "Versement mensuel en euros.",
                },
                "years": {
                    "type": "integer",
                    "description": "Durée de l'investissement en années.",
                },
                "initial_capital": {
                    "type": "number",
                    "description": "Capital initial déjà disponible (défaut 0).",
                },
                "rate": {
                    "type": "number",
                    "description": (
                        "Taux annuel en décimal (défaut : taux actuel du Livret A)."
                    ),
                },
            },
            "required": ["monthly_deposit", "years"],
        },
    },
    {
        "name": "compare_investment_strategies",
        "description": (
            "Compare la performance du Livret A avec une stratégie d'investissement "
            "alternative (ex. ETF, assurance-vie UC) sur la même durée."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "monthly_deposit": {
                    "type": "number",
                    "description": "Versement mensuel en euros.",
                },
                "years": {
                    "type": "integer",
                    "description": "Durée en années.",
                },
                "initial_capital": {
                    "type": "number",
                    "description": "Capital initial en euros (défaut 0).",
                },
                "alternative_annual_rate": {
                    "type": "number",
                    "description": "Taux annuel attendu de la stratégie alternative (défaut 0.06).",
                },
            },
            "required": ["monthly_deposit", "years"],
        },
    },
    {
        "name": "inheritance_tax_estimate",
        "description": (
            "Estime les droits de succession français pour un héritier donné, "
            "avec conseils d'optimisation fiscale."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "estate_value": {
                    "type": "number",
                    "description": "Valeur totale du patrimoine transmis en euros.",
                },
                "relationship": {
                    "type": "string",
                    "enum": [
                        "enfant",
                        "conjoint_partenaire",
                        "frere_soeur",
                        "neveu_niece",
                        "autre",
                    ],
                    "description": "Lien de parenté entre le défunt et l'héritier.",
                },
                "number_of_heirs": {
                    "type": "integer",
                    "description": "Nombre d'héritiers partageant le patrimoine (défaut 1).",
                },
                "donations_already_made": {
                    "type": "number",
                    "description": (
                        "Montant des donations déjà effectuées et rappelées fiscalement "
                        "(15 ans glissants) en euros."
                    ),
                },
                "assurance_vie_capital": {
                    "type": "number",
                    "description": (
                        "Capital en assurance-vie hors succession (art. 990I CGI), "
                        "exonéré jusqu'à 152 500 € par bénéficiaire."
                    ),
                },
            },
            "required": ["estate_value"],
        },
    },
    {
        "name": "monthly_savings_capacity",
        "description": (
            "Évalue la capacité d'épargne mensuelle d'une famille pour investir "
            "pour leur enfant, après constitution du fonds d'urgence."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "monthly_income": {
                    "type": "number",
                    "description": "Revenus mensuels nets du foyer en euros.",
                },
                "monthly_expenses": {
                    "type": "number",
                    "description": "Dépenses mensuelles totales en euros.",
                },
                "emergency_fund_target": {
                    "type": "number",
                    "description": "Nombre de mois de dépenses souhaités en fonds d'urgence (défaut 3).",
                },
                "current_savings": {
                    "type": "number",
                    "description": "Épargne liquide actuelle en euros.",
                },
            },
            "required": ["monthly_income", "monthly_expenses"],
        },
    },
]

# Map function names to callables
TOOL_FUNCTIONS: dict[str, Any] = {
    "livret_a_projection": livret_a_projection,
    "compare_investment_strategies": compare_investment_strategies,
    "inheritance_tax_estimate": inheritance_tax_estimate,
    "monthly_savings_capacity": monthly_savings_capacity,
}


def dispatch_tool(name: str, arguments: dict[str, Any]) -> str:
    """Call a registered tool by name and return the JSON-serialised result."""
    fn = TOOL_FUNCTIONS.get(name)
    if fn is None:
        return json.dumps({"error": f"Outil inconnu : {name}"})
    try:
        result = fn(**arguments)
        return json.dumps(result, ensure_ascii=False)
    except TypeError as exc:
        return json.dumps({"error": str(exc)})
