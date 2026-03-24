"""
Tests for the financial calculation tools (no LLM required).
"""

from __future__ import annotations

import json

import pytest

from src.tools.financial import (
    LIVRET_A_RATE,
    compare_investment_strategies,
    dispatch_tool,
    inheritance_tax_estimate,
    livret_a_projection,
    monthly_savings_capacity,
)


# ---------------------------------------------------------------------------
# livret_a_projection
# ---------------------------------------------------------------------------

class TestLivretAProjection:
    def test_zero_initial_capital(self):
        result = livret_a_projection(monthly_deposit=100, years=10)
        assert result["years"] == 10
        assert result["total_deposited"] == pytest.approx(12_000, abs=1)
        assert result["final_capital"] > result["total_deposited"]
        assert result["interest_earned"] > 0
        assert result["annual_rate_pct"] == pytest.approx(LIVRET_A_RATE * 100, abs=0.01)

    def test_with_initial_capital(self):
        result = livret_a_projection(
            monthly_deposit=100, years=10, initial_capital=1_000
        )
        # More capital → higher final value
        result_no_initial = livret_a_projection(monthly_deposit=100, years=10)
        assert result["final_capital"] > result_no_initial["final_capital"]

    def test_zero_rate(self):
        result = livret_a_projection(monthly_deposit=100, years=5, rate=0.0)
        assert result["final_capital"] == pytest.approx(6_000, abs=1)
        assert result["interest_earned"] == pytest.approx(0, abs=1)

    def test_long_horizon_growth(self):
        result = livret_a_projection(monthly_deposit=200, years=18)
        # At 3 % over 18 years the interest should be meaningful
        assert result["interest_earned"] > 5_000

    def test_return_keys(self):
        result = livret_a_projection(monthly_deposit=50, years=3)
        assert set(result.keys()) == {
            "total_deposited",
            "interest_earned",
            "final_capital",
            "annual_rate_pct",
            "years",
        }


# ---------------------------------------------------------------------------
# compare_investment_strategies
# ---------------------------------------------------------------------------

class TestCompareInvestmentStrategies:
    def test_alternative_beats_livret_a(self):
        result = compare_investment_strategies(
            monthly_deposit=200, years=10, alternative_annual_rate=0.07
        )
        assert result["gain_difference_vs_livret_a"] > 0
        assert result["alternative"]["final_capital"] > result["livret_a"]["final_capital"]

    def test_same_rate_no_difference(self):
        result = compare_investment_strategies(
            monthly_deposit=200,
            years=10,
            alternative_annual_rate=LIVRET_A_RATE,
        )
        assert abs(result["gain_difference_vs_livret_a"]) < 1  # rounding tolerance

    def test_strategy_description_present(self):
        result = compare_investment_strategies(monthly_deposit=100, years=5)
        assert "strategy_description" in result["alternative"]
        assert isinstance(result["alternative"]["strategy_description"], str)


# ---------------------------------------------------------------------------
# inheritance_tax_estimate
# ---------------------------------------------------------------------------

class TestInheritanceTaxEstimate:
    def test_below_abattement_no_tax(self):
        """Under 100 000 € per child → zero tax."""
        result = inheritance_tax_estimate(estate_value=80_000, relationship="enfant")
        assert result["tax_due"] == 0.0
        assert result["taxable_amount"] == 0.0

    def test_above_abattement_has_tax(self):
        result = inheritance_tax_estimate(
            estate_value=300_000, relationship="enfant"
        )
        assert result["tax_due"] > 0
        assert result["taxable_amount"] == pytest.approx(200_000, abs=1)

    def test_conjoint_fully_exempt(self):
        result = inheritance_tax_estimate(
            estate_value=500_000, relationship="conjoint_partenaire"
        )
        assert result["tax_due"] == 0.0
        assert result["taxable_amount"] == 0.0

    def test_two_heirs_splits_estate(self):
        result = inheritance_tax_estimate(
            estate_value=400_000, relationship="enfant", number_of_heirs=2
        )
        assert result["heir_share"] == pytest.approx(200_000, abs=1)
        # Each child gets 200 000 – 100 000 abattement = 100 000 taxable
        assert result["taxable_amount"] == pytest.approx(100_000, abs=1)

    def test_assurance_vie_exempt_cap(self):
        result = inheritance_tax_estimate(
            estate_value=200_000,
            relationship="enfant",
            assurance_vie_capital=100_000,
        )
        assert result["assurance_vie_exempt"] == 100_000.0
        assert result["assurance_vie_tax_above_cap"] == 0.0

    def test_assurance_vie_over_cap(self):
        result = inheritance_tax_estimate(
            estate_value=200_000,
            relationship="enfant",
            assurance_vie_capital=200_000,
        )
        assert result["assurance_vie_exempt"] == 152_500.0
        assert result["assurance_vie_tax_above_cap"] == pytest.approx(
            (200_000 - 152_500) * 0.20, abs=0.01
        )

    def test_optimisation_tips_returned(self):
        result = inheritance_tax_estimate(
            estate_value=500_000, relationship="enfant"
        )
        assert isinstance(result["optimisation_tips"], list)
        assert len(result["optimisation_tips"]) > 0

    def test_donations_reduce_abattement(self):
        """If 50 000 € in donations already made, abattement drops to 50 000."""
        result = inheritance_tax_estimate(
            estate_value=200_000,
            relationship="enfant",
            donations_already_made=50_000,
        )
        assert result["abattement_restant"] == pytest.approx(50_000, abs=1)
        # Taxable = 200 000 - 50 000 = 150 000
        assert result["taxable_amount"] == pytest.approx(150_000, abs=1)


# ---------------------------------------------------------------------------
# monthly_savings_capacity
# ---------------------------------------------------------------------------

class TestMonthlySavingsCapacity:
    def test_emergency_fund_insufficient(self):
        result = monthly_savings_capacity(
            monthly_income=4_000,
            monthly_expenses=2_500,
            emergency_fund_target=3,
            current_savings=500,
        )
        # Gap = 3 * 2500 - 500 = 7000 > 0
        assert result["emergency_fund_gap"] == pytest.approx(7_000, abs=1)
        # Only 50 % of surplus investable
        surplus = 4_000 - 2_500
        assert result["investable_amount_per_month"] == pytest.approx(
            surplus * 0.5, abs=1
        )

    def test_emergency_fund_sufficient(self):
        result = monthly_savings_capacity(
            monthly_income=5_000,
            monthly_expenses=2_000,
            emergency_fund_target=3,
            current_savings=10_000,
        )
        assert result["emergency_fund_gap"] == 0.0
        surplus = 5_000 - 2_000
        assert result["investable_amount_per_month"] == pytest.approx(
            surplus * 0.8, abs=1
        )

    def test_negative_surplus_zero_investable(self):
        result = monthly_savings_capacity(
            monthly_income=1_500, monthly_expenses=2_000
        )
        assert result["monthly_surplus"] == pytest.approx(-500, abs=1)
        assert result["investable_amount_per_month"] == 0.0

    def test_advice_string_present(self):
        result = monthly_savings_capacity(
            monthly_income=3_000, monthly_expenses=2_000
        )
        assert "advice" in result
        assert len(result["advice"]) > 0


# ---------------------------------------------------------------------------
# dispatch_tool
# ---------------------------------------------------------------------------

class TestDispatchTool:
    def test_dispatch_livret_a(self):
        output = dispatch_tool(
            "livret_a_projection", {"monthly_deposit": 100, "years": 5}
        )
        data = json.loads(output)
        assert "final_capital" in data

    def test_dispatch_unknown_tool(self):
        output = dispatch_tool("unknown_tool", {})
        data = json.loads(output)
        assert "error" in data

    def test_dispatch_missing_required_arg(self):
        output = dispatch_tool("livret_a_projection", {})
        data = json.loads(output)
        assert "error" in data

    def test_dispatch_inheritance(self):
        output = dispatch_tool(
            "inheritance_tax_estimate",
            {"estate_value": 250_000, "relationship": "enfant"},
        )
        data = json.loads(output)
        assert "tax_due" in data

    def test_dispatch_compare_strategies(self):
        output = dispatch_tool(
            "compare_investment_strategies",
            {"monthly_deposit": 150, "years": 15, "alternative_annual_rate": 0.05},
        )
        data = json.loads(output)
        assert "gain_difference_vs_livret_a" in data

    def test_dispatch_savings_capacity(self):
        output = dispatch_tool(
            "monthly_savings_capacity",
            {"monthly_income": 3_500, "monthly_expenses": 2_200},
        )
        data = json.loads(output)
        assert "investable_amount_per_month" in data
