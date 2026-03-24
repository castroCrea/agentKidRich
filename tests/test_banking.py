"""
Tests for the open banking integration module.
Uses mock data only (OPEN_BANKING_ENABLED defaults to false in tests).
"""

from __future__ import annotations

import os
from datetime import date

import pytest


# Force mock mode for all tests in this module
@pytest.fixture(autouse=True)
def disable_open_banking(monkeypatch):
    monkeypatch.setenv("OPEN_BANKING_ENABLED", "false")
    monkeypatch.setenv("BRIDGE_CLIENT_ID", "")
    monkeypatch.setenv("BRIDGE_CLIENT_SECRET", "")


class TestBankingSummaryMock:
    def test_get_banking_summary_returns_mock(self):
        from src.banking.client import get_banking_summary

        summary = get_banking_summary(parent_token="")
        assert summary is not None
        assert len(summary.accounts) > 0

    def test_mock_has_parent_and_child_accounts(self):
        from src.banking.client import get_banking_summary

        summary = get_banking_summary(parent_token="")
        assert len(summary.parent_accounts) >= 1
        assert len(summary.child_accounts) >= 1

    def test_mock_total_balance_positive(self):
        from src.banking.client import get_banking_summary

        summary = get_banking_summary(parent_token="")
        assert summary.total_balance > 0

    def test_mock_income_estimate_positive(self):
        from src.banking.client import get_banking_summary

        summary = get_banking_summary(parent_token="")
        assert summary.monthly_income_estimate() > 0

    def test_mock_expenses_estimate_positive(self):
        from src.banking.client import get_banking_summary

        summary = get_banking_summary(parent_token="")
        assert summary.monthly_expenses_estimate() > 0

    def test_to_dict_structure(self):
        from src.banking.client import get_banking_summary

        summary = get_banking_summary(parent_token="")
        d = summary.to_dict()
        assert "accounts" in d
        assert "total_balance" in d
        assert "parent_total_balance" in d
        assert "child_total_balance" in d
        assert "estimated_monthly_income" in d
        assert "estimated_monthly_expenses" in d

    def test_child_total_balance_independent(self):
        from src.banking.client import get_banking_summary

        summary = get_banking_summary(parent_token="")
        d = summary.to_dict()
        assert d["child_total_balance"] < d["parent_total_balance"]


class TestAccountDataclass:
    def test_account_fields(self):
        from src.banking.client import Account

        acc = Account(
            id="test-1",
            name="Test account",
            balance=1000.0,
            currency="EUR",
            account_type="checking",
            owner_label="parent",
        )
        assert acc.balance == 1000.0
        assert acc.owner_label == "parent"


class TestTransactionDataclass:
    def test_transaction_fields(self):
        from src.banking.client import Transaction

        tx = Transaction(
            id="tx-1",
            account_id="acc-1",
            date=date.today(),
            amount=-50.0,
            description="Test",
        )
        assert tx.amount == -50.0
        assert tx.description == "Test"
