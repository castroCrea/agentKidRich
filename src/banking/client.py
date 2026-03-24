"""
Open Banking integration for agentKidRich.

Provides a thin abstraction over the Bridge by Bankin' PSD2 API
(https://docs.bridgeapi.io) to fetch account balances and transactions
for both parent and child accounts.

When OPEN_BANKING_ENABLED=false (or no credentials are set) the module
falls back to a mock implementation suitable for testing.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from datetime import date, timedelta
from typing import Any

import requests
from dotenv import load_dotenv

load_dotenv()

_BASE_URL = os.getenv("BRIDGE_BASE_URL", "https://api.bridgeapi.io/v2")
_CLIENT_ID = os.getenv("BRIDGE_CLIENT_ID", "")
_CLIENT_SECRET = os.getenv("BRIDGE_CLIENT_SECRET", "")
_ENABLED = os.getenv("OPEN_BANKING_ENABLED", "true").lower() == "true"

_AUTH_HEADER = "Client-Id"
_SECRET_HEADER = "Client-Secret"


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------

@dataclass
class Account:
    id: str
    name: str
    balance: float
    currency: str
    account_type: str  # "checking", "savings", "investment", …
    owner_label: str   # "parent" | "enfant"
    iban: str = ""


@dataclass
class Transaction:
    id: str
    account_id: str
    date: date
    amount: float
    description: str
    category: str = ""


@dataclass
class BankingSummary:
    accounts: list[Account] = field(default_factory=list)
    transactions: list[Transaction] = field(default_factory=list)

    # ------------------------------------------------------------------ helpers

    @property
    def total_balance(self) -> float:
        return round(sum(a.balance for a in self.accounts), 2)

    @property
    def parent_accounts(self) -> list[Account]:
        return [a for a in self.accounts if a.owner_label == "parent"]

    @property
    def child_accounts(self) -> list[Account]:
        return [a for a in self.accounts if a.owner_label == "enfant"]

    def monthly_income_estimate(self) -> float:
        """
        Estimate monthly income from the last 30 days of positive transactions
        (salary credits, etc.).
        """
        cutoff = date.today() - timedelta(days=30)
        return round(
            sum(
                t.amount
                for t in self.transactions
                if t.amount > 0 and t.date >= cutoff
            ),
            2,
        )

    def monthly_expenses_estimate(self) -> float:
        """
        Estimate monthly expenses from the last 30 days of negative transactions.
        """
        cutoff = date.today() - timedelta(days=30)
        return round(
            abs(
                sum(
                    t.amount
                    for t in self.transactions
                    if t.amount < 0 and t.date >= cutoff
                )
            ),
            2,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "accounts": [
                {
                    "id": a.id,
                    "name": a.name,
                    "balance": a.balance,
                    "currency": a.currency,
                    "type": a.account_type,
                    "owner": a.owner_label,
                }
                for a in self.accounts
            ],
            "total_balance": self.total_balance,
            "parent_total_balance": round(
                sum(a.balance for a in self.parent_accounts), 2
            ),
            "child_total_balance": round(
                sum(a.balance for a in self.child_accounts), 2
            ),
            "estimated_monthly_income": self.monthly_income_estimate(),
            "estimated_monthly_expenses": self.monthly_expenses_estimate(),
        }


# ---------------------------------------------------------------------------
# Bridge API client
# ---------------------------------------------------------------------------

class BridgeApiClient:
    """
    Minimal wrapper around Bridge by Bankin' v2 REST API.

    Authentication uses client credentials (server-to-server) with a
    user access token obtained after the user completes the OAuth flow.
    """

    def __init__(self, user_access_token: str) -> None:
        self._token = user_access_token
        self._session = requests.Session()
        self._session.headers.update(
            {
                _AUTH_HEADER: _CLIENT_ID,
                _SECRET_HEADER: _CLIENT_SECRET,
                "Authorization": f"Bearer {self._token}",
                "Content-Type": "application/json",
            }
        )

    # ---------------------------------------------------------------- accounts

    def get_accounts(self) -> list[dict[str, Any]]:
        """Return raw list of accounts from Bridge API."""
        response = self._session.get(f"{_BASE_URL}/accounts")
        response.raise_for_status()
        return response.json().get("resources", [])

    # ------------------------------------------------------------ transactions

    def get_transactions(
        self, account_id: str, since: date | None = None
    ) -> list[dict[str, Any]]:
        """Return raw list of transactions for an account."""
        params: dict[str, Any] = {"account_id": account_id, "limit": 100}
        if since:
            params["since"] = since.isoformat()
        response = self._session.get(f"{_BASE_URL}/transactions", params=params)
        response.raise_for_status()
        return response.json().get("resources", [])


# ---------------------------------------------------------------------------
# Higher-level service
# ---------------------------------------------------------------------------

def _parse_account(raw: dict[str, Any], owner_label: str = "parent") -> Account:
    return Account(
        id=str(raw.get("id", "")),
        name=raw.get("name", "Compte"),
        balance=float(raw.get("balance", 0.0)),
        currency=raw.get("currency_code", "EUR"),
        account_type=raw.get("type", "checking"),
        owner_label=owner_label,
        iban=raw.get("iban", ""),
    )


def _parse_transaction(raw: dict[str, Any]) -> Transaction:
    raw_date = raw.get("date", date.today().isoformat())
    parsed_date = date.fromisoformat(str(raw_date)[:10])
    return Transaction(
        id=str(raw.get("id", "")),
        account_id=str(raw.get("account_id", "")),
        date=parsed_date,
        amount=float(raw.get("amount", 0.0)),
        description=raw.get("description", ""),
        category=raw.get("category_id", ""),
    )


def get_banking_summary(
    parent_token: str,
    child_token: str | None = None,
    lookback_days: int = 60,
) -> BankingSummary:
    """
    Fetch accounts and recent transactions for a parent (and optionally a child)
    and return a consolidated :class:`BankingSummary`.

    If ``OPEN_BANKING_ENABLED`` is ``false`` or tokens are empty strings,
    a mock summary is returned instead (useful for demos / tests).

    Args:
        parent_token: OAuth access token for the parent's bank connection.
        child_token: OAuth access token for the child's bank connection (optional).
        lookback_days: How many days of transaction history to retrieve.

    Returns:
        A :class:`BankingSummary` instance.
    """
    if not _ENABLED or not parent_token:
        return _mock_summary()

    since = date.today() - timedelta(days=lookback_days)
    summary = BankingSummary()

    # Parent accounts
    parent_client = BridgeApiClient(parent_token)
    for raw_acc in parent_client.get_accounts():
        acc = _parse_account(raw_acc, owner_label="parent")
        summary.accounts.append(acc)
        for raw_tx in parent_client.get_transactions(acc.id, since=since):
            summary.transactions.append(_parse_transaction(raw_tx))

    # Child accounts (separate bank connection / token)
    if child_token:
        child_client = BridgeApiClient(child_token)
        for raw_acc in child_client.get_accounts():
            acc = _parse_account(raw_acc, owner_label="enfant")
            summary.accounts.append(acc)
            for raw_tx in child_client.get_transactions(acc.id, since=since):
                summary.transactions.append(_parse_transaction(raw_tx))

    return summary


# ---------------------------------------------------------------------------
# Mock / demo summary (used when open banking is disabled)
# ---------------------------------------------------------------------------

def _mock_summary() -> BankingSummary:
    """Return a realistic-looking demo banking summary for testing."""
    today = date.today()
    accounts = [
        Account(
            id="parent-checking-1",
            name="Compte courant parent",
            balance=4_250.00,
            currency="EUR",
            account_type="checking",
            owner_label="parent",
            iban="FR76 3000 6000 0112 3456 7890 189",
        ),
        Account(
            id="parent-savings-1",
            name="Livret A parent",
            balance=8_000.00,
            currency="EUR",
            account_type="savings",
            owner_label="parent",
        ),
        Account(
            id="child-savings-1",
            name="Livret A enfant",
            balance=2_500.00,
            currency="EUR",
            account_type="savings",
            owner_label="enfant",
        ),
    ]
    transactions = [
        Transaction(
            id="tx-1",
            account_id="parent-checking-1",
            date=today - timedelta(days=5),
            amount=3_200.00,
            description="Salaire",
            category="income",
        ),
        Transaction(
            id="tx-2",
            account_id="parent-checking-1",
            date=today - timedelta(days=10),
            amount=-1_200.00,
            description="Loyer",
            category="housing",
        ),
        Transaction(
            id="tx-3",
            account_id="parent-checking-1",
            date=today - timedelta(days=12),
            amount=-350.00,
            description="Courses alimentaires",
            category="food",
        ),
        Transaction(
            id="tx-4",
            account_id="parent-checking-1",
            date=today - timedelta(days=15),
            amount=-120.00,
            description="EDF",
            category="utilities",
        ),
        Transaction(
            id="tx-5",
            account_id="parent-checking-1",
            date=today - timedelta(days=3),
            amount=800.00,
            description="Bonus Q1",
            category="income",
        ),
    ]
    return BankingSummary(accounts=accounts, transactions=transactions)
