#!/usr/bin/env python3
"""
agentKidRich – CLI entry point

Usage:
    python main.py [--provider openai|claude] [--banking]

Options:
    --provider   LLM provider to use (overrides LLM_PROVIDER env var)
    --banking    Load mock open banking data into the advisor context
    --help       Show this help message
"""

from __future__ import annotations

import argparse
import sys

from dotenv import load_dotenv

load_dotenv()


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="KidRich Advisor – Conseiller financier IA pour le capital enfant"
    )
    parser.add_argument(
        "--provider",
        choices=["openai", "claude"],
        default=None,
        help="Fournisseur LLM (par défaut : variable LLM_PROVIDER dans .env)",
    )
    parser.add_argument(
        "--banking",
        action="store_true",
        help="Charger les données open banking (mock si OPEN_BANKING_ENABLED=false)",
    )
    return parser


def main() -> None:
    parser = _build_parser()
    args = parser.parse_args()

    # Lazy imports so the CLI still loads even if optional deps are missing
    from src.agent import KidRichAdvisor  # noqa: PLC0415

    banking_summary = None
    if args.banking:
        from src.banking.client import get_banking_summary  # noqa: PLC0415

        print("🔗 Chargement des données open banking…")
        summary = get_banking_summary(parent_token="", child_token=None)
        banking_summary = summary.to_dict()
        print("✅ Données bancaires chargées.\n")

    advisor = KidRichAdvisor(provider=args.provider, banking_summary=banking_summary)

    print("=" * 60)
    print("🏦  KidRich Advisor – Conseiller financier pour votre enfant")
    print(f"    Modèle : {advisor.provider.upper()} / {advisor.model}")
    print("    Tapez 'exit' ou 'quit' pour quitter.")
    print("=" * 60)
    print()

    while True:
        try:
            user_input = input("Vous : ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nAu revoir ! 👋")
            sys.exit(0)

        if not user_input:
            continue
        if user_input.lower() in {"exit", "quit", "quitter", "q"}:
            print("Au revoir ! 👋")
            sys.exit(0)

        print()
        reply = advisor.chat(user_input)
        print(f"KidRich Advisor : {reply}")
        print()


if __name__ == "__main__":
    main()
