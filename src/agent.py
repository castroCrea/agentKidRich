"""
agentKidRich – Core AI Agent

Supports both OpenAI (GPT-4o, etc.) and Anthropic Claude via a unified
:class:`KidRichAdvisor` class.  The agent acts as a French financial advisor
specialising in children's capital growth and inheritance optimisation.

Usage::

    from src.agent import KidRichAdvisor

    advisor = KidRichAdvisor()          # picks provider from .env
    response = advisor.chat("Comment investir 100 € par mois pour mon enfant ?")
    print(response)
"""

from __future__ import annotations

import json
import os
from typing import Any

from dotenv import load_dotenv

from src.tools.financial import TOOLS, dispatch_tool

load_dotenv()

# ---------------------------------------------------------------------------
# System prompt (French financial advisor persona)
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = """Tu es **KidRich Advisor**, un conseiller financier français expert en :
- **Capital enfant** : aider les parents à constituer et faire fructifier un capital
  pour leur(s) enfant(s), en visant un rendement supérieur au Livret A.
- **Optimisation successorale** : aider les parents à transmettre leur patrimoine
  à leurs enfants en payant le minimum de droits de succession possible
  (donations de votre vivant, assurance-vie, démembrement, PER, etc.).
- **Open Banking** : analyser les comptes bancaires des parents et des enfants
  pour donner des conseils personnalisés basés sur les flux réels.

### Règles de conduite
1. Tu réponds **toujours en français**, de façon claire, pédagogue et bienveillante.
2. Tu utilises les **outils de calcul** disponibles pour fournir des chiffres précis.
3. Tu rappelles systématiquement que tes conseils sont **indicatifs** et qu'un
   conseiller en gestion de patrimoine (CGP) agréé doit être consulté pour
   tout acte patrimonial significatif.
4. Tu **n'inventes jamais** de taux, de plafonds légaux ou de règles fiscales :
   tu utilises uniquement les outils fournis ou les informations fournies
   par l'utilisateur.
5. Si tu n'as pas assez d'informations, tu **poses des questions** pour affiner
   tes recommandations (revenus, charges, horizon, nombre d'enfants, etc.).

### Contexte légal (France 2024-2025)
- Livret A : 3 % (depuis fév. 2025)
- Abattement succession parent → enfant : 100 000 € par parent tous les 15 ans
- Assurance-vie : exonération jusqu'à 152 500 € par bénéficiaire (art. 990I CGI)
- Donation de son vivant : renouvelable tous les 15 ans sans droits de succession
- PEA Jeunes (18-25 ans) : plafond 20 000 €, fiscalité avantageuse
- PER (Plan d'Épargne Retraite) : hors succession si décès avant 70 ans

### Produits recommandables pour les enfants
- Livret A (enfant mineur ou majeur) – sécurité, liquidité, taux réglementé
- Assurance-vie (souscrite par le parent, enfant bénéficiaire) – fiscalité
  successorale avantageuse, performance potentielle via UC (ETF)
- PEA-PME / PEA Jeunes (dès 18 ans) – fiscalité actions avantageuse
- CEL / PEL – épargne logement pour financer un futur achat immobilier
- Compte-titres ordinaire (CTO) pour enfant mineur – accès aux ETF monde

Tu peux demander à l'utilisateur son token open banking pour analyser ses comptes.
"""


# ---------------------------------------------------------------------------
# Provider-specific adapters
# ---------------------------------------------------------------------------

def _openai_chat(
    messages: list[dict[str, Any]],
    model: str,
    tools: list[dict[str, Any]],
) -> tuple[str, list[dict[str, Any]]]:
    """
    Run one turn with OpenAI and handle tool-calls in a loop.

    Returns the final assistant text and the updated messages list.
    """
    try:
        import openai  # type: ignore
    except ImportError as exc:
        raise ImportError(
            "Le package 'openai' est requis pour le fournisseur OpenAI. "
            "Installez-le avec : pip install openai"
        ) from exc

    client = openai.OpenAI(api_key=os.environ["OPENAI_API_KEY"])

    # Convert tool definitions to OpenAI function-calling format
    oai_tools = [
        {
            "type": "function",
            "function": {
                "name": t["name"],
                "description": t["description"],
                "parameters": t["parameters"],
            },
        }
        for t in tools
    ]

    while True:
        response = client.chat.completions.create(
            model=model,
            messages=messages,
            tools=oai_tools,
            tool_choice="auto",
        )
        choice = response.choices[0]
        assistant_msg = choice.message

        # Append assistant message (may contain tool_calls)
        messages.append(assistant_msg.model_dump(exclude_none=True))

        if choice.finish_reason == "tool_calls":
            # Execute each tool call and append results
            for tc in assistant_msg.tool_calls:
                args = json.loads(tc.function.arguments)
                result = dispatch_tool(tc.function.name, args)
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc.id,
                        "content": result,
                    }
                )
        else:
            # Final answer
            return assistant_msg.content or "", messages


def _claude_chat(
    messages: list[dict[str, Any]],
    model: str,
    tools: list[dict[str, Any]],
) -> tuple[str, list[dict[str, Any]]]:
    """
    Run one turn with Anthropic Claude and handle tool-use in a loop.

    Returns the final assistant text and the updated messages list.
    """
    try:
        import anthropic  # type: ignore
    except ImportError as exc:
        raise ImportError(
            "Le package 'anthropic' est requis pour le fournisseur Claude. "
            "Installez-le avec : pip install anthropic"
        ) from exc

    client = anthropic.Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])

    # Claude tool schema uses "input_schema" instead of "parameters"
    claude_tools = [
        {
            "name": t["name"],
            "description": t["description"],
            "input_schema": t["parameters"],
        }
        for t in tools
    ]

    # Separate system prompt from conversation messages
    system = next(
        (m["content"] for m in messages if m["role"] == "system"), ""
    )
    conv_messages = [m for m in messages if m["role"] != "system"]

    while True:
        response = client.messages.create(
            model=model,
            max_tokens=4096,
            system=system,
            messages=conv_messages,
            tools=claude_tools,
        )

        # Build assistant message dict
        content_blocks = []
        text_parts: list[str] = []
        tool_uses: list[Any] = []

        for block in response.content:
            if block.type == "text":
                text_parts.append(block.text)
                content_blocks.append({"type": "text", "text": block.text})
            elif block.type == "tool_use":
                tool_uses.append(block)
                content_blocks.append(
                    {
                        "type": "tool_use",
                        "id": block.id,
                        "name": block.name,
                        "input": block.input,
                    }
                )

        conv_messages.append({"role": "assistant", "content": content_blocks})

        if response.stop_reason == "tool_use":
            # Execute tools and append results
            tool_results = []
            for tu in tool_uses:
                result = dispatch_tool(tu.name, tu.input)
                tool_results.append(
                    {
                        "type": "tool_result",
                        "tool_use_id": tu.id,
                        "content": result,
                    }
                )
            conv_messages.append({"role": "user", "content": tool_results})
        else:
            # Rebuild full messages list (system + conversation)
            updated = [m for m in messages if m["role"] == "system"] + conv_messages
            return "\n".join(text_parts), updated


# ---------------------------------------------------------------------------
# Public agent class
# ---------------------------------------------------------------------------

class KidRichAdvisor:
    """
    Multi-turn AI financial advisor for children's capital (French).

    Automatically selects the LLM provider based on the ``LLM_PROVIDER``
    environment variable (``"openai"`` or ``"claude"``).

    Example::

        advisor = KidRichAdvisor()
        reply = advisor.chat("Quel est le meilleur placement pour mon enfant ?")
    """

    def __init__(
        self,
        provider: str | None = None,
        model: str | None = None,
        banking_summary: dict[str, Any] | None = None,
    ) -> None:
        """
        Args:
            provider: ``"openai"`` or ``"claude"``. Defaults to the
                ``LLM_PROVIDER`` env variable (fallback: ``"openai"``).
            model: Model name override. Defaults to ``OPENAI_MODEL`` or
                ``ANTHROPIC_MODEL`` environment variables.
            banking_summary: Pre-fetched open banking data dict (from
                :func:`~src.banking.client.get_banking_summary`).
                When provided, injected into the system context.
        """
        self.provider = (
            provider or os.getenv("LLM_PROVIDER", "openai")
        ).lower()

        if self.provider == "openai":
            self.model = model or os.getenv("OPENAI_MODEL", "gpt-4o")
        elif self.provider == "claude":
            self.model = model or os.getenv("ANTHROPIC_MODEL", "claude-opus-4-5")
        else:
            raise ValueError(
                f"Fournisseur LLM non reconnu : '{self.provider}'. "
                "Valeurs acceptées : 'openai', 'claude'."
            )

        # Build initial message list with system prompt
        system_content = SYSTEM_PROMPT
        if banking_summary:
            system_content += (
                "\n\n### Données open banking disponibles\n"
                + json.dumps(banking_summary, ensure_ascii=False, indent=2)
            )

        self._messages: list[dict[str, Any]] = [
            {"role": "system", "content": system_content}
        ]

    # ------------------------------------------------------------------ chat

    def chat(self, user_message: str) -> str:
        """
        Send a user message and return the assistant's reply.

        Maintains the full conversation history across calls so context
        is preserved in a multi-turn session.

        Args:
            user_message: The user's input text (in French or English).

        Returns:
            The assistant's reply as a plain string.
        """
        self._messages.append({"role": "user", "content": user_message})

        if self.provider == "openai":
            reply, self._messages = _openai_chat(
                self._messages, self.model, TOOLS
            )
        else:
            reply, self._messages = _claude_chat(
                self._messages, self.model, TOOLS
            )

        return reply

    def reset(self) -> None:
        """Clear conversation history (keeps the system prompt)."""
        self._messages = [self._messages[0]]

    @property
    def history(self) -> list[dict[str, Any]]:
        """Return a copy of the current conversation history."""
        return list(self._messages)
