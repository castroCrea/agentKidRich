"""
Tests for the KidRichAdvisor agent class.

These tests mock the LLM API calls so no real API keys are required.
"""

from __future__ import annotations

import json
from unittest.mock import MagicMock, patch

import pytest

from src.agent import KidRichAdvisor, SYSTEM_PROMPT


class TestKidRichAdvisorInit:
    def test_default_provider_openai(self, monkeypatch):
        monkeypatch.setenv("LLM_PROVIDER", "openai")
        monkeypatch.setenv("OPENAI_API_KEY", "test-key")
        advisor = KidRichAdvisor()
        assert advisor.provider == "openai"

    def test_provider_claude(self, monkeypatch):
        monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
        advisor = KidRichAdvisor(provider="claude")
        assert advisor.provider == "claude"

    def test_invalid_provider_raises(self):
        with pytest.raises(ValueError, match="non reconnu"):
            KidRichAdvisor(provider="gemini")

    def test_initial_history_has_system_prompt(self, monkeypatch):
        monkeypatch.setenv("LLM_PROVIDER", "openai")
        advisor = KidRichAdvisor()
        assert advisor.history[0]["role"] == "system"
        assert "KidRich Advisor" in advisor.history[0]["content"]

    def test_banking_summary_injected_in_system(self, monkeypatch):
        monkeypatch.setenv("LLM_PROVIDER", "openai")
        banking = {"total_balance": 5000.0}
        advisor = KidRichAdvisor(banking_summary=banking)
        system_content = advisor.history[0]["content"]
        assert "open banking" in system_content.lower()
        assert "5000" in system_content

    def test_reset_clears_history(self, monkeypatch):
        monkeypatch.setenv("LLM_PROVIDER", "openai")
        advisor = KidRichAdvisor()
        advisor._messages.append({"role": "user", "content": "test"})
        assert len(advisor.history) == 2
        advisor.reset()
        assert len(advisor.history) == 1
        assert advisor.history[0]["role"] == "system"


class TestKidRichAdvisorChatOpenAI:
    """Mock OpenAI responses to test the chat flow without real API calls."""

    def _make_mock_response(self, content: str):
        """Build a mock OpenAI completion response."""
        choice = MagicMock()
        choice.finish_reason = "stop"
        choice.message.content = content
        choice.message.tool_calls = None
        choice.message.model_dump.return_value = {
            "role": "assistant",
            "content": content,
        }
        response = MagicMock()
        response.choices = [choice]
        return response

    def test_chat_simple_response(self, monkeypatch):
        monkeypatch.setenv("LLM_PROVIDER", "openai")
        monkeypatch.setenv("OPENAI_API_KEY", "test-key")

        mock_response = self._make_mock_response(
            "Bonjour ! Je suis KidRich Advisor."
        )

        with patch("openai.OpenAI") as mock_openai_cls:
            mock_client = MagicMock()
            mock_openai_cls.return_value = mock_client
            mock_client.chat.completions.create.return_value = mock_response

            advisor = KidRichAdvisor(provider="openai")
            reply = advisor.chat("Bonjour")

        assert "Bonjour" in reply
        assert len(advisor.history) == 3  # system + user + assistant

    def test_chat_appends_user_message(self, monkeypatch):
        monkeypatch.setenv("LLM_PROVIDER", "openai")
        monkeypatch.setenv("OPENAI_API_KEY", "test-key")

        mock_response = self._make_mock_response("Réponse de test.")

        with patch("openai.OpenAI") as mock_openai_cls:
            mock_client = MagicMock()
            mock_openai_cls.return_value = mock_client
            mock_client.chat.completions.create.return_value = mock_response

            advisor = KidRichAdvisor(provider="openai")
            advisor.chat("Question 1")
            advisor.chat("Question 2")

        # system + user1 + assistant1 + user2 + assistant2
        assert len(advisor.history) == 5

    def test_chat_with_tool_call(self, monkeypatch):
        """Test that tool-call responses are handled and re-submitted."""
        monkeypatch.setenv("LLM_PROVIDER", "openai")
        monkeypatch.setenv("OPENAI_API_KEY", "test-key")

        # First response: requests a tool call
        tool_call = MagicMock()
        tool_call.id = "call_123"
        tool_call.function.name = "livret_a_projection"
        tool_call.function.arguments = json.dumps(
            {"monthly_deposit": 100, "years": 10}
        )

        tc_choice = MagicMock()
        tc_choice.finish_reason = "tool_calls"
        tc_choice.message.tool_calls = [tool_call]
        tc_choice.message.content = None
        tc_choice.message.model_dump.return_value = {
            "role": "assistant",
            "tool_calls": [
                {
                    "id": "call_123",
                    "function": {
                        "name": "livret_a_projection",
                        "arguments": json.dumps(
                            {"monthly_deposit": 100, "years": 10}
                        ),
                    },
                }
            ],
        }
        tc_response = MagicMock()
        tc_response.choices = [tc_choice]

        # Second response: final text after tool result
        final_response = self._make_mock_response(
            "Votre capital final sera d'environ 13 904 €."
        )

        with patch("openai.OpenAI") as mock_openai_cls:
            mock_client = MagicMock()
            mock_openai_cls.return_value = mock_client
            mock_client.chat.completions.create.side_effect = [
                tc_response,
                final_response,
            ]

            advisor = KidRichAdvisor(provider="openai")
            reply = advisor.chat("Combien aurai-je sur mon Livret A ?")

        assert "13 904" in reply or "capital" in reply.lower()


class TestSystemPromptContent:
    def test_system_prompt_mentions_livret_a(self):
        assert "Livret A" in SYSTEM_PROMPT

    def test_system_prompt_mentions_succession(self):
        assert "succession" in SYSTEM_PROMPT.lower()

    def test_system_prompt_in_french(self):
        assert "enfant" in SYSTEM_PROMPT

    def test_system_prompt_mentions_assurance_vie(self):
        assert "assurance-vie" in SYSTEM_PROMPT.lower()
