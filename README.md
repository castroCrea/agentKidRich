# 🏦 agentKidRich

**KidRich Advisor** – Conseiller financier IA en français, spécialisé dans la constitution du capital enfant et l'optimisation successorale.

Compatible avec **OpenAI (GPT-4o, …)** et **Anthropic Claude (claude-opus-4-5, …)**.

---

## Fonctionnalités

| Domaine | Capacité |
|---|---|
| **Capital enfant** | Projections Livret A et comparaisons avec des portefeuilles alternatifs (ETF, assurance-vie UC, etc.) |
| **Épargne mensuelle** | Évalue la capacité d'investissement après constitution du fonds d'urgence |
| **Succession** | Calcule les droits de succession français et génère des conseils d'optimisation (donations, assurance-vie, PER, démembrement) |
| **Open Banking** | Connecte les comptes bancaires du parent *et* de l'enfant via l'API [Bridge by Bankin'](https://docs.bridgeapi.io) (PSD2) |
| **Multi-LLM** | Bascule entre OpenAI et Claude sans changer le code métier |

---

## Architecture

```
agentKidRich/
├── main.py                  # CLI interactive
├── requirements.txt
├── .env.example             # Variables d'environnement à configurer
├── src/
│   ├── agent.py             # KidRichAdvisor – classe principale (multi-LLM)
│   ├── tools/
│   │   └── financial.py     # Outils financiers exposés comme tool-calls LLM
│   └── banking/
│       └── client.py        # Intégration open banking (Bridge API + mock)
└── tests/
    ├── test_agent.py
    ├── test_banking.py
    └── test_financial_tools.py
```

### Flux d'une requête

```
Utilisateur
    │
    ▼
KidRichAdvisor.chat()
    │
    ├──► OpenAI GPT-4o  ──► tool_call ?  ──► dispatch_tool()  ──► résultat JSON
    │                                                               │
    └──► Anthropic Claude ◄──────────────────────────────────────┘
    │
    ▼
Réponse en français
```

---

## Installation

```bash
# 1. Cloner le dépôt
git clone https://github.com/castroCrea/agentKidRich.git
cd agentKidRich

# 2. Créer et activer un environnement virtuel
python -m venv .venv
source .venv/bin/activate   # Windows : .venv\Scripts\activate

# 3. Installer les dépendances
pip install -r requirements.txt

# 4. Configurer l'environnement
cp .env.example .env
# Éditez .env avec vos clés API
```

---

## Configuration (`.env`)

```ini
# Fournisseur LLM : "openai" ou "claude"
LLM_PROVIDER=openai

# OpenAI
OPENAI_API_KEY=sk-...
OPENAI_MODEL=gpt-4o

# Anthropic / Claude
ANTHROPIC_API_KEY=sk-ant-...
ANTHROPIC_MODEL=claude-opus-4-5

# Open Banking – Bridge by Bankin' (optionnel)
BRIDGE_CLIENT_ID=...
BRIDGE_CLIENT_SECRET=...
OPEN_BANKING_ENABLED=true
```

---

## Utilisation

### CLI interactive

```bash
# Avec OpenAI (défaut)
python main.py

# Avec Claude
python main.py --provider claude

# Avec les données open banking (mock si OPEN_BANKING_ENABLED=false)
python main.py --banking

# Exemple de session
Vous : Je gagne 4 500 € net par mois, j'ai deux enfants. Comment investir 200 € par mois pour eux ?
KidRich Advisor : ...
```

### Intégration Python

```python
from src.agent import KidRichAdvisor

# Avec OpenAI
advisor = KidRichAdvisor(provider="openai")
reply = advisor.chat("Combien aurai-je sur le Livret A de mon enfant si je verse 150 € par mois pendant 18 ans ?")
print(reply)

# Avec Claude
advisor = KidRichAdvisor(provider="claude")
reply = advisor.chat("Quels sont mes droits de succession si je transmets 400 000 € à mes deux enfants ?")
print(reply)

# Avec données open banking
from src.banking.client import get_banking_summary

summary = get_banking_summary(parent_token="<token_oauth>", child_token="<token_enfant>")
advisor = KidRichAdvisor(banking_summary=summary.to_dict())
reply = advisor.chat("Analyse mes comptes et dis-moi combien je peux investir pour mon enfant.")
print(reply)
```

---

## Open Banking

L'intégration utilise **Bridge by Bankin'** (API PSD2 conforme DSP2).

1. L'utilisateur complète le flux OAuth Bridge pour connecter sa banque.
2. Le token d'accès est passé à `get_banking_summary()`.
3. Les soldes et transactions sont injectés dans le contexte système du LLM.
4. Le conseiller peut ainsi personnaliser ses recommandations en fonction des revenus et dépenses réels.

En l'absence de credentials (`OPEN_BANKING_ENABLED=false`), un jeu de données de démonstration réaliste est utilisé automatiquement.

---

## Outils financiers disponibles (tool-calls LLM)

| Outil | Description |
|---|---|
| `livret_a_projection` | Capital final Livret A avec versements mensuels réguliers |
| `compare_investment_strategies` | Livret A vs portefeuille alternatif (ETF, assurance-vie) |
| `inheritance_tax_estimate` | Droits de succession + conseils d'optimisation fiscale |
| `monthly_savings_capacity` | Capacité d'investissement mensuel après fonds d'urgence |

---

## Tests

```bash
pip install pytest
python -m pytest tests/ -v
```

Les tests ne nécessitent **aucune clé API** : les appels LLM sont mockés et l'open banking est en mode démonstration.

---

## Disclaimer

> Les informations fournies par KidRich Advisor sont à titre **indicatif uniquement** et ne constituent pas un conseil en investissement ou en gestion de patrimoine au sens juridique. Consultez un conseiller en gestion de patrimoine (CGP) agréé AMF pour tout acte patrimonial significatif.