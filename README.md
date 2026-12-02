# A_HW1 – LLM API + nástroj (tool use)

Python skript, který zavolá LLM API (Claude od Anthropic), nechá model použít nástroj
(výpočetní funkci) a výsledek nástroje vrátí zpět LLM, které z něj sestaví odpověď.

## Jak to funguje

1. Skript pošle dotaz uživatele a popis nástrojů (JSON Schema) do LLM.
2. Model odpoví požadavkem `tool_use` (např. `calculate("(1234*5678)/3")`).
3. Skript nástroj spustí lokálně v Pythonu.
4. Výsledek pošle zpět modelu jako `tool_result`.
5. Kroky 2–4 se opakují, dokud model nevrátí finální textovou odpověď.

### Nástroje

| Nástroj | Popis |
|---|---|
| `calculate` | Bezpečná kalkulačka (parsuje výraz přes `ast`, nepoužívá `eval`) – `+ - * / // % **`, `sqrt`, `sin`, `log`, `pi`, … |
| `get_current_datetime` | Aktuální datum a čas v dané časové zóně |

## Spuštění

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
export ANTHROPIC_API_KEY="sk-ant-..."
python main.py "Kolik je (1234 * 5678) / 3 a jaká je druhá odmocnina z výsledku?"
```

Bez argumentu se použije výchozí ukázkový dotaz. Vyžaduje Python 3.9+.

## Ukázkový výstup

```
Dotaz: Kolik je (1234 * 5678) / 3 a jaká je druhá odmocnina z výsledku?

[nástroj] calculate({"expression": "(1234 * 5678) / 3"}) -> 2335550.6666666665
[nástroj] calculate({"expression": "sqrt(2335550.6666666665)"}) -> 1528.2508520091415

Odpověď LLM:
(1234 × 5678) / 3 ≈ 2 335 550,67 a druhá odmocnina z výsledku je přibližně 1 528,25.
```
