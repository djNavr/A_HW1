"""
HW1 – volání LLM API s nástrojem (tool use).

Skript:
  1. pošle dotaz uživatele do LLM (Claude) spolu s popisem dostupných nástrojů,
  2. když model požádá o nástroj, skript ho lokálně spustí (např. kalkulačku),
  3. výsledek nástroje vrátí zpět LLM,
  4. model z výsledku sestaví finální odpověď.

Spuštění:
    export ANTHROPIC_API_KEY="sk-ant-..."
    python main.py "Kolik je (1234 * 5678) / 3 a kolik je druhá odmocnina z výsledku?"
"""

import ast
import json
import math
import operator
import sys
from datetime import datetime
from zoneinfo import ZoneInfo

import anthropic

MODEL = "claude-opus-5-5"

# ---------------------------------------------------------------------------
# 1) Implementace nástrojů (běží lokálně v Pythonu)
# ---------------------------------------------------------------------------

_BIN_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_UNARY_OPS = {ast.UAdd: operator.pos, ast.USub: operator.neg}
_FUNCS = {
    "sqrt": math.sqrt,
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "log": math.log,
    "log10": math.log10,
    "exp": math.exp,
    "abs": abs,
    "round": round,
}
_CONSTS = {"pi": math.pi, "e": math.e}


def _eval_node(node):
    """Bezpečné vyhodnocení AST – žádné eval(), povoleny jen matematické operace."""
    if isinstance(node, ast.Expression):
        return _eval_node(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _BIN_OPS:
        left, right = _eval_node(node.left), _eval_node(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > 1000:
            raise ValueError("Exponent je příliš velký.")
        return _BIN_OPS[type(node.op)](left, right)
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
        return _UNARY_OPS[type(node.op)](_eval_node(node.operand))
    if isinstance(node, ast.Name) and node.id in _CONSTS:
        return _CONSTS[node.id]
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id in _FUNCS
        and not node.keywords
    ):
        return _FUNCS[node.func.id](*[_eval_node(a) for a in node.args])
    raise ValueError(f"Nepovolený výraz: {ast.dump(node)}")


def calculate(expression: str) -> str:
    """Vyhodnotí matematický výraz a vrátí výsledek jako text."""
    tree = ast.parse(expression, mode="eval")
    return str(_eval_node(tree))


def get_current_datetime(timezone: str = "Europe/Prague") -> str:
    """Vrátí aktuální datum a čas v zadané časové zóně."""
    now = datetime.now(ZoneInfo(timezone))
    return now.strftime("%Y-%m-%d %H:%M:%S %Z (%A)")


# Mapování jméno nástroje -> Python funkce
TOOL_FUNCTIONS = {
    "calculate": calculate,
    "get_current_datetime": get_current_datetime,
}

# ---------------------------------------------------------------------------
# 2) Popis nástrojů pro LLM (JSON Schema)
# ---------------------------------------------------------------------------

TOOLS = [
    {
        "name": "calculate",
        "description": (
            "Přesně vyhodnotí matematický výraz. Použij vždy, když je potřeba "
            "cokoli spočítat. Podporuje + - * / // % **, závorky, konstanty pi, e "
            "a funkce sqrt, sin, cos, tan, log, log10, exp, abs, round."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "expression": {
                    "type": "string",
                    "description": "Výraz v syntaxi Pythonu, např. '(1234 * 5678) / 3' nebo 'sqrt(2)'.",
                }
            },
            "required": ["expression"],
            "additionalProperties": False,
        },
        "strict": True,
    },
    {
        "name": "get_current_datetime",
        "description": "Vrátí aktuální datum a čas. Použij, když se uživatel ptá na dnešní datum nebo čas.",
        "input_schema": {
            "type": "object",
            "properties": {
                "timezone": {
                    "type": "string",
                    "description": "IANA časová zóna, např. 'Europe/Prague'.",
                }
            },
            "required": ["timezone"],
            "additionalProperties": False,
        },
        "strict": True,
    },
]


def run_tool(name: str, tool_input: dict):
    """Spustí nástroj a vrátí (výsledek, je_chyba)."""
    func = TOOL_FUNCTIONS.get(name)
    if func is None:
        return f"Neznámý nástroj: {name}", True
    try:
        return func(**tool_input), False
    except Exception as exc:  # chybu vrátíme modelu, ať ji může opravit
        return f"Chyba: {exc}", True


# ---------------------------------------------------------------------------
# 3) Smyčka: LLM -> nástroj -> výsledek zpět do LLM -> ... -> finální odpověď
# ---------------------------------------------------------------------------


def ask(question: str, max_rounds: int = 10) -> str:
    client = anthropic.Anthropic()  # klíč se načte z ANTHROPIC_API_KEY
    messages = [{"role": "user", "content": question}]

    for _ in range(max_rounds):
        response = client.messages.create(
            model=MODEL,
            max_tokens=16000,
            system="Jsi užitečný asistent. Odpovídej česky. Na výpočty vždy použij nástroj calculate.",
            tools=TOOLS,
            messages=messages,
        )

        if response.stop_reason == "refusal":
            return "Model odmítl na dotaz odpovědět."

        # Model už nástroj nepotřebuje -> máme finální odpověď
        if response.stop_reason != "tool_use":
            return "".join(b.text for b in response.content if b.type == "text")

        # Odpověď modelu (včetně tool_use bloků) přidáme do historie
        messages.append({"role": "assistant", "content": response.content})

        # Spustíme všechny požadované nástroje a výsledky pošleme zpět v JEDNÉ zprávě
        tool_results = []
        for block in response.content:
            if block.type != "tool_use":
                continue
            result, is_error = run_tool(block.name, block.input)
            print(f"[nástroj] {block.name}({json.dumps(block.input, ensure_ascii=False)}) -> {result}")
            tool_results.append(
                {
                    "type": "tool_result",
                    "tool_use_id": block.id,
                    "content": str(result),
                    "is_error": is_error,
                }
            )
        messages.append({"role": "user", "content": tool_results})

    return "Překročen maximální počet kol volání nástrojů."


def main():
    question = " ".join(sys.argv[1:]) or (
        "Kolik je (1234 * 5678) / 3 a jaká je druhá odmocnina z výsledku? "
        "A jaký je dnes den v Praze?"
    )
    print(f"Dotaz: {question}\n")
    try:
        answer = ask(question)
    except anthropic.AuthenticationError:
        sys.exit("Chybí nebo je neplatný ANTHROPIC_API_KEY.")
    except anthropic.RateLimitError:
        sys.exit("Překročen limit požadavků, zkus to za chvíli.")
    except anthropic.APIStatusError as exc:
        sys.exit(f"Chyba API ({exc.status_code}): {exc.message}")
    except anthropic.APIConnectionError:
        sys.exit("Nepodařilo se připojit k API.")
    print(f"\nOdpověď LLM:\n{answer}")


if __name__ == "__main__":
    main()
