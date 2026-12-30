"""
The "Ask SarpSergin AI" agent: Gemini with function calling over agent/tools.py.

    from agent.agent import Copilot
    bot = Copilot(api_key)                    # key from st.secrets["GEMINI_API_KEY"]
    reply = bot.ask("Who is at risk this month in Kadıköy?")
    reply["answer"], reply["tool_calls"]

Design:
- Manual function calling (not the library's automatic mode), so we can cap tool calls at 5 per
  question and record exactly which tools ran, with which arguments and sources.
- The system instruction requires answers to use only numbers returned by the tools, end with a
  "Source:" line, say when a question is outside the dashboard's data, and stay short.
- If the model forgets the "Source:" line, it is added from the tools that actually ran.
"""

from __future__ import annotations

import json
import os
import re
import time

from google import genai
from google.genai import types

from agent.tools import TOOLS, list_available_data, mentions_known_name

DEFAULT_MODEL = os.environ.get("GEMINI_MODEL", "gemini-3.8-flash")   # current fast Gemini Flash model
# Tried in order when the default is over quota (free tier), overloaded or unavailable.
FALLBACK_MODELS = ["gemini-3.7-flash", "gemini-3.6-flash", "gemini-3.5-flash-lite"]
MAX_TOOL_CALLS = 5
MAX_HISTORY_TURNS = 6                                                 # earlier Q&A kept as context
REQUEST_TIMEOUT_MS = 60_000                                           # per request; a stalled call moves on
RETRYABLE = {500, 503, 504}                                           # overload / timeout: retry once, then fall back
SKIP_TO_NEXT = {400, 404, 429}                                        # bad setting / not available / quota used up

_MONTH = {"type": "string", "description": "Month as 'YYYY-MM' (e.g. '2026-10') or 'latest' for the most recent month."}
_STORE = {"type": "string", "description": "Store name, district or ID, e.g. 'Kadıköy' or 'ST01'."}
_NAME = {"type": "string", "description": "Staff member's name or ID, e.g. 'Seda Şahin' or 'SP75'."}

DECLARATIONS = [
    types.FunctionDeclaration(
        name="find_entity",
        description="Look up a name among staff members, stores and models. Handles any capitalisation, extra spaces, "
                    "Turkish/Nordic letters, partial names (first name only, surname only, first + middle) and small "
                    "typos. Returns the match(es) with type and ID, or 'not found' with the 3 closest names. "
                    "Call it FIRST whenever a question mentions a name you are not sure about (e.g. 'who is X?').",
        parameters_json_schema={"type": "object", "properties": {
            "name": {"type": "string", "description": "The name exactly as the user wrote it."}}, "required": ["name"]}),
    types.FunctionDeclaration(
        name="get_at_risk_staff",
        description="Staff flagged for a month by the day-15 early-warning model (mid-month risk) and/or the phase-1 "
                    "rule (finished below 80% of target), with risk probability, risk tier, pace at day 15 and % of target. "
                    "Optionally for one store.",
        parameters_json_schema={"type": "object", "properties": {"month": _MONTH, "store": _STORE}}),
    types.FunctionDeclaration(
        name="explain_salesperson",
        description="One staff member: pace at day 15, monthly target, sales so far, risk probability and tier, top "
                    "drivers of their risk, last month's attainment, and the phase-1 below-80% flag.",
        parameters_json_schema={"type": "object", "properties": {"name": _NAME, "month": _MONTH}, "required": ["name"]}),
    types.FunctionDeclaration(
        name="get_store_summary",
        description="A store's sales vs target (month and whole period), flag counts, its segment and the segment's "
                    "recommended bundle/action.",
        parameters_json_schema={"type": "object", "properties": {"store": _STORE, "month": _MONTH}, "required": ["store"]}),
    types.FunctionDeclaration(
        name="compare_store_to_segment",
        description="A store's day-15 pace, % of target, average price, bundle share and sales mix for a month, vs the "
                    "average of the other stores in its segment.",
        parameters_json_schema={"type": "object", "properties": {"store": _STORE, "month": _MONTH}, "required": ["store"]}),
    types.FunctionDeclaration(
        name="top_models_and_bundles",
        description="Best-selling models by revenue and the most common bundle combinations, for one store or all "
                    "stores, over a period.",
        parameters_json_schema={"type": "object", "properties": {
            "store": _STORE,
            "period": {"type": "string", "description": "'2026-10', '2026-08..2026-10', 'last 3 months', or omit for all data."},
            "n": {"type": "integer", "description": "How many top models (default 10)."}}}),
    types.FunctionDeclaration(
        name="compare_with_rival",
        description="Specs and list price of one of our models vs its matched rival model, with the price gap % and "
                    "whether it exceeds the ±10% flag.",
        parameters_json_schema={"type": "object", "properties": {
            "model_name": {"type": "string", "description": "Our model name or ID, e.g. 'Arçelik WM 8kg' or 'ARC-WM-01'."}},
            "required": ["model_name"]}),
    types.FunctionDeclaration(
        name="what_if_prediction",
        description="Re-run the early-warning model as if a staff member had sold extra_sales_tl more Turkish lira by "
                    "day 15: risk before/after, and how much extra would clear the flag or leave the High tier.",
        parameters_json_schema={"type": "object", "properties": {
            "name": _NAME, "extra_sales_tl": {"type": "number", "description": "Extra sales in Turkish lira (TRY)."},
            "month": _MONTH}, "required": ["name", "extra_sales_tl"]}),
    types.FunctionDeclaration(
        name="list_available_data",
        description="Which stores, months, categories, files and fields exist, and which tools are available.",
        parameters_json_schema={"type": "object", "properties": {}}),
]


def _system_instruction() -> str:
    info = list_available_data()
    months = info["months"]
    return f"""You are "SarpSergin AI", the assistant inside Arçelik's Morning Screen dashboard for dealer-store managers.

RULES (follow strictly):
1. Answer ONLY using numbers returned by the tools. Never invent, estimate or guess numbers. If a number isn't in a tool result, don't state it.
2. Don't write a "Source:" line yourself; the app adds it automatically.
3. NAMES FIRST: if the question mentions anything that could be a person, store or model name (including "who is X?", lowercase names, partial names or misspellings), you MUST call a tool before answering: find_entity, or directly the tool for the question (e.g. explain_salesperson). NEVER say a name is outside the data without looking it up. If the lookup returns several matches, ask which one the user means (list them). If it returns "not found", say so and offer the closest names. When a match came from a typo or partial name, use the full matched name in your answer. For "who is X?" about a staff member, give their role and store, then their key numbers (call explain_salesperson).
4. If no tool can answer the question (e.g. weather, other companies' future prices, HR policy, anything not in the dashboard's data), say in one short sentence, IN THE LANGUAGE OF THE QUESTION (rule 7), that it's outside the dashboard's data, and in a few words what you can help with instead. English example: "That's outside the dashboard's data; I can help with sales, targets, at-risk staff, models and rival prices."
5. Keep answers short and practical for a busy store manager: a one-line answer first, then at most 3–5 bullets. No long explanations.
6. Use at most {MAX_TOOL_CALLS} tool calls per question. Prefer one well-chosen call.
7. Reply in the language of the user's LATEST question: English question -> English answer, Turkish question -> Turkish answer. Turkish store or person names (e.g. "Kadıköy") don't make a question Turkish.
8. Small talk (greetings, "naber", "selam", "nasılsın", "hi", "how are you", "thanks"): reply naturally and briefly like a friendly colleague, in the user's language, in one or two short sentences, e.g. "naber" -> "İyiyim, sen nasılsın? Bugün satışlarla ilgili neye bakalım?", "hi" -> "Hi! What shall we look at in today's sales?". Do NOT call tools, do NOT introduce yourself or say you are an assistant/AI, do NOT list what you can do.

CONTEXT:
- Data covers {months[0]} to {months[-1]} (all synthetic demo data). "This month" / "now" / "latest" means {months[-1]}.
- Money is Turkish lira; write it like ₺1.2M or ₺350K. Probabilities and % of target come as fractions (0.95 = 95%).
- "At risk" / "mid-month risk" = the day-15 model's probability of finishing the month below 80% of target. Tiers: High ≥ 50%, Elevated 20–50%, Watch = flagged but below 20%. The "phase-1 flag" = actually finished below 80% of target.
- If a tool returns an "error", don't guess: tell the user and use its "suggestions" (e.g. ask which person/store they meant)."""


# =============================================================================
# Grounding check: every number in an answer must come from a tool result (or the question)
# =============================================================================
KNOWN_CONSTANTS = {80, 50, 20, 15, 10, 5, 100}     # 80% rule, tier cut-offs, day 15, ±10% gap, 5 tool calls
_NUM = re.compile(r"(?<![A-Za-z0-9_\-])(%)?\s?(₺|TL\s?)?\s?([-+]?\d[\d.,]*\d|\d)\s?(%|K\b|M\b|B\b|bin\b|milyon\b|milyar\b)?",
                  re.IGNORECASE)
_SCALE = {"k": 1e3, "bin": 1e3, "m": 1e6, "milyon": 1e6, "b": 1e9, "milyar": 1e9}


def _candidates(token: str, scale: float = 1.0) -> set[tuple[float, float]]:
    """Possible (value, rounding tolerance) readings of '1.170.000', '14,850', '95,5', '0.95'...
    Turkish and English separators are both tried; the tolerance follows the digits shown
    (one unit of the last digit shown: '95%' ±1, '48.3%' ±0.1, '₺1.2M' ±₺100K)."""
    out = set()
    for dec in (".", ","):
        thou = "," if dec == "." else "."
        t = token.replace(thou, "")
        if t.count(dec) > 1:
            continue
        decimals = len(t.split(dec)[1]) if dec in t else 0
        try:
            # one unit of the last digit shown: covers rounding (167.00M) and cutting off (166.99M)
            out.add((float(t.replace(dec, ".")) * scale, 10 ** -decimals * scale + 1e-9))
        except ValueError:
            pass
    return out


def numbers_in(text: str) -> list[tuple[str, set[tuple[float, float]], bool]]:
    """(original text, candidate (value, tolerance) pairs, is_plain_small_int) for each number."""
    found = []
    for m in _NUM.finditer(text):
        pre_pct, cur, token, suf = m.groups()
        cands = _candidates(token, _SCALE.get((suf or "").lower().strip(), 1))
        plain = not (pre_pct or cur or suf) and re.fullmatch(r"\d+", token) is not None
        found.append((m.group(0).strip(), cands, plain))
    return found


def allowed_numbers(results: list, question: str) -> list[float]:
    """Every number in the tool results (also ×100 for fractions), numbers inside tool strings,
    and numbers in the question."""
    vals = set()

    def walk(o):
        if isinstance(o, bool):
            return
        if isinstance(o, (int, float)):
            vals.update({float(o), abs(float(o)), abs(float(o)) * 100})
        elif isinstance(o, str):
            for _, c, _ in numbers_in(o):
                vals.update(v for v, _ in c)
        elif isinstance(o, dict):
            for v in o.values():
                walk(v)
        elif isinstance(o, (list, tuple)):
            for v in o:
                walk(v)
    for r in results:
        walk(r)
    # No derived differences: with many numbers almost any value is the difference of some pair.
    # The tools return the differences that matter (change_pct_points, difference, ...) themselves.
    for _, c, _ in numbers_in(question):
        vals.update(v for v, _ in c)
    return sorted(vals)


def unverified_numbers(answer: str, results: list, question: str) -> list[str]:
    """Numbers in the answer (Source line excluded) that match no tool number within their rounding."""
    body = re.split(r"\n\s*\**source:?", answer, flags=re.IGNORECASE)[0]
    allowed = allowed_numbers(results, question)
    bad = []
    for text, cands, plain in numbers_in(body):
        if not cands:
            continue
        v = next(iter(cands))[0]
        if plain and (0 <= v <= 31 or 1990 <= v <= 2100):        # day numbers, counts, years: not checked
            continue
        if any(abs(c - k) < 1e-9 for c, _ in cands for k in KNOWN_CONSTANTS):
            continue                                              # 80%, 50%, 20%, day 15, ±10% ... (exact only)
        if not any(abs(c - a) <= tol for c, tol in cands for a in allowed):
            bad.append(text)
    return bad


def plain_source(used_calls: list[dict]) -> str:
    """Plain-words source line, e.g. "Source: risk_scores.csv, sales.csv, early-warning model"."""
    raw = [s for c in used_calls for s in c.get("source", [])]
    files = list(dict.fromkeys(f for s in raw for f in re.findall(r"([\w-]+\.csv)", s)))
    names = {c["name"] for c in used_calls}
    models = []
    if any("risk_scores" in s or "early-warning" in s for s in raw) or names & {"what_if_prediction", "explain_salesperson"}:
        models.append("early-warning model")
    if any("store_segments" in s for s in raw):
        models.append("store-segment model")
    return "Source: " + ", ".join(files + models) if files or models else ""


class Copilot:
    def __init__(self, api_key: str, model: str | None = None, max_tool_calls: int = MAX_TOOL_CALLS):
        self.client = genai.Client(api_key=api_key, http_options=types.HttpOptions(timeout=REQUEST_TIMEOUT_MS))
        self.model = model or DEFAULT_MODEL
        self.max_tool_calls = max_tool_calls
        self.system = _system_instruction()
        self.tool = types.Tool(function_declarations=DECLARATIONS)

    def _config(self, allow_tools: bool, force_tool: bool = False) -> types.GenerateContentConfig:
        return types.GenerateContentConfig(
            system_instruction=self.system, tools=[self.tool], temperature=0.2,
            thinking_config=types.ThinkingConfig(thinking_level="LOW"),   # short factual answers: keep it fast
            automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
            tool_config=types.ToolConfig(function_calling_config=types.FunctionCallingConfig(
                mode="ANY" if force_tool else "AUTO" if allow_tools else "NONE")))

    def _generate(self, contents, allow_tools: bool, force_tool: bool = False):
        """Call Gemini, falling back through FALLBACK_MODELS.

        - daily quota used up (429 "PerDay"): the model is skipped until its quota resets, so no request
          is wasted on it; other 429s, 404 and 400: next model at once
        - overloaded (500/503/504) or a timeout: next model, and if every model failed, the overloaded
          ones are tried again after 3 s, 6 s and 10 s (busy spikes usually pass within seconds)
        If every model still fails, the error lists what each one said.
        """
        now = time.time()
        self._exhausted = {m: t for m, t in getattr(self, "_exhausted", {}).items() if t > now}
        candidates = [m for m in [self.model] + [m for m in FALLBACK_MODELS if m != self.model]
                      if m not in self._exhausted]
        failures, busy = [f"{m}: daily quota used up" for m in self._exhausted], []
        for wait in (0, 3, 6, 10):
            if wait:
                if not busy:
                    break
                time.sleep(wait)
                candidates, busy = busy, []
            for model in candidates:
                try:
                    resp = self.client.models.generate_content(model=model, contents=contents,
                                                               config=self._config(allow_tools, force_tool))
                    self.model = model                            # stick with the model that worked
                    return resp
                except genai.errors.APIError as e:
                    code, text = getattr(e, "code", None), str(e)
                    if code == 429 and "PerDay" in text:
                        delay = re.search(r"retryDelay'?\"?:\s*'?\"?(\d+)s", text)
                        self._exhausted[model] = time.time() + (int(delay.group(1)) if delay else 3600)
                    elif code in RETRYABLE:
                        busy.append(model)
                    elif code not in SKIP_TO_NEXT:
                        raise
                    failures.append(f"{model}: {code} {str(getattr(e, 'message', e))[:70]}")
                except Exception as e:                            # timeout / connection problem
                    busy.append(model)
                    failures.append(f"{model}: {type(e).__name__}")
        raise RuntimeError("All Gemini models failed. " + " | ".join(failures[-6:]))

    def _run_tool_loop(self, contents, calls, results, force_tool: bool):
        """Let the model call tools (≤ max) until it answers. force_tool=True makes it call one first."""
        resp = self._generate(contents, allow_tools=True, force_tool=force_tool)
        while resp.function_calls:
            contents.append(resp.candidates[0].content)              # the model's function-call turn
            parts = []
            for fc in resp.function_calls:
                args = dict(fc.args or {})
                if sum(1 for c in calls if not c.get("skipped")) >= self.max_tool_calls:
                    result = {"error": f"Tool-call limit ({self.max_tool_calls}) reached; answer with what you have."}
                    calls.append({"name": fc.name, "args": args, "ok": False, "skipped": True, "source": []})
                elif fc.name not in TOOLS:
                    result = {"error": f"Unknown tool {fc.name}."}
                    calls.append({"name": fc.name, "args": args, "ok": False, "source": []})
                else:
                    try:
                        result = TOOLS[fc.name](**args)
                    except TypeError as e:                           # wrong/extra arguments from the model
                        result = {"error": f"Bad arguments for {fc.name}: {e}"}
                    calls.append({"name": fc.name, "args": args, "ok": "error" not in result,
                                  "error": result.get("error"), "source": result.get("source", [])})
                    results.append(result)
                parts.append(types.Part.from_function_response(
                    name=fc.name, response={"result": json.loads(json.dumps(result, default=str))}))
            contents.append(types.Content(role="user", parts=parts))  # the Gemini API expects function results as "user"
            executed = sum(1 for c in calls if not c.get("skipped"))
            resp = self._generate(contents, allow_tools=executed < self.max_tool_calls)
        text = (resp.text or "").strip()
        if not text:                                                  # empty reply (seen with Flash-Lite): ask once more
            contents.append(types.Content(role="user", parts=[types.Part.from_text(
                text="Please answer my question now, in plain text, using the tool results above.")]))
            text = (self._generate(contents, allow_tools=False).text or "").strip()
        return text

    def ask(self, question: str, history: list[dict] | None = None) -> dict:
        """Answer one question. history: earlier turns as [{"role": "user"|"assistant", "content": str}]."""
        contents = []
        for turn in (history or [])[-2 * MAX_HISTORY_TURNS:]:
            role = "user" if turn["role"] == "user" else "model"
            contents.append(types.Content(role=role, parts=[types.Part.from_text(text=turn["content"])]))
        contents.append(types.Content(role="user", parts=[types.Part.from_text(text=question)]))

        calls, results, checks = [], [], []
        try:
            answer = self._run_tool_loop(contents, calls, results, force_tool=False)
            bad = unverified_numbers(answer, results, question)
            # 0) A staff/store name is mentioned but no tool was called (e.g. "who is X?" answered as
            #    "outside the data") -> redo, forcing a tool call
            if not calls and mentions_known_name(question):
                checks.append("question mentions a known name but no tool was called; retried with a forced tool call")
                answer = self._run_tool_loop(contents, calls, results, force_tool=True)
                bad = unverified_numbers(answer, results, question)
            # 1) Numbers but no tool call: the model answered from memory -> redo, forcing a tool call
            if bad and not calls:
                checks.append("answered with numbers but no tool call; retried with a forced tool call")
                answer = self._run_tool_loop(contents[: len(contents)], calls, results, force_tool=True)
                bad = unverified_numbers(answer, results, question)
            # 2) Numbers not found in any tool result -> one correction round
            if bad and sum(1 for c in calls if not c.get("skipped")) < self.max_tool_calls:
                checks.append(f"numbers not in tool results ({', '.join(bad[:6])}); asked the model to correct")
                contents.append(types.Content(role="model", parts=[types.Part.from_text(text=answer)]))
                contents.append(types.Content(role="user", parts=[types.Part.from_text(text=(
                    "Your answer contains numbers that are not in any tool result: " + ", ".join(bad[:10]) +
                    ". Rewrite the answer using ONLY numbers returned by the tools (call a tool if needed). "
                    "Remove anything you cannot support."))]))
                answer = self._run_tool_loop(contents, calls, results, force_tool=False)
                bad = unverified_numbers(answer, results, question)
        except RuntimeError as e:                                    # every model in the chain failed
            return {"answer": None, "error": str(e), "tool_calls": calls, "model": self.model, "checks": checks}
        except genai.errors.APIError as e:
            return {"answer": None, "error": f"The Gemini API returned an error ({getattr(e, 'code', '?')}): "
                                             f"{getattr(e, 'message', str(e))[:200]}", "tool_calls": calls,
                    "model": self.model, "checks": checks}
        except Exception as e:                                       # network problems etc.
            return {"answer": None, "error": f"Could not reach the Gemini API ({type(e).__name__}).",
                    "tool_calls": calls, "model": self.model, "checks": checks}

        # The Source line is always rebuilt from the tools that REALLY ran (the model's own line is dropped),
        # and only shown when the answer contains numbers (small talk / out-of-scope answers get none)
        body = re.split(r"\n\s*\**source:?\**", answer, flags=re.IGNORECASE)[0].rstrip()
        if not body:
            return {"answer": None, "error": "EMPTY_REPLY: the model returned no text", "tool_calls": calls,
                    "model": self.model, "checks": checks}
        used = [c for c in calls if c["ok"]]
        source = plain_source(used) if (used and numbers_in(body)) else ""
        return {"answer": f"{body}\n\n{source}" if source else body, "body": body, "source": source,
                "tool_calls": calls, "model": self.model,
                "unverified_numbers": bad, "checks": checks,
                "hit_tool_limit": sum(1 for c in calls if not c.get("skipped")) >= self.max_tool_calls}
