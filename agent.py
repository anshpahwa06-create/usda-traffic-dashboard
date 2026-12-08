"""Strategy agent for the USDA.gov analytics app.

Two modes:
* Built-in (default): answers from the project's result tables with transparent keyword routing.
  Works offline, needs no API key, and never states a number that is not in the data.
* Claude mode (optional): if ANTHROPIC_API_KEY is set (env var or Streamlit secret), the same facts are
  given to Claude as grounding and it writes the answer. Any failure falls back to the built-in mode.
"""
from __future__ import annotations

import json
import os
import re
from pathlib import Path

import pandas as pd

PROC = Path(__file__).resolve().parent
MODEL = "claude-sonnet-5-5"

SUGGESTIONS = [
    "How did you separate bots from real visitors?",
    "Which factors predict engagement most?",
    "Which profile should USDA serve first?",
    "What AI tool fits international visitors?",
    "Where is the friction on the Homepage?",
    "What are the limitations of this analysis?",
]


def pct(x, d=0):
    return f"{x * 100:.{d}f}%"


def num(x):
    x = float(x)
    return f"{x / 1e6:.1f}M" if x >= 1e6 else f"{x / 1e3:.0f}K" if x >= 1e3 else f"{x:.0f}"


class Facts:
    """Loads the result tables once and exposes them for both agent modes and the app."""

    def __init__(self, proc: Path = PROC):
        self.profiles = pd.read_csv(proc / "profiles.csv")
        self.friction = pd.read_csv(proc / "friction_map.csv")
        self.recs = pd.read_csv(proc / "recommendations.csv")
        self.pages = pd.read_csv(proc / "page_summary.csv")
        self.drivers = pd.read_csv(proc / "driver_ranking.csv")
        self.metrics = pd.read_csv(proc / "model_metrics.csv")
        self.coefs = pd.read_csv(proc / "glm_coefficients.csv")
        self.perm = pd.read_csv(proc / "permutation_importance_strict.csv")
        self.devices = pd.read_csv(proc / "device_engagement.csv")
        self.weekday = pd.read_csv(proc / "weekday_engagement.csv")
        self.meta = json.load(open(proc / "model_meta.json"))
        seg = pd.read_csv(proc / "segments_final.csv", usecols=["sessions", "engaged_sessions", "bot_like"])
        self.total_sessions = float(seg.sessions.sum())
        self.bot_sessions = float(seg[seg.bot_like].sessions.sum())
        self.eng_raw = float(seg.engaged_sessions.sum() / seg.sessions.sum())
        s = seg[~seg.bot_like]
        self.eng_screened = float(s.engaged_sessions.sum() / s.sessions.sum())

    # ---- compact text used to ground Claude and for the built-in answers
    def grounding_text(self) -> str:
        L = [f"Scope: 7 USDA.gov page extracts (Homepage, Press releases, Radio, Product of USA, Loans & grants, Veterans, Disaster resources), "
             f"8 Sep 2025 to 7 Sep 2026. Data are daily segment totals by page, country and device, not individual visitors. "
             f"No other USDA sites were in the data.",
             f"Scored sessions: {num(self.total_sessions)}; flagged bot-like: {num(self.bot_sessions)} ({pct(self.bot_sessions / self.total_sessions)}). "
             f"Engagement raw {pct(self.eng_raw, 1)}, screened {pct(self.eng_screened, 1)}.",
             "Bot screen: a page-day-country-device segment with 50+ sessions is flagged when 3 of 4 signals fire: average visit under 5 s; "
             "almost all new users (<5% returning); fewer than 4 events per session; volume 5x above the segment's median. "
             "None uses engagement. Cross-check: Isolation Forest isolates 88% of flagged sessions.",
             "Pages:"]
        for _, r in self.pages.iterrows():
            L.append(f"- {r.page}: {num(r.sessions)} sessions, {pct(r.bot_like_share)} flagged, engagement raw {pct(r.eng_raw, 1)} -> screened {pct(r.eng_screened, 1)}, exit {pct(r.exit_screened)}")
        L.append("Profiles (share of scored sessions, engaged rate, exit rate):")
        for _, r in self.profiles.iterrows():
            L.append(f"- {r.profile}: {pct(r.share_of_scored_sessions, 1)}, engaged {pct(r.eng_rate, 1)}, exit {pct(r.exit_rate)}. {r.description}")
        L.append("Ranked drivers (share of explained deviance, logistic model on screened data): " + "; ".join(
            f"{r['rank']}. {r.factor} {pct(r.share_of_explained)}" for _, r in self.drivers.iterrows()))
        m = self.metrics
        for sample in m["sample"].unique():
            sub = m[m["sample"] == sample]
            L.append(f"Validation ({sample}, train to 31 Mar 2026, test after): " + "; ".join(
                f"{r.model} R2 {r.r2:.2f} RMSE {r.rmse:.3f}" for _, r in sub.iterrows()))
        L.append("Underserved profile-by-page cells (engagement 5+ points below the page's screened average, 1,000+ sessions):")
        u = self.friction[self.friction.underserved].sort_values("opportunity_engaged_sessions", ascending=False)
        for _, r in u.iterrows():
            L.append(f"- {r.page} / {r.profile}: engaged {pct(r.eng_rate, 1)} vs page {pct(r.page_screened_eng, 1)} ({r.gap_pts:+.1f} pts); {num(r.sessions)} sessions; opportunity {num(r.opportunity_engaged_sessions)} engaged sessions")
        L.append("Recommendations (priority order):")
        for _, r in self.recs.sort_values("priority").iterrows():
            L.append(f"{int(r.priority)}. {r.profile} -> {r.action} (tool: {r.ai_tool}). Why: {r.rationale}")
        L.append("Limitations: segment-level data; no ground-truth bot labels; Radio country rows exceed the sheet total by 28%; "
                 "model confidence intervals are too narrow (dispersion about 80); Veterans and Product of USA have thin data; "
                 "recommendations are hypotheses to test, not proven effects; country effects partly reflect residual automation.")
        return "\n".join(L)


# ---------------------------------------------------------------- built-in agent
PAGE_ALIASES = {"homepage": "Homepage", "home page": "Homepage", "press": "Press releases", "radio": "Radio",
                "product of usa": "Product of USA", "usa": "Product of USA", "loan": "Loans & grants", "grant": "Loans & grants",
                "veteran": "Veterans", "disaster": "Disaster resources"}
PROFILE_ALIASES = {"mobile first": "US mobile, first-time", "first-time mobile": "US mobile, first-time", "us mobile, first": "US mobile, first-time",
                   "new mobile": "US mobile, first-time", "desktop first": "US desktop, first-time", "new desktop": "US desktop, first-time",
                   "returning mobile": "US mobile, returning", "mobile returning": "US mobile, returning",
                   "returning desktop": "US desktop, returning", "desktop returning": "US desktop, returning",
                   "international": "International visitors", "foreign": "International visitors", "abroad": "International visitors",
                   "automated traffic": "Automated traffic", "bot-like": "Automated traffic", "bot traffic": "Automated traffic"}


def _find(text, aliases):
    t = text.lower()
    for k, v in aliases.items():
        if k in t:
            return v
    return None


class StrategyAgent:
    def __init__(self, facts: Facts):
        self.f = facts

    # public API
    def answer(self, question: str, history: list[dict] | None = None, use_llm: bool = True) -> tuple[str, str]:
        """Return (answer, mode) where mode is 'claude' or 'built-in'."""
        key = os.environ.get("ANTHROPIC_API_KEY")
        if use_llm and key:
            try:
                return self._claude(question, history or [], key), "claude"
            except Exception:
                pass
        return self._builtin(question), "built-in"

    # ---- Claude mode
    def _claude(self, question, history, key):
        import anthropic
        client = anthropic.Anthropic(api_key=key)
        system = ("You are the strategy assistant for a USDA.gov web analytics project. Answer executives concisely using ONLY the facts below. "
                  "Never invent numbers. If the facts do not cover a question, say so. When recommending, name the profile, the page, the AI tool "
                  "or support action, and the evidence, and remind the user that recommendations are hypotheses to test. Plain language, no hype.\n\nFACTS\n"
                  + self.f.grounding_text())
        msgs = [{"role": h["role"], "content": h["content"]} for h in history[-6:]] + [{"role": "user", "content": question}]
        r = client.messages.create(model=MODEL, max_tokens=700, system=system, messages=msgs)
        return "".join(b.text for b in r.content if getattr(b, "text", None))

    # ---- built-in mode
    def _builtin(self, q: str) -> str:
        t = q.lower()
        f = self.f
        prof = _find(t, PROFILE_ALIASES)
        page = _find(t, PAGE_ALIASES)
        if re.search(r"limit|caveat|weakness|trust|reliab", t):
            return ("**Limitations**\n- Data are daily totals by page, country and device, so findings describe segments, not individual visitors.\n"
                    "- There are no confirmed bot labels; the screen is validated by consistency and sensitivity, not scored against truth.\n"
                    "- Radio country rows exceed the sheet total by 28%.\n- Model intervals are too narrow (dispersion about 80), so read effects as directional.\n"
                    "- Veterans and Product of USA have thin data. Country effects partly reflect residual automation.\n"
                    "- Recommendations are hypotheses to test, not proven effects.")
        if re.search(r"separat|filter|screen|detect|bots?\b|crawler|genuine|human", t) and not prof:
            return (f"**Bot screening.** A page-day-country-device segment with 50+ sessions is flagged when 3 of 4 signals fire: average visit under 5 seconds, "
                    f"almost all new users, fewer than 4 events per session, and volume 5x above its norm. None uses engagement, so engagement is an independent check. "
                    f"Result: {pct(f.bot_sessions / f.total_sessions)} of scored sessions ({num(f.bot_sessions)}) are flagged. Flagged Homepage sessions engage at 0.6% versus 57% for the rest. "
                    f"An Isolation Forest isolates 88% of flagged sessions. GA4 still counts about a quarter of flagged sessions as engaged, so raw engagement is not bot-proof.")
        if re.search(r"driver|factor|predict|important|rank|matter", t) and not prof:
            d = f.drivers
            lines = [f"{int(r['rank'])}. {r.factor}: {pct(r.share_of_explained)} of explained deviance" for _, r in d.iterrows()]
            return ("**Ranked drivers of engagement** (logistic model on screened segments):\n" + "\n".join(lines) +
                    "\n\nCountry and page dominate. Country partly reflects residual automation from some countries. Weekend, volume spikes and returning share add smaller but real signal; "
                    "device matters least once page and country are known. On unseen months the model improves modestly over a page-average baseline.")
        if re.search(r"accura|valid|model|test|holdout", t) and not prof:
            m = f.metrics
            out = ["**Validation** (train to 31 Mar 2026, test Apr to Aug):"]
            for sample in m["sample"].unique():
                sub = m[m["sample"] == sample]
                out.append(f"- {sample}: " + "; ".join(f"{r.model} R2 {r.r2:.2f}, RMSE {r.rmse:.3f}" for _, r in sub.iterrows()))
            return "\n".join(out)
        if prof and re.search(r"fit|service|tool|action|recommend|serve|chatbot|ai|support|what", t):
            r = f.recs[f.recs.profile == prof].iloc[0]
            return (f"**{prof}** ({pct(r.share_of_scored_sessions, 1)} of scored sessions, {pct(r.eng_rate, 1)} engaged, {pct(r.exit_rate)} exit)\n\n"
                    f"- **Recommended action:** {r.action}\n- **AI tool:** {r.ai_tool}\n- **Where:** {r['where']}\n- **Why:** {r.rationale}\n\n"
                    f"This is a hypothesis to test, for example with an A/B pilot.")
        if prof:
            p = f.profiles[f.profiles.profile == prof].iloc[0]
            return f"**{prof}:** {p.description} {pct(p.share_of_scored_sessions, 1)} of scored sessions; {pct(p.eng_rate, 1)} engaged; {pct(p.exit_rate)} exit."
        if re.search(r"friction|struggle|gap|underserved|content", t) or page:
            u = f.friction[f.friction.underserved]
            if page:
                u = u[u.page == page]
                pr = f.pages[f.pages.page == page].iloc[0]
                head = (f"**{page}:** {num(pr.sessions)} sessions, {pct(pr.bot_like_share)} flagged, engagement {pct(pr.eng_raw, 1)} raw and {pct(pr.eng_screened, 1)} screened, exit {pct(pr.exit_screened)}.\n\n")
            else:
                head = "**Content friction map** (profiles 5+ points below their page's screened average):\n\n"
            if u.empty:
                return head + "No profile on this page is clearly underserved, or the page has too few sessions to tell."
            u = u.sort_values("opportunity_engaged_sessions", ascending=False)
            return head + "\n".join(f"- {r.profile}: {pct(r.eng_rate, 1)} engaged vs {pct(r.page_screened_eng, 1)} page average ({r.gap_pts:+.1f} pts); {num(r.sessions)} sessions; about {num(r.opportunity_engaged_sessions)} engaged sessions at stake" for _, r in u.iterrows())
        if re.search(r"prior|first|roadmap|recommend|strateg|chatbot|ai |next|invest|serve", t):
            rows = f.recs.sort_values("priority")
            return "**AI and service roadmap** (priority order):\n" + "\n".join(
                f"{int(r.priority)}. **{r.profile}**: {r.ai_tool}. {r.action}" for _, r in rows.iterrows()) + \
                "\n\nPriority follows the engaged sessions at stake and the strength of the drivers. Treat each as a pilot to test."
        if re.search(r"profile|segment|who|visitor|user", t):
            p = f.profiles
            return "**User profiles** (share of scored sessions, engaged rate):\n" + "\n".join(
                f"- {r.profile}: {pct(r.share_of_scored_sessions, 1)}, {pct(r.eng_rate, 1)} engaged" for _, r in p.iterrows())
        if re.search(r"overview|summary|bottom line|finding|traffic|system", t):
            return ("**Bottom line**\n" + f"- {pct(f.bot_sessions / f.total_sessions)} of {num(f.total_sessions)} scored sessions look automated, 70% of Radio.\n"
                    f"- Engagement is {pct(f.eng_raw, 1)} raw and {pct(f.eng_screened, 1)} screened.\n- First-time mobile visitors are the largest human profile and the biggest content gap.")
        return ("I can explain the bot screen, the ranked drivers, the user profiles, the friction map and the AI roadmap. Try one of these:\n- " + "\n- ".join(SUGGESTIONS))
