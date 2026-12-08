"""USDA.gov analytics app: bot screening, predictive drivers, user profiles, friction map and strategy agent.

Run locally:  streamlit run app.py
All numbers come from data/processed/*.csv, produced by pipeline/run_all.py.
"""
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from agent import Facts, StrategyAgent, SUGGESTIONS, pct, num, PROC

GREEN, GOLD, RED, SAGE, GREY = "#1F4D36", "#E3A72F", "#C8553D", "#6E8B74", "#B3BDB7"
PAGE_TO_SHEET = {"Homepage": "Homepage", "Press releases": "Press Release Page", "Radio": "Radio Page",
                 "Product of USA": "Product of USA Page", "Loans & grants": "Grants and Loans Page",
                 "Veterans": "Veterans", "Disaster resources": "Disaster Resources Page"}
IN_SCOPE = ["Homepage", "Press releases", "Radio", "Product of USA", "Loans & grants", "Veterans"]
PROFILE_COLORS = {"US desktop, returning": GREEN, "US desktop, first-time": SAGE, "US mobile, returning": GOLD,
                  "US mobile, first-time": "#D49A1F", "International visitors": RED, "Automated traffic": GREY}

st.set_page_config(page_title="USDA.gov Analytics", page_icon=None, layout="wide")


@st.cache_resource
def facts() -> Facts:
    return Facts()


@st.cache_data
def table(name: str) -> pd.DataFrame:
    return pd.read_csv(PROC / f"{name}.csv")


def style(fig, height=380):
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=40, b=10), font=dict(size=13), plot_bgcolor="white",
                      legend=dict(orientation="h", y=-0.2))
    fig.update_yaxes(gridcolor="#E3EAE5")
    return fig


F = facts()
st.sidebar.title("USDA.gov analytics")
view = st.sidebar.radio("View", ["Overview: all USDA pages", "Predictive drivers", "User profiles and recommendations",
                                 "Content friction map", "Strategy agent"], key="view")
st.sidebar.caption("Data: GSA Digital Analytics extracts, 8 Sep 2025 to 7 Sep 2026. Segment-level totals, not individual visitors. "
                   "The extract holds seven pages; no other USDA sites were provided.")

# ------------------------------------------------------------------ overview
if view.startswith("Overview"):
    st.title("Overview: how USDA.gov is used, and how much of it is real")
    ps = F.pages
    c = st.columns(4)
    c[0].metric("Sessions scored", num(F.total_sessions))
    c[1].metric("Flagged bot-like", pct(F.bot_sessions / F.total_sessions), help="3 of 4 behavioral signals fire")
    c[2].metric("Engagement, raw", pct(F.eng_raw, 1))
    c[3].metric("Engagement, screened", pct(F.eng_screened, 1), delta=f"{(F.eng_screened - F.eng_raw) * 100:+.1f} pts")
    pages_sel = st.multiselect("Pages", list(PAGE_TO_SHEET), default=list(PAGE_TO_SHEET))
    mon = table("monthly")
    mon = mon[mon.page.isin(pages_sel)].groupby("month")[["screened", "bot_like"]].sum().reset_index()
    fig = go.Figure()
    fig.add_bar(x=mon.month, y=mon.screened, name="Screened (human-like)", marker_color=GREEN)
    fig.add_bar(x=mon.month, y=mon.bot_like, name="Flagged bot-like", marker_color=RED)
    fig.update_layout(barmode="stack", title="Sessions per month (Sep 2026 covers 1 to 7 Sep only)")
    st.plotly_chart(style(fig), width="stretch")
    st.subheader("Engagement by page, before and after screening")
    d = ps.copy()
    fig = go.Figure()
    fig.add_bar(x=d.page, y=d.eng_raw * 100, name="Raw", marker_color=SAGE)
    fig.add_bar(x=d.page, y=d.eng_screened * 100, name="Screened", marker_color=GREEN)
    fig.update_layout(barmode="group", yaxis_title="Engaged-session rate (%)")
    st.plotly_chart(style(fig, 340), width="stretch")
    show = d.assign(sessions=d.sessions.map(num), bot_like_share=d.bot_like_share.map(pct), eng_raw=d.eng_raw.map(lambda x: pct(x, 1)),
                    eng_screened=d.eng_screened.map(lambda x: pct(x, 1)), exit_screened=d.exit_screened.map(pct))[
        ["page", "sessions", "bot_like_share", "eng_raw", "eng_screened", "exit_screened"]]
    show.columns = ["Page", "Sessions", "Flagged", "Engaged (raw)", "Engaged (screened)", "Exit rate (screened)"]
    st.dataframe(show, hide_index=True, width="stretch")
    a, b = st.columns(2)
    dev = table("device_engagement")
    dev = dev[dev.page.isin(pages_sel)].groupby("device").apply(lambda g: pd.Series(dict(sessions=g.sessions.sum(), eng=g.engaged.sum() / g.sessions.sum())), include_groups=False).reset_index()
    a.plotly_chart(style(px.pie(dev, names="device", values="sessions", title="Screened sessions by device", color_discrete_sequence=[GREEN, GOLD, SAGE, GREY], hole=0.45), 320), width="stretch")
    geo = table("geo_mix")
    geo = geo[geo.page.isin(pages_sel)].groupby("region")[["sessions", "bot_like", "engaged"]].sum().reset_index()
    geo["Screened"] = geo.sessions - geo.bot_like
    fig = go.Figure()
    fig.add_bar(x=geo.region, y=geo.Screened, name="Screened", marker_color=GREEN)
    fig.add_bar(x=geo.region, y=geo.bot_like, name="Flagged", marker_color=RED)
    fig.update_layout(barmode="stack", title="Sessions by region")
    b.plotly_chart(style(fig, 320), width="stretch")
    wk = table("weekday_engagement")
    wk = wk[wk.page.isin(pages_sel)]
    fig = px.bar(wk, x="page", y=wk.eng_rate * 100, color="day_type", barmode="group", color_discrete_map={"Weekday": GREEN, "Weekend": GOLD},
                 title="Screened engagement, weekday vs weekend", labels={"y": "Engaged-session rate (%)"})
    st.plotly_chart(style(fig, 340), width="stretch")

# ------------------------------------------------------------------ drivers
elif view == "Predictive drivers":
    st.title("Predictive drivers of engagement")
    st.caption("Target: engaged-session rate of screened segments (GA4: 10+ seconds, 2+ page views or a conversion). "
               "Views, duration and events per session are excluded because they define engagement.")
    a, b = st.columns(2)
    d = F.drivers.sort_values("share_of_explained")
    fig = px.bar(d, x=d.share_of_explained * 100, y="factor", orientation="h", title="Ranked factors (share of explained deviance, %)", labels={"x": "% of explained deviance", "factor": ""}, color_discrete_sequence=[GREEN])
    a.plotly_chart(style(fig, 360), width="stretch")
    p = F.perm.sort_values("auc_drop")
    fig = px.bar(p, x="auc_drop", y="factor", orientation="h", title="Check: permutation importance (AUC drop)", labels={"auc_drop": "AUC drop", "factor": ""}, color_discrete_sequence=[GOLD])
    b.plotly_chart(style(fig, 360), width="stretch")
    st.info("Country and page dominate. Country partly reflects residual automation from some countries, so treat it as a screening signal as well as a visitor attribute. "
            "Weekend, volume spikes and returning share add smaller signal.")
    st.subheader("Model validation on unseen months")
    m = F.metrics.rename(columns={"sample": "Sample", "model": "Model", "r2": "R2", "rmse": "RMSE", "auc": "AUC", "n_test": "Test segments"})
    st.dataframe(m[["Sample", "Model", "Test segments", "R2", "RMSE", "AUC"]].round(3), hide_index=True, width="stretch")
    st.caption("Train: days up to 31 Mar 2026. Test: 1 Apr to 7 Sep 2026. Logistic regression wins on the broad sample; boosted trees win on the strict human-like sample. "
               "The behavioral-metrics rows show the lift from metrics that overlap with the definition of engagement, which we do not use.")
    st.subheader("Scenario calculator: likelihood of an engaged session")
    meta, coefs = F.meta, F.coefs.set_index("term").coef
    c = st.columns(5)
    page = c[0].selectbox("Page", list(PAGE_TO_SHEET), key="sc_page")
    device = c[1].selectbox("Device", ["desktop", "mobile", "tablet"], key="sc_dev")
    country = c[2].selectbox("Country", ["United States"] + [x for x in meta["top_countries"] if x != "United States"] + ["Other"], key="sc_ctry")
    weekend = c[3].selectbox("Day", ["Weekday", "Weekend"], key="sc_day")
    ret = c[4].slider("Returning-user share", 0.0, 1.0, 0.25, 0.05, key="sc_ret")

    def predict(page, device, country, weekend, ret):
        z = coefs["const"] + coefs.get("sheet_" + PAGE_TO_SHEET[page], 0) + coefs.get("device_" + device, 0) + coefs.get("cgrp_" + country, 0)
        z += coefs["weekend"] * (weekend == "Weekend") + coefs["lsess"] * meta["median_lsess"] + coefs["ret_share"] * ret
        return 1 / (1 + np.exp(-z))
    pr = predict(page, device, country, weekend, ret)
    base = predict(page, "desktop", "United States", "Weekday", 0.25)
    m1, m2 = st.columns(2)
    m1.metric("Predicted engaged-session rate", pct(pr, 1))
    m2.metric("Versus US desktop weekday visitor, 25% returning", f"{(pr - base) * 100:+.1f} pts")
    st.caption("Segment-level estimate from the logistic model at typical session volume. It describes groups of visits, not an individual.")
    with st.expander("Odds ratios (logistic model, reference: Homepage, desktop, United States)"):
        o = F.coefs[F.coefs.term != "const"].copy()
        o["odds_ratio"] = o.odds_ratio.round(2)
        st.dataframe(o[["term", "odds_ratio"]], hide_index=True, width="stretch")
        st.caption(f"Confidence intervals are too narrow because segment-days are not independent (dispersion about {meta['dispersion']:.0f}); read effects as directional.")

# ------------------------------------------------------------------ profiles
elif view.startswith("User profiles"):
    st.title("User profiles and service recommendations")
    st.caption("Profiles combine the strongest visitor-level drivers (country, device, returning share) with the bot screen. "
               "Each profile's engaged rate is its likelihood of successful self-service.")
    P = F.profiles
    fig = go.Figure()
    fig.add_bar(x=P.profile, y=P.eng_rate * 100, marker_color=[PROFILE_COLORS[x] for x in P.profile], text=[pct(x, 0) for x in P.eng_rate], textposition="outside")
    fig.update_layout(title="Engaged-session rate by profile (%)", yaxis_range=[0, 100], showlegend=False)
    st.plotly_chart(style(fig, 360), width="stretch")
    show = P.assign(share=P.share_of_scored_sessions.map(lambda x: pct(x, 1)), eng=P.eng_rate.map(lambda x: pct(x, 1)), ex=P.exit_rate.map(pct),
                    pred=P.pred_eng.map(lambda x: "" if pd.isna(x) else pct(x, 1)), ret=P.returning_share.map(pct))[
        ["profile", "share", "eng", "ex", "ret", "pred", "description"]]
    show.columns = ["Profile", "Share of sessions", "Engaged", "Exit rate", "Returning users", "Model-predicted", "Description"]
    st.dataframe(show, hide_index=True, width="stretch")
    st.subheader("Service recommendation by profile")
    sel = st.selectbox("Profile", list(P.profile), key="prof_sel")
    r = F.recs[F.recs.profile == sel].iloc[0]
    c = st.columns(3)
    c[0].metric("Priority", f"#{int(r.priority)}")
    c[1].metric("Engaged rate", pct(r.eng_rate, 1))
    c[2].metric("Engaged sessions at stake", num(r.opportunity_engaged_sessions))
    st.markdown(f"**Recommended action:** {r.action}\n\n**AI tool:** {r.ai_tool}\n\n**Where:** {r['where']}\n\n**Why:** {r.rationale}")
    st.caption("Recommendations are hypotheses to test with a pilot, not proven effects.")
    st.subheader("Roadmap")
    rr = F.recs.sort_values("priority").assign(eng=lambda d: d.eng_rate.map(lambda x: pct(x, 1)), opp=lambda d: d.opportunity_engaged_sessions.map(num))[
        ["priority", "profile", "ai_tool", "action", "eng", "opp"]]
    rr.columns = ["Priority", "Profile", "AI tool", "Action", "Engaged", "Sessions at stake"]
    st.dataframe(rr, hide_index=True, width="stretch")

# ------------------------------------------------------------------ friction map
elif view == "Content friction map":
    st.title("Content friction map")
    st.caption("Engaged-session rate for each profile on each page. Red cells are 5+ points below the page's screened average with 1,000+ sessions.")
    Fm = F.friction[F.friction.profile != "Automated traffic"].copy()
    pages_in = [p for p in IN_SCOPE if p in set(Fm.page)]
    metric = st.radio("Show", ["Engaged-session rate (%)", "Gap versus page average (points)"], horizontal=True, key="fm_metric")
    col = "eng_rate" if metric.startswith("Engaged") else "gap_pts"
    Z = Fm.pivot(index="profile", columns="page", values=col).reindex(columns=pages_in)
    Z = Z * (100 if col == "eng_rate" else 1)
    N = Fm.pivot(index="profile", columns="page", values="sessions").reindex(columns=pages_in)
    U = Fm.pivot(index="profile", columns="page", values="underserved").reindex(columns=pages_in)
    base_txt = Z.round(0).astype("Int64").astype(str)
    text = base_txt.where(N >= 1000, base_txt + "*").where(Z.notna(), "")
    fig = go.Figure(go.Heatmap(z=Z.values, x=list(Z.columns), y=list(Z.index), text=text.values, texttemplate="%{text}",
                               colorscale=[[0, RED], [0.5, "#F3EFE0"], [1, GREEN]], zmid=(55 if col == "eng_rate" else 0), hoverongaps=False))
    fig.update_layout(title=metric + "   (* fewer than 1,000 sessions, read with care)")
    st.plotly_chart(style(fig, 420), width="stretch")
    st.subheader("Content gaps ranked by engaged sessions at stake")
    u = Fm[Fm.underserved].sort_values("opportunity_engaged_sessions", ascending=False)
    t = u.assign(sessions=u.sessions.map(num), eng=u.eng_rate.map(lambda x: pct(x, 1)), pg=u.page_screened_eng.map(lambda x: pct(x, 1)),
                 gap=u.gap_pts.map(lambda x: f"{x:+.1f}"), opp=u.opportunity_engaged_sessions.map(num))[["page", "profile", "sessions", "eng", "pg", "gap", "opp"]]
    t.columns = ["Page", "Profile", "Sessions", "Engaged", "Page average", "Gap (pts)", "Sessions at stake"]
    st.dataframe(t, hide_index=True, width="stretch")
    page = st.selectbox("Page detail", pages_in, key="fm_page")
    d = Fm[Fm.page == page].sort_values("sessions", ascending=False)
    fig = px.bar(d, x="profile", y="sessions", color="profile", color_discrete_map=PROFILE_COLORS, title=f"{page}: screened sessions by profile")
    st.plotly_chart(style(fig, 320), width="stretch")
    if page in ("Veterans", "Product of USA"):
        st.warning("This page has thin data (long gaps with no sessions). Treat findings as tentative.")

# ------------------------------------------------------------------ agent
else:
    st.title("Strategy agent")
    agent = StrategyAgent(F)
    import os
    key = os.environ.get("ANTHROPIC_API_KEY")
    if not key:
        try:
            key = st.secrets["ANTHROPIC_API_KEY"]
        except Exception:  # no secrets file configured
            key = None
    if key:
        os.environ["ANTHROPIC_API_KEY"] = key
    st.caption("Ask how the analysis works or which service action fits each user profile. Answers use only this project's results. "
               + ("Claude mode is on." if key else "Running in built-in mode (no API key set)."))
    if "chat" not in st.session_state:
        st.session_state.chat = []
    cols = st.columns(3)
    clicked = None
    for i, s in enumerate(SUGGESTIONS):
        if cols[i % 3].button(s, key=f"sug{i}", width="stretch"):
            clicked = s
    for m in st.session_state.chat:
        with st.chat_message(m["role"]):
            st.markdown(m["content"])
    q = st.chat_input("Ask about profiles, drivers, bots or recommendations") or clicked
    if q:
        with st.chat_message("user"):
            st.markdown(q)
        ans, mode = agent.answer(q, st.session_state.chat)
        with st.chat_message("assistant"):
            st.markdown(ans)
            st.caption(f"Mode: {mode}")
        st.session_state.chat += [{"role": "user", "content": q}, {"role": "assistant", "content": ans}]
