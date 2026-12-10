"""USDA.gov analytics app: bot screening, predictive drivers, user profiles, friction map and strategy agent.

Run locally:  streamlit run app.py
All numbers come from data/processed/*.csv, produced by pipeline/run_all.py.
"""
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from agent import Facts, StrategyAgent, SUGGESTIONS, pct, num, PROC

GREEN, GOLD, RED, SAGE, GREY = "#1F4D36", "#E3A72F", "#C8553D", "#6E8B74", "#B3BDB7"
PAGE_TO_SHEET = {"Homepage": "Homepage", "Press releases": "Press Release Page", "Radio": "Radio Page",
                 "Product of USA": "Product of USA Page", "Loans & grants": "Grants and Loans Page",
                 "Veterans": "Veterans", "Disaster resources": "Disaster Resources Page"}
PROFILE_COLORS = {"US desktop, returning": GREEN, "US desktop, first-time": SAGE, "US mobile, returning": GOLD,
                  "US mobile, first-time": "#D49A1F", "International visitors": RED, "Automated traffic": GREY}

st.set_page_config(page_title="USDA.gov Analytics", page_icon=None, layout="wide")


@st.cache_resource
def facts() -> Facts:
    return Facts()


@st.cache_data
def traffic():
    return pd.read_csv(PROC / "daily_traffic.csv", parse_dates=["date"])


def chart(fig, container=st, height=365):
    fig.update_layout(
        height=height, margin=dict(l=12, r=12, t=48, b=16),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
    )
    container.plotly_chart(fig, width="stretch")


def summarize(rows, columns):
    result = rows.groupby(columns, as_index=False, observed=True)[["sessions", "engaged"]].sum()
    result["Engaged-session rate (%)"] = (100 * result.engaged / result.sessions).round(2)
    return result


def service_gaps(rows):
    baseline = summarize(rows, ["page"]).set_index("page")
    baseline = baseline.engaged / baseline.sessions
    gaps = summarize(rows, ["page", "profile", "region"])
    gaps["Page average (%)"] = 100 * gaps.page.map(baseline)
    delta = 100 * gaps.engaged / gaps.sessions - gaps["Page average (%)"]
    gaps["Gap (points)"] = delta.round(2)
    gaps["Service status"] = np.select(
        [gaps.sessions.lt(1000), delta.le(-5 + 1e-9), delta.ge(5 - 1e-9)],
        ["Low volume", "Underserved", "Well served"], default="Near page average",
    )
    gaps["Sessions at stake"] = (-delta / 100 * gaps.sessions).where(gaps["Service status"].eq("Underserved"), 0).round().astype(int)
    return gaps


F = facts()
data = traffic()
first, last = data.date.min().date(), data.date.max().date()
st.sidebar.header("Filters")
start = st.sidebar.date_input("Start date", first, min_value=first, max_value=last)
end = st.sidebar.date_input("End date", last, min_value=first, max_value=last)
st.sidebar.caption(f"Selected range: {start:%b %d, %Y} to {end:%b %d, %Y} (inclusive)")
page_scope = st.sidebar.selectbox("USDA.gov page", ["All pages", *PAGE_TO_SHEET])
traffic_scope = st.sidebar.selectbox("Traffic", ["All traffic", "Screened traffic", "Flagged bot-like traffic"])
page_rows = data[data.date.between(pd.Timestamp(start), pd.Timestamp(end))]
if page_scope != "All pages":
    page_rows = page_rows[page_rows.page.eq(page_scope)]
filtered = page_rows
if traffic_scope != "All traffic":
    filtered = filtered[filtered.bot_like.eq(traffic_scope == "Flagged bot-like traffic")]
humans = page_rows[~page_rows.bot_like]

st.title("USDA.gov Analytics")
st.caption("Seven USDA.gov page extracts · September 8, 2025 to September 7, 2026 · Scored segments only")
if start > end:
    st.error("Choose an end date on or after the start date.")
    st.stop()

overview, pages, driver_tab, profile_tab, service_tab, bot_tab, agent_tab = st.tabs([
    "Overview", "USDA.gov pages", "Predictive drivers", "User profiles", "Service gaps", "Bot screening", "Strategy agent",
])

with overview:
    st.header("How we separated bot-like traffic and found service gaps")
    bot_intro, service_intro = st.columns(2)
    with bot_intro:
        st.subheader("1. How we flagged bot-like traffic")
        st.markdown(
            "We scored daily groups by **page, country and device** once they reached 50 sessions. "
            "We flagged a group when **3 of 4 signals** fired: visits under 5 seconds, nearly all users new "
            "(≥0.98 users per session and <5% returning), fewer than 4 events per session, or traffic at least "
            "5× its usual median with 200+ sessions."
        )
        sensitivity = pd.DataFrame({
            "Signals required": ["2 of 4", "3 of 4 (used)", "4 of 4"],
            "Scored sessions flagged (%)": [59.2, 42.0, 26.1],
        })
        fig = px.bar(sensitivity, x="Signals required", y="Scored sessions flagged (%)",
                     title="How the cutoff changes the result · full study", text_auto=".1f")
        fig.update_traces(marker_color=[GREY, RED, GREY], textposition="outside")
        fig.update_yaxes(range=[0, 70])
        chart(fig, height=270)
        st.markdown(
            "**How we checked it.** A 2-signal cutoff flagged 59.2% of scored traffic and a 4-signal cutoff "
            "flagged 26.1%. We used 3 signals as the middle threshold. An Isolation Forest fitted to the same "
            "behavioral inputs also marked **88%** of flagged sessions as outliers. GA4 engagement was excluded "
            "from the rules and used as a separate check: Homepage engagement was **0.6% flagged vs. 57% screened**. "
            "We had no verified bot labels, so these checks show agreement and sensitivity. Accuracy remains unknown."
        )
    with service_intro:
        st.subheader("2. Who was underserved or well served?")
        st.markdown(
            "After screening, we grouped visits by **region, device and returning-user share**. "
            "We compared each profile’s engagement with the **screened average for the same USDA.gov page**. "
            "With at least **1,000 sessions**, a gap of **−5 points or lower** is underserved and "
            "**+5 points or higher** is well served. Engagement is a proxy for successful self-service."
        )
        if humans.empty:
            st.info("No screened traffic matches the selected dates and pages.")
        else:
            gaps = service_gaps(humans)
            under = gaps[gaps["Service status"].eq("Underserved")].nlargest(2, "Sessions at stake")
            well = gaps[gaps["Service status"].eq("Well served")].nlargest(2, "Gap (points)")
            highlighted = pd.concat([under, well]).sort_values("Gap (points)")
            if highlighted.empty:
                st.info("No profiles meet either service threshold for the selected dates and pages.")
            else:
                highlighted = highlighted.assign(
                    Group=highlighted["page"] + " · " + highlighted["profile"],
                )
                fig = px.bar(
                    highlighted, x="Gap (points)", y="Group", color="Service status", orientation="h",
                    title="Where the largest service gaps show up",
                    color_discrete_map={"Underserved": RED, "Well served": GREEN},
                    hover_data=["region", "sessions", "Engaged-session rate (%)", "Page average (%)",
                                "Sessions at stake"], labels={"Group": "", "Gap (points)": "Gap from page average (pp)"},
                )
                fig.add_vline(x=0, line_color=GREY)
                fig.update_layout(showlegend=False)
                chart(fig, height=270)
                st.caption("Top underserved groups by sessions at stake and top well-served groups by engagement gap. Uses your selected dates and pages.")
        st.markdown(
            "**How we prioritize.** Sessions at stake = profile sessions × engagement shortfall. "
            "For example, 10,000 sessions at 8 points below the page average translates to an estimated 800 "
            "additional engaged sessions if the profile reached that average."
        )

    st.divider()
    st.header("Traffic and engagement")
    if filtered.empty:
        st.info("No scored traffic matches these filters.")
    else:
        cols = st.columns(3)
        sessions = filtered.sessions.sum()
        cols[0].metric("Sessions", num(sessions))
        cols[1].metric("Engaged sessions", num(filtered.engaged.sum()))
        cols[2].metric("Engaged-session rate", pct(filtered.engaged.sum() / sessions, 1))
        daily = filtered.assign(Traffic=filtered.bot_like.map({True: "Flagged bot-like", False: "Screened"}))
        daily = summarize(daily, ["date", "Traffic"])
        chart(px.bar(daily, x="date", y="sessions", color="Traffic", title="Daily sessions",
                     color_discrete_map={"Screened": GREEN, "Flagged bot-like": RED}))
        by_page = summarize(filtered, ["page"]).rename(columns={"page": "Page", "sessions": "Sessions", "engaged": "Engaged sessions"})
        st.dataframe(by_page, hide_index=True, width="stretch")

with pages:
    st.header("Traffic by USDA.gov page")
    page_names = list(PAGE_TO_SHEET) if page_scope == "All pages" else [page_scope]
    for name, panel in zip(page_names, st.tabs(page_names)):
        with panel:
            st.subheader(name)
            rows = filtered[filtered.page.eq(name)]
            if rows.empty:
                st.info("No scored traffic matches these filters for this page.")
                continue
            cols = st.columns(2)
            cols[0].metric("Sessions", num(rows.sessions.sum()))
            cols[1].metric("Engaged-session rate", pct(rows.engaged.sum() / rows.sessions.sum(), 1))
            detail = summarize(rows, ["region", "device"])
            chart(px.bar(detail, x="device", y="sessions", color="region", barmode="group",
                         title="Sessions by device and region", color_discrete_sequence=[GREEN, GOLD]))
            st.dataframe(detail.rename(columns={"region": "Region", "device": "Device", "sessions": "Sessions",
                                                "engaged": "Engaged sessions"}), hide_index=True, width="stretch")

with driver_tab:
    st.caption("Model diagnostics reflect the original training and test samples. The scenario calculator uses the fitted model.")
    st.title("Predictive drivers of engagement")
    st.caption("Target: engaged-session rate of screened segments (GA4: 10+ seconds, 2+ page views or a conversion). "
               "Views, duration and events per session are excluded because they define engagement.")
    a, b = st.columns(2)
    d = F.drivers.sort_values("share_of_explained")
    fig = px.bar(d, x=d.share_of_explained * 100, y="factor", orientation="h", title="Ranked factors (share of explained deviance, %)", labels={"x": "% of explained deviance", "factor": ""}, color_discrete_sequence=[GREEN])
    chart(fig, a)
    p = F.perm.sort_values("auc_drop")
    fig = px.bar(p, x="auc_drop", y="factor", orientation="h", title="Check: permutation importance (AUC drop)", labels={"auc_drop": "AUC drop", "factor": ""}, color_discrete_sequence=[GOLD])
    chart(fig, b)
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


with profile_tab:
    st.header("User profiles")
    st.caption("Screened US traffic is grouped by device and returning-user share. A segment with at least 30% returning users is classified as returning. International visitors and flagged automation are tracked separately.")
    if filtered.empty:
        st.info("No profiles match these filters.")
    else:
        profile_rows = summarize(filtered, ["profile"])
        chart(px.bar(profile_rows, x="profile", y="Engaged-session rate (%)", color="profile",
                     color_discrete_map=PROFILE_COLORS, title="Engagement by profile").update_layout(showlegend=False))
        st.dataframe(profile_rows.rename(columns={"profile": "Profile", "sessions": "Sessions", "engaged": "Engaged sessions"}),
                     hide_index=True, width="stretch")

    st.subheader("Original study recommendations")
    st.caption("Priorities and projections use the original study period. They provide context for the filtered profile results above.")
    P = F.profiles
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


with service_tab:
    st.header("Who is underserved, who is well served, and where")
    st.caption("Service classifications use screened sessions within the selected dates and pages. The Traffic selector controls the traffic views. Engagement is a proxy for self-service success.")
    with st.expander("How the service classifications work", expanded=True):
        st.markdown(
            "Compare each profile’s engaged sessions divided by its sessions with the screened engagement rate on the same USDA.gov page. "
            "With at least 1,000 sessions, a gap of −5 percentage points or lower is **Underserved** and a gap of +5 points or higher is **Well served**. "
            "Smaller gaps are **Near page average**. Profiles below 1,000 sessions are **Low volume**. "
            "For underserved profiles, sessions at stake equals the session count multiplied by the absolute engagement gap."
        )
    if humans.empty:
        st.info("No screened traffic is available for this selection.")
    else:
        gaps = service_gaps(humans)
        status = st.selectbox("Service status", ["All classifications", "Underserved", "Well served", "Near page average", "Low volume"])
        if status != "All classifications":
            gaps = gaps[gaps["Service status"].eq(status)]
        gaps = gaps.sort_values(["Sessions at stake", "sessions"], ascending=False)
        if gaps.empty:
            st.info("No profiles meet this classification in the selected dates and pages.")
        else:
            comparable = gaps[gaps["Service status"].ne("Low volume")]
            if not comparable.empty:
                chart(px.bar(comparable, x="Gap (points)", y="profile", color="Service status",
                             facet_col="page", facet_col_wrap=3, orientation="h",
                             color_discrete_map={"Underserved": RED, "Well served": GREEN, "Near page average": SAGE},
                             hover_data=["region", "sessions"], title="Engagement gaps by page and profile"), height=560)
            st.dataframe(gaps.rename(columns={"page": "USDA.gov page", "profile": "Profile", "region": "Region",
                                             "sessions": "Sessions"}).drop(columns="engaged").round(2),
                         hide_index=True, width="stretch")

with bot_tab:
    st.header("How we identify bot-like traffic")
    st.markdown("The screen scores each daily page, country and device segment with at least 50 sessions. A segment is flagged if it meets **three or more** of these four rules:")
    st.markdown(
        "1. Average visit duration is under 5 seconds.\n"
        "2. Total users per session is at least 0.98 and returning-user share is under 5%.\n"
        "3. Events per session are under 4.\n"
        "4. Volume is at least 200 sessions and at least 5× the typical daily volume for that page, country and device."
    )
    st.caption("Typical volume is the median daily session count for the original study period. Changing the dates filters the stored classifications. The screen estimates automation at the segment level.")
    st.markdown("Use **Traffic** in the sidebar. **All traffic** includes both scored groups, **Screened traffic** excludes flagged segments, and **Flagged bot-like traffic** isolates them.")
    if not page_rows.empty:
        comparison = page_rows.assign(Traffic=page_rows.bot_like.map({True: "Flagged bot-like", False: "Screened"}))
        st.dataframe(summarize(comparison, ["Traffic"]).rename(columns={"sessions": "Sessions", "engaged": "Engaged sessions"}),
                     hide_index=True, width="stretch")

with agent_tab:
    st.caption("The agent uses the original study results.")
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
