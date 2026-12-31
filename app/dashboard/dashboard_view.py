"""Purrception command-center analytics views:
  - Overview Command Center  (render_overview)
  - Activity Analytics       (render_activity)
  - Scientific Health Watch  (render_behavioral_assessment)
  - Activity History         (render_history)
"""
import datetime
import html

import pandas as pd
import streamlit as st
import meowtion_dash as mw

_PHT = datetime.timezone(datetime.timedelta(hours=8))
_REST_SET = {"Resting", "Rest", "Sleeping", "Sleep"}


def _section_header(code, title, desc=None):
    desc_html = f'<div class="pr-sec-desc">{html.escape(desc)}</div>' if desc else ""
    st.markdown(
        '<div class="pr-sec-header">'
        f'<div class="pr-sec-code">{html.escape(code)}</div>'
        f'<div class="pr-sec-heading">{html.escape(title)}</div>'
        f'{desc_html}'
        '</div>',
        unsafe_allow_html=True,
    )


def _bdi_interpretation(bdi):
    score = bdi["score"]
    h_val = bdi.get("shannon_h", 0.0)
    max_h = bdi.get("max_h", 1.609)
    rest_pct = bdi.get("resting_pct", 0.0)
    if bdi["n_days"] == 0:
        return "No episodes have been logged yet. Once active behavioral data arrives, Purrception will compute the Shannon–Wiener Behavioral Diversity Index (BDI)."
    if score >= 75.0:
        meaning = (
            f"A BDI of <strong>{score:.1f}%</strong> (<em>H'</em> = <strong>{h_val:.3f}</strong> / {max_h:.3f}) "
            "indicates high behavioral diversity across species-typical active behaviors, inversely associated with "
            "stereotypic stress and elevated stress hormones (Miller et al., 2020; Shepherdson et al., 1993)."
        )
    elif score >= 50.0:
        meaning = (
            f"A BDI of <strong>{score:.1f}%</strong> (<em>H'</em> = <strong>{h_val:.3f}</strong> / {max_h:.3f}) "
            "reflects moderate behavioral diversity — multiple active behaviors are present, though one or two "
            "behaviors currently dominate active time."
        )
    else:
        meaning = (
            f"A BDI of <strong>{score:.1f}%</strong> (<em>H'</em> = <strong>{h_val:.3f}</strong> / {max_h:.3f}) "
            "indicates narrow active behavioral diversity. Review alongside Resting share "
            f"(<strong>{rest_pct:.1f}%</strong>, tracked separately) and daily feeding/environmental context."
        )
    return (
        f"{meaning}<br><br>"
        "<strong>Scientific Basis &amp; Formula:</strong><br>"
        "1. <em>Active Proportions (k = 5):</em> p<sub>i</sub> = t<sub>i</sub> / T<sub>active</sub> across "
        "<strong>Eating, Drinking, Moving, Grooming, and Playing</strong> (Resting is excluded and displayed "
        "separately so natural 14–16 hr feline sleep does not distort diversity).<br>"
        "2. <em>Shannon–Wiener Diversity Index:</em> H' = &minus;&Sigma; p<sub>i</sub> ln(p<sub>i</sub>) "
        "(0 to ln(5) &approx; 1.609; Miller et al., 2020).<br>"
        "3. <em>Normalized BDI (Pielou's Evenness):</em> BDI (%) = (H' / ln(5)) &times; 100.<br>"
        "4. <em>Five Domains Mapping (Mellor et al., 2020):</em> Eating &amp; Drinking &rarr; Domain 1 (Nutrition); "
        "Grooming &amp; Resting &rarr; Domain 3 (Health); Moving &amp; Playing &rarr; Domain 4 (Behavioral Interactions).<br><br>"
        "<strong>References:</strong> Shepherdson et al. (1993); Miller et al. (2020); Mellor et al. (2020). "
        "<strong>Non-Diagnostic Notice:</strong> Observational welfare indicator for pet, shelter, and wildlife "
        "rehabilitation monitoring — <em>not a veterinary or medical diagnosis</em>."
    )


def _research_report_html(df, bdi, signals, weather_line=""):
    """Generate a clean, self-contained printable HTML (Save-as-PDF) research report."""
    cat_name = html.escape(str(df["cat"].iloc[0])) if not df.empty else "Subject"
    gen_date = datetime.datetime.now(_PHT).strftime("%B %d, %Y %I:%M %p PHT")
    total_min = float(df["event_duration"].sum()) if not df.empty else 0.0
    active_min = float(df[~df["activity"].isin(_REST_SET)]["event_duration"].sum()) if not df.empty else 0.0
    n_days = int(df["event_date"].nunique()) if not df.empty else 0
    beh_rows = ""
    if not df.empty:
        totals = df.groupby("activity")["event_duration"].agg(["count", "sum"]).sort_values("sum", ascending=False)
        for act, r in totals.iterrows():
            beh_rows += f"<tr><td>{html.escape(str(act))}</td><td>{int(r['count'])}</td><td>{float(r['sum']):.1f} min</td></tr>"
    sig_rows = ""
    for s in (signals or []):
        chg = f"{s['change_pct']:+.0f}%" if s["change_pct"] is not None else "Building baseline"
        sig_rows += f"<tr><td>{html.escape(s['activity'])}</td><td>{s['recent']:.1f} min/day</td><td>{html.escape(chg)}</td></tr>"
    stab = f"{bdi['stability_score']:.1f} / 100" if bdi["stability_score"] is not None else "Building"
    dom = bdi.get("domains") or {}
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>Purrception Welfare Report — {cat_name}</title>
<style>
body{{font-family:system-ui,-apple-system,sans-serif;color:#19334D;background:#FFFFFF;max-width:860px;margin:2rem auto;padding:0 1.5rem;line-height:1.5;}}
h1{{margin:0;font-size:1.55rem;letter-spacing:.03em;}} h2{{margin-top:1.6rem;font-size:1.05rem;border-bottom:2px solid #E9B947;padding-bottom:.25rem;}}
.meta{{color:#667586;font-size:.86rem;margin-top:.2rem;}}
.grid{{display:grid;grid-template-columns:repeat(4,1fr);gap:.75rem;margin:1rem 0;}}
.box{{border:1px solid #DCDDD5;border-radius:10px;padding:.75rem;}} .k{{font-size:.7rem;text-transform:uppercase;color:#667586;font-weight:700;}} .v{{font-size:1.25rem;font-weight:800;margin-top:.2rem;}}
table{{width:100%;border-collapse:collapse;margin-top:.5rem;}} th,td{{border-bottom:1px solid #DCDDD5;padding:.45rem .6rem;text-align:left;font-size:.88rem;}} th{{color:#667586;font-size:.74rem;text-transform:uppercase;}}
.note{{background:#F5F2E9;border-left:4px solid #E9B947;padding:.75rem 1rem;font-size:.84rem;margin-top:1rem;}}
@media print{{body{{margin:0;}}}}
</style></head><body>
<h1>PURRCEPTION — Feline Behavioral Diversity Index (BDI) Report</h1>
<div class="meta">Subject: <strong>{cat_name}</strong> (Domestic <em>Felis catus</em> proxy) · Dual-MCU TinyML IMU &amp; Acoustic Bio-Logging · Generated: {gen_date} · Data span: {n_days} day(s)</div>
<div class="grid">
  <div class="box"><div class="k">Normalized BDI</div><div class="v">{bdi['score']:.1f}%</div></div>
  <div class="box"><div class="k">Shannon H' (k=5)</div><div class="v">{bdi['shannon_h']:.3f} / {bdi['max_h']:.3f}</div></div>
  <div class="box"><div class="k">Resting Share</div><div class="v">{bdi['resting_pct']:.1f}%</div></div>
  <div class="box"><div class="k">Active Duration</div><div class="v">{active_min:.1f} min</div></div>
</div>
<h2>Behavioral Diversity &amp; Five Domains Assessment ({html.escape(bdi['tier'])})</h2>
<table><tr><th>Indicator / Domain</th><th>Framework</th><th>Value</th></tr>
<tr><td>Behavioral Diversity Index — BDI = (H' / ln 5) &times; 100</td><td>Miller et al. (2020); Shepherdson et al. (1993)</td><td>{bdi['score']:.1f}% (H' = {bdi['shannon_h']:.3f})</td></tr>
<tr><td>Resting Share (Excluded from H')</td><td>Miller et al. (2020)</td><td>{bdi['resting_pct']:.1f}% ({bdi['resting_minutes']:.1f} min)</td></tr>
<tr><td>Domain 1: Nutrition (Eating + Drinking)</td><td>Mellor et al. (2020) Five Domains</td><td>{dom.get('nutrition_min', 0.0):.1f} min</td></tr>
<tr><td>Domain 3: Health (Grooming + Resting)</td><td>Mellor et al. (2020) Five Domains</td><td>{dom.get('health_min', 0.0):.1f} min</td></tr>
<tr><td>Domain 4: Behavioral Interactions (Moving + Playing)</td><td>Mellor et al. (2020) Five Domains</td><td>{dom.get('interactions_min', 0.0):.1f} min</td></tr>
<tr><td>Crepuscular Alignment (05:00–08:00 &amp; 17:00–20:00)</td><td>Supporting Circadian Context</td><td>{bdi['crepuscular_score']:.1f} / 100 ({bdi['crepuscular_pct']:.0f}% active)</td></tr>
<tr><td>Routine Stability (Rolling Z-Score)</td><td>Supporting Longitudinal Context</td><td>{html.escape(stab)}</td></tr></table>
<h2>Behavioral Distribution ({len(df)} Episodes · {total_min:.1f} min Total)</h2>
<table><tr><th>Behavior</th><th>Episodes</th><th>Total Duration</th></tr>{beh_rows or '<tr><td colspan="3">No episodes recorded.</td></tr>'}</table>
<h2>Habit Baselines &amp; Shifts</h2>
<table><tr><th>Behavior</th><th>Recent 3-Day Avg</th><th>Shift vs Baseline</th></tr>{sig_rows or '<tr><td colspan="3">Insufficient multi-day baseline data.</td></tr>'}</table>
{"<h2>Environmental Context</h2><p>" + html.escape(weather_line) + "</p>" if weather_line else ""}
<div class="note"><strong>Non-Diagnostic Notice:</strong> Purrception Behavioral Diversity Index (BDI) scores and Five Domains summaries are observational welfare indicators grounded in Shepherdson et al. (1993), Miller et al. (2020), and Mellor et al. (2020), not veterinary or medical diagnoses.</div>
</body></html>"""


# ========================================================================= #
# 1. OVERVIEW — Monitoring Command Center (2x2 Stats + BDI + Environment)
# ========================================================================= #
def render_overview(df, data=None):
    if df.empty:
        st.markdown(
            '<div class="pr-card">'
            '<div class="pr-kicker">Daily summary &amp; behavioral assessment</div>'
            '<div class="pr-sec-desc" style="margin-top:.3rem;">Summaries, Behavioral Diversity Index (BDI) scoring, and charts will populate once the collar logs its first completed episodes.</div>'
            '</div>',
            unsafe_allow_html=True,
        )
        return

    signals = mw.health_signals(df)
    bdi = mw.behavioral_diversity_index(df)
    n_obs = sum(1 for s in signals if s["change_pct"] is not None and abs(s["change_pct"]) >= 30)
    active_min = float(df[~df["activity"].isin(_REST_SET)]["event_duration"].sum())
    n_behaviors = int(df["activity"].nunique())

    # 2x2 Daily Summary Stat Grid (matching mockup)
    st.markdown(
        '<div class="pr-metric-grid-2">'
        '<div class="pr-metric">'
        '<div class="pr-metric-lbl">Recorded Episodes</div>'
        f'<div class="pr-metric-val">{len(df)}</div>'
        '</div>'
        '<div class="pr-metric">'
        '<div class="pr-metric-lbl">Active Minutes</div>'
        f'<div class="pr-metric-val">{active_min:.1f}</div>'
        '</div>'
        '<div class="pr-metric">'
        '<div class="pr-metric-lbl">Behaviors</div>'
        f'<div class="pr-metric-val">{n_behaviors}</div>'
        '</div>'
        '<div class="pr-metric">'
        '<div class="pr-metric-lbl">Health Observations</div>'
        f'<div class="pr-metric-val">{n_obs}</div>'
        '</div>'
        '</div>',
        unsafe_allow_html=True,
    )

    # Compact Behavioral Diversity + Environmental Context row
    c_bdi, c_env = st.columns([1.45, 1], gap="medium")
    score = bdi["score"]
    tier_cls = "pr-status-ok" if score >= 75 else ("pr-status-warn" if score >= 50 else "pr-status-off")
    is_prov = (bdi["n_days"] < 4) or (bdi["stability_score"] is None)
    data_tag = f"{bdi['n_days']} day{'s' if bdi['n_days'] != 1 else ''} · {'Provisional' if is_prov else 'Supported'}"

    with c_bdi:
        stab_txt = f"{bdi['stability_score']:.0f}/100" if bdi["stability_score"] is not None else "Building"
        st.markdown(
            '<div class="pr-card" style="height:100%;">'
            '<div style="display:flex;align-items:center;justify-content:space-between;gap:.5rem;flex-wrap:wrap;">'
            '<div class="pr-kicker">Behavioral Diversity Index (BDI)</div>'
            f'<span class="pr-status {tier_cls}">{html.escape(bdi["tier"])}</span>'
            '</div>'
            '<div class="pr-sec-desc" style="margin:.15rem 0 .35rem;">Normalized Shannon diversity (<em>H\'</em> / ln 5) across 5 active behaviors; Resting tracked separately.</div>'
            '<div style="display:flex;align-items:baseline;gap:.65rem;margin:.2rem 0 .5rem;flex-wrap:wrap;">'
            f'<span style="font-size:2.1rem;font-weight:800;color:var(--pr-ink-hi);line-height:1;">{score:.1f}%</span>'
            f'<span style="font-size:.88rem;color:var(--pr-muted);font-weight:600;">H\' = {bdi["shannon_h"]:.2f} / {bdi["max_h"]:.2f}</span>'
            f'<span class="pr-status pr-status-mut">{html.escape(data_tag)}</span>'
            '</div>'
            '<div style="display:grid;grid-template-columns:repeat(3,1fr);gap:.5rem;padding-top:.65rem;border-top:1px solid var(--pr-line);font-size:.78rem;">'
            f'<div><div class="pr-ep-k">Resting (Sep.)</div><div class="pr-ep-v">{bdi["resting_pct"]:.0f}%</div></div>'
            f'<div><div class="pr-ep-k">Crepuscular</div><div class="pr-ep-v">{bdi["crepuscular_score"]:.0f}/100</div></div>'
            f'<div><div class="pr-ep-k">Stability</div><div class="pr-ep-v">{html.escape(stab_txt)}</div></div>'
            '</div>'
            '</div>',
            unsafe_allow_html=True,
        )

    with c_env:
        wdf = mw.weather_dataframe(data)
        weather_line = mw.weather_caption(mw.window_weather(wdf, df["event_date"].unique()))
        wx_txt = html.escape(weather_line) if weather_line else "Station ambient weather readings will sync automatically when connected."
        st.markdown(
            '<div class="pr-card" style="height:100%;">'
            '<div class="pr-kicker">Environmental context · Olongapo City, PH</div>'
            f'<div style="font-size:.9rem;font-weight:700;color:var(--pr-ink-hi);margin:.4rem 0 .35rem;">{wx_txt}</div>'
            '<div class="pr-sec-desc">Ambient temperature and rainfall in Olongapo City help interpret natural changes in activity and rest.</div>'
            '</div>',
            unsafe_allow_html=True,
        )


# ========================================================================= #
# 2. ACTIVITY ANALYTICS — Global Date Range + 5-Part Structured Analytics
# ========================================================================= #
def render_activity(df, data=None):
    _section_header(
        "Activity Analytics",
        "Behavioral Distribution, Timeline & Trends",
        "Filter by date range to analyze behavioral duration, 24-hour activity rhythm, environmental correlations, and historical trends.",
    )
    if df.empty:
        st.markdown(
            '<div class="pr-card">'
            '<div class="pr-kicker">No activity data</div>'
            '<div class="pr-sec-desc" style="margin-top:.3rem;">Activity analytics will appear once the collar records completed behavioral episodes.</div>'
            '</div>',
            unsafe_allow_html=True,
        )
        return

    # Global Date-Range Selector applying to EVERY chart on Activity Analytics
    pure_dates = pd.to_datetime(df["event_date"]).dt.date
    lo, hi = pure_dates.min(), pure_dates.max()
    fc1, fc2 = st.columns([1.6, 1.4], vertical_alignment="bottom")
    with fc1:
        preset = st.segmented_control(
            "Date window",
            ["Today", "Last 7 days", "Last 30 days", "All time"],
            default="All time",
            selection_mode="single",
            label_visibility="collapsed",
            key="pr_act_preset",
        )
    if preset == "Today":
        init_rng = (hi, hi)
    elif preset == "Last 7 days":
        init_rng = (max(lo, hi - datetime.timedelta(days=6)), hi)
    elif preset == "Last 30 days":
        init_rng = (max(lo, hi - datetime.timedelta(days=29)), hi)
    else:
        init_rng = (lo, hi)

    with fc2:
        picked_rng = st.date_input(
            "Date range",
            value=init_rng,
            min_value=lo,
            max_value=hi,
            label_visibility="collapsed",
            key=f"pr_act_dates_{preset or 'all'}",
        )
    if isinstance(picked_rng, (tuple, list)):
        start_d, end_d = picked_rng[0], picked_rng[-1]
    else:
        start_d = end_d = picked_rng

    sub = df[(pure_dates >= start_d) & (pure_dates <= end_d)].copy()
    if sub.empty:
        st.info("No episodes recorded in the selected date range.")
        return

    acts = sorted(sub["activity"].unique())
    colours = mw.activity_colors(acts)
    total_min = float(sub["event_duration"].sum())
    n_episodes = len(sub)
    n_days = int(sub["event_date"].nunique())
    top_s = sub["activity"].value_counts()
    top_beh = str(top_s.index[0]) if not top_s.empty else "—"
    top_cnt = int(top_s.iloc[0]) if not top_s.empty else 0

    # A. Analytics Summary (4 cards)
    st.markdown(
        '<div class="pr-metric-grid">'
        '<div class="pr-metric">'
        '<div class="pr-metric-lbl">Total Recorded Minutes</div>'
        f'<div class="pr-metric-val">{total_min:.1f} <span style="font-size:.8rem;color:var(--pr-muted);">min</span></div>'
        f'<div class="pr-metric-sub">Across {n_days} recorded day{"s" if n_days != 1 else ""}</div>'
        '</div>'
        '<div class="pr-metric">'
        '<div class="pr-metric-lbl">Total Episodes</div>'
        f'<div class="pr-metric-val">{n_episodes}</div>'
        '<div class="pr-metric-sub">Completed intervals</div>'
        '</div>'
        '<div class="pr-metric">'
        '<div class="pr-metric-lbl">Most Frequent Behavior</div>'
        f'<div class="pr-metric-val" style="font-size:1.25rem;">{html.escape(top_beh)}</div>'
        f'<div class="pr-metric-sub">{top_cnt} episode{"s" if top_cnt != 1 else ""}</div>'
        '</div>'
        '<div class="pr-metric">'
        '<div class="pr-metric-lbl">Distinct Behaviors</div>'
        f'<div class="pr-metric-val">{len(acts)}</div>'
        f'<div class="pr-metric-sub">{html.escape(", ".join(acts[:4]))}</div>'
        '</div>'
        '</div>',
        unsafe_allow_html=True,
    )

    # B. Behavioral Distribution + C. 24-Hour Daily Activity Timeline
    with st.container(border=True):
        st.markdown(
            '<div class="pr-chart-title">Behavioral distribution</div>'
            '<div class="pr-chart-desc">Total recorded minutes spent per detected behavioral class across the selected range.</div>',
            unsafe_allow_html=True,
        )
        st.altair_chart(mw.activity_totals(sub, colors=colours, height=300), use_container_width=True)

    with st.container(border=True):
        st.markdown(
            '<div class="pr-chart-title">Crepuscular activity rhythm (Leopard Cat dawn/dusk profile)</div>'
            '<div class="pr-chart-desc">Active (non-resting) minutes grouped by hour of day. Wild <em>Prionailurus javanensis</em> dawn (05:00–08:00) and dusk (17:00–20:00) peak windows are highlighted; unrecorded hours remain blank.</div>',
            unsafe_allow_html=True,
        )
        hdf = mw.hourly_activity(sub)
        if hdf["minutes"].sum() > 0:
            st.altair_chart(mw.crepuscular_profile(hdf, height=280), use_container_width=True)
        else:
            st.markdown(
                '<div class="pr-sec-desc" style="padding:.8rem 0;">No active (non-resting) minutes recorded in this window.</div>',
                unsafe_allow_html=True,
            )

    # D. Environmental Correlations
    wdf = mw.weather_dataframe(data)
    wx_dates = sub["event_date"].unique()
    weather_line = mw.weather_caption(mw.window_weather(wdf, wx_dates))
    with st.container(border=True):
        st.markdown(
            '<div class="pr-chart-title">Environmental correlations</div>'
            '<div class="pr-chart-desc">Compares daily active duration against ambient temperature and rainfall when multi-day weather logs exist.</div>',
            unsafe_allow_html=True,
        )
        if not wdf.empty and n_days >= 2:
            day_act = sub[~sub["activity"].isin(_REST_SET)].groupby("event_date", as_index=False)["event_duration"].sum()
            w_day = wdf[["event_date", "tempC", "rainy"]].copy()
            merged = pd.merge(day_act, w_day, on="event_date", how="inner")
            if len(merged) >= 2:
                st.dataframe(
                    merged.rename(columns={"event_date": "Date", "event_duration": "Active min", "tempC": "Avg Temp (°C)", "rainy": "Rain"}),
                    use_container_width=True,
                    hide_index=True,
                )
            else:
                st.markdown(f'<div class="pr-sec-desc">{html.escape(weather_line or "Collecting multi-day paired weather & activity logs.")}</div>', unsafe_allow_html=True)
        else:
            msg = weather_line if weather_line else "No ambient weather logs recorded in this range yet."
            st.markdown(
                f'<div class="pr-sec-desc"><strong>Current environmental context:</strong> {html.escape(msg)}<br>'
                'Multi-day correlation analysis requires at least 2 days with paired weather and activity logs.</div>',
                unsafe_allow_html=True,
            )

    # E. Historical Trends (Daily / Weekly / Monthly)
    with st.container(border=True):
        tr_l, tr_r = st.columns([1.8, 1.2], vertical_alignment="center")
        with tr_l:
            st.markdown(
                '<div class="pr-chart-title">Historical trends</div>'
                '<div class="pr-chart-desc">Compare cumulative recorded minutes across days, weeks, or months.</div>',
                unsafe_allow_html=True,
            )
        with tr_r:
            gran = st.segmented_control(
                "Trend granularity",
                ["Daily", "Weekly", "Monthly"],
                default="Daily",
                selection_mode="single",
                label_visibility="collapsed",
                key="pr_act_gran",
            )
        if n_days >= 2:
            if gran == "Weekly":
                tmp = sub.copy()
                tmp["period"] = pd.to_datetime(tmp["event_date"]).dt.to_period("W").apply(lambda p: p.start_time)
                tdf = tmp.groupby("period", as_index=False)["event_duration"].sum().sort_values("period")
                st.altair_chart(mw.bar(tdf, "period", "event_duration", "minutes", temporal=True, time_format="%d %b"), use_container_width=True)
            elif gran == "Monthly":
                tmp = sub.copy()
                tmp["period"] = pd.to_datetime(tmp["event_date"]).dt.to_period("M").apply(lambda p: p.start_time)
                tdf = tmp.groupby("period", as_index=False)["event_duration"].sum().sort_values("period")
                st.altair_chart(mw.bar(tdf, "period", "event_duration", "minutes", temporal=True, time_format="%b %Y"), use_container_width=True)
            else:
                tdf = sub.groupby("event_date", as_index=False)["event_duration"].sum().sort_values("event_date")
                tdf["event_date"] = pd.to_datetime(tdf["event_date"])
                st.altair_chart(mw.bar(tdf, "event_date", "event_duration", "minutes", temporal=True, time_format="%d %b"), use_container_width=True)
        else:
            st.markdown(
                f'<div class="pr-sec-desc" style="padding:.65rem 0;">'
                f'<strong>Limited-data state:</strong> Only {n_days} day of data exists in the selected range. '
                'Daily, weekly, and monthly trend comparisons appear automatically once 2+ days are recorded.</div>',
                unsafe_allow_html=True,
            )


# ========================================================================= #
# 3. BEHAVIORAL DIVERSITY INDEX (BDI) — Shannon H' + Five Domains + Report
# ========================================================================= #
def render_behavioral_assessment(df, data=None):
    _section_header(
        "Behavioral Diversity Index (BDI) · Felid Welfare Framework",
        "Behavioral Diversity & Five Domains Welfare Assessment",
        "Peer-reviewed Shannon–Wiener Behavioral Diversity Index (Shepherdson et al., 1993; Miller et al., 2020) paired with Mellor et al.'s (2020) Five Domains Model for pet cats, shelters, and wildlife rehabilitation.",
    )
    if df.empty:
        st.markdown(
            '<div class="pr-card">'
            '<div class="pr-kicker">Awaiting behavioral records</div>'
            '<div class="pr-sec-desc" style="margin-top:.3rem;">Not enough behavioral data logged yet to compute the Behavioral Diversity Index.</div>'
            '</div>',
            unsafe_allow_html=True,
        )
        return

    signals = mw.health_signals(df)
    bdi = mw.behavioral_diversity_index(df)
    wdf = mw.weather_dataframe(data)
    weather_line = mw.weather_caption(mw.window_weather(wdf, df["event_date"].unique()))

    # 1. Normalized BDI Hero Card (0–100% Pielou Evenness + Raw Shannon H')
    score = bdi["score"]
    tier_cls = "pr-status-ok" if score >= 75 else ("pr-status-warn" if score >= 50 else "pr-status-off")
    bar_cls = "pr-bar-fill" if score >= 50 else "pr-bar-fill pr-bar-fill-off"
    is_provisional = (bdi["n_days"] < 4) or (bdi["stability_score"] is None)
    support_cls = "pr-status-warn" if is_provisional else "pr-status-ok"
    support_lbl = (
        f"Provisional · Based on {bdi['n_days']} day{'s' if bdi['n_days'] != 1 else ''} of data"
        if is_provisional
        else f"Supported · Based on {bdi['n_days']} days of data"
    )
    stab_val = f"{bdi['stability_score']:.0f} / 100" if bdi["stability_score"] is not None else "Building"
    dom = bdi.get("domains") or {}

    st.markdown(
        '<div class="pr-rri-hero">'
        '<div class="pr-kicker">Behavioral Diversity Index (BDI) · Pielou Normalized Shannon Entropy (k = 5 Active Classes)</div>'
        '<div class="pr-rri-top">'
        '<div>'
        f'<span class="pr-rri-score">{score:.1f}%</span>'
        f'<span class="pr-rri-denom">H\' = {bdi["shannon_h"]:.3f} / {bdi["max_h"]:.3f}</span>'
        '</div>'
        '<div style="display:flex;gap:.45rem;flex-wrap:wrap;align-items:center;">'
        f'<span class="pr-status pr-status-mut">{bdi["active_classes_seen"]} / 5 Active Classes</span>'
        f'<span class="pr-status {support_cls}">{html.escape(support_lbl)}</span>'
        f'<span class="pr-status {tier_cls}">{html.escape(bdi["tier"])}</span>'
        '</div>'
        '</div>'
        f'<div class="pr-bar-track"><div class="{bar_cls}" style="width:{min(100.0, max(0.0, score)):.1f}%;"></div></div>'
        '<div class="pr-rri-note">'
        '<strong>Scientific Basis (Shepherdson et al., 1993; Miller et al., 2020; Mellor et al., 2020):</strong> '
        'Computed across the 5 active species-typical behaviors (Eating, Drinking, Moving, Grooming, Playing) '
        'with <strong>Resting displayed separately</strong> so natural 14–16 hr feline sleep does not distort diversity. '
        'Observational welfare tool — <em>not a veterinary or medical diagnosis</em>.'
        '</div>'
        '</div>',
        unsafe_allow_html=True,
    )

    # 2. Core BDI Metrics + Separate Resting % & Supporting Context
    st.markdown('<div class="pr-kicker" style="margin:.4rem 0 .45rem;">Diversity metrics &amp; supporting welfare context</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="pr-metric-grid">'
        '<div class="pr-metric">'
        '<div class="pr-metric-lbl">Resting Share (Separate)</div>'
        f'<div class="pr-metric-val">{bdi["resting_pct"]:.1f}%</div>'
        f'<div class="pr-metric-sub">{bdi["resting_minutes"]:.1f} min resting excluded from H\' so natural sleep never skews BDI.</div>'
        '</div>'
        '<div class="pr-metric">'
        '<div class="pr-metric-lbl">Crepuscular Alignment</div>'
        f'<div class="pr-metric-val">{bdi["crepuscular_score"]:.0f} <span style="font-size:.82rem;color:var(--pr-muted);">/ 100</span></div>'
        f'<div class="pr-metric-sub">{bdi["crepuscular_pct"]:.0f}% of active minutes fall in dawn (05–08) &amp; dusk (17–20) peaks.</div>'
        '</div>'
        '<div class="pr-metric">'
        '<div class="pr-metric-lbl">Routine Stability</div>'
        f'<div class="pr-metric-val">{html.escape(stab_val)}</div>'
        '<div class="pr-metric-sub">Rolling z-score stability against the subject\'s own historical baseline.</div>'
        '</div>'
        '</div>',
        unsafe_allow_html=True,
    )

    # 3. Five Domains Model Mapping (Mellor et al., 2020) + Active Proportions p_i
    st.markdown('<div class="pr-kicker" style="margin:.75rem 0 .45rem;">Five Domains Welfare Mapping (Mellor et al., 2020)</div>', unsafe_allow_html=True)
    props = bdi.get("active_proportions") or {}
    st.markdown(
        '<div class="pr-metric-grid">'
        '<div class="pr-metric">'
        '<div class="pr-metric-lbl">Domain 1 · Nutrition</div>'
        f'<div class="pr-metric-val">{dom.get("nutrition_min", 0.0):.1f} <span style="font-size:.82rem;color:var(--pr-muted);">min</span></div>'
        f'<div class="pr-metric-sub">Eating (p = {props.get("Eating", 0.0):.2f}) &amp; Drinking (p = {props.get("Drinking", 0.0):.2f})</div>'
        '</div>'
        '<div class="pr-metric">'
        '<div class="pr-metric-lbl">Domain 3 · Health</div>'
        f'<div class="pr-metric-val">{dom.get("health_min", 0.0):.1f} <span style="font-size:.82rem;color:var(--pr-muted);">min</span></div>'
        f'<div class="pr-metric-sub">Grooming (p = {props.get("Grooming", 0.0):.2f}) &amp; Resting ({bdi["resting_minutes"]:.1f} min)</div>'
        '</div>'
        '<div class="pr-metric">'
        '<div class="pr-metric-lbl">Domain 4 · Behavioral Interactions</div>'
        f'<div class="pr-metric-val">{dom.get("interactions_min", 0.0):.1f} <span style="font-size:.82rem;color:var(--pr-muted);">min</span></div>'
        f'<div class="pr-metric-sub">Moving (p = {props.get("Moving", 0.0):.2f}) &amp; Playing (p = {props.get("Playing", 0.0):.2f})</div>'
        '</div>'
        '</div>',
        unsafe_allow_html=True,
    )

    # 4. Individual Explanations (collapsible)
    with st.expander("Scientific basis, BDI formula & limitations"):
        st.markdown(_bdi_interpretation(bdi), unsafe_allow_html=True)

    # 5. Historical Changes (Habit Baselines & Shifts)
    _section_header("Historical Changes", "Individual Habit Baselines", "Compares the last 3 complete days against this cat's rolling 14-day baseline.")
    if signals:
        cards = []
        for s in signals:
            chg = s["change_pct"]
            if chg is None:
                pill_cls, pill_txt = "pr-status-mut", "Building baseline"
            elif abs(chg) >= 30:
                pill_cls, pill_txt = "pr-status-warn", f"{chg:+.0f}% vs usual"
            else:
                pill_cls, pill_txt = "pr-status-ok", f"{chg:+.0f}% vs usual"
            cards.append(
                '<div class="pr-metric">'
                f'<div class="pr-metric-lbl">{html.escape(s["activity"])}</div>'
                f'<div class="pr-metric-val">{s["recent"]:.0f} <span style="font-size:.8rem;color:var(--pr-muted);">min/day</span></div>'
                f'<span class="pr-status {pill_cls}">{html.escape(pill_txt)}</span>'
                '</div>'
            )
        st.markdown(f'<div class="pr-metric-grid">{"".join(cards)}</div>', unsafe_allow_html=True)
    else:
        st.caption("Collect additional multi-day sessions to populate rolling baseline comparisons.")

    # 6. Recommendations for Observation
    _section_header("Observation Guidance", "Recommendations for Observation", "Actionable next steps derived from current flags and data coverage.")
    recs = list(bdi.get("flags", []))
    for s in signals:
        if s["change_pct"] is not None and abs(s["change_pct"]) >= 30:
            direction = "increased" if s["change_pct"] > 0 else "decreased"
            recs.append(f"{s['activity']} {direction} by {abs(s['change_pct']):.0f}% compared to baseline — review alongside feeding/environmental changes.")
    if is_provisional:
        recs.append(f"Continue collar monitoring for at least {max(1, 4 - bdi['n_days'])} more full day(s) to stabilize the Routine Stability baseline.")
    if not recs:
        recs.append("No anomalous behavioral shifts detected. Continue routine monitoring to maintain baseline accuracy.")
    for rec in recs:
        st.markdown(f'<div class="pr-alert pr-alert-warn">{html.escape(rec)}</div>', unsafe_allow_html=True)

    # Research Report Generator (CSV + Printable HTML/PDF)
    cat_slug = str(df["cat"].iloc[0]).lower().replace(" ", "_")
    ex1, ex2 = st.columns(2, gap="medium")
    with ex1:
        st.download_button(
            label="Export BDI Welfare Data (CSV)",
            data=mw.bdi_report_csv(df, bdi, signals=signals),
            file_name=f"purrception_bdi_{cat_slug}.csv",
            mime="text/csv",
            use_container_width=True,
        )
    with ex2:
        st.download_button(
            label="Export Welfare Research Report (HTML / Print PDF)",
            data=_research_report_html(df, bdi, signals, weather_line=weather_line),
            file_name=f"purrception_bdi_report_{cat_slug}.html",
            mime="text/html",
            use_container_width=True,
        )


# ========================================================================= #
# 4. ACTIVITY HISTORY — Compact Explorer + Search + Timeline + Detail Panel
# ========================================================================= #
def render_history(df, data=None, only_cat=None):
    _section_header(
        "Activity History",
        "Behavioral Data Explorer",
        "Search episodes, zoom the horizontal timeline, inspect full classification metadata, and export research logs.",
    )
    if df.empty:
        st.markdown(
            '<div class="pr-card">'
            '<div class="pr-kicker">No historical records</div>'
            '<div class="pr-sec-desc" style="margin-top:.3rem;">Historical logs will populate as soon as the collar syncs completed episodes.</div>'
            '</div>',
            unsafe_allow_html=True,
        )
        return

    pure_dates = pd.to_datetime(df["event_date"]).dt.date
    lo, hi = pure_dates.min(), pure_dates.max()
    default_start = max(lo, hi - datetime.timedelta(days=6))

    # Compact filter bar: Presets + Date Picker + Search
    c_pre, c_dt, c_q = st.columns([1.3, 1.2, 1.3], vertical_alignment="bottom")
    with c_pre:
        preset = st.segmented_control(
            "Range preset",
            ["Today", "Last 7 days", "All time"],
            default="Last 7 days",
            selection_mode="single",
            label_visibility="collapsed",
            key="pr_hist_preset",
        )
    if preset == "Today":
        init_range = (hi, hi)
    elif preset == "All time":
        init_range = (lo, hi)
    else:
        init_range = (default_start, hi)

    with c_dt:
        date_range = st.date_input(
            label="Date range",
            value=init_range,
            min_value=lo,
            max_value=hi,
            label_visibility="collapsed",
            key=f"pr_hist_dates_{preset or 'default'}",
        )
    with c_q:
        search_q = st.text_input(
            "Search episodes",
            placeholder="Search behavior, date, or source...",
            label_visibility="collapsed",
            key="pr_hist_search",
        ).strip().lower()

    if isinstance(date_range, (tuple, list)):
        start_date, end_date = date_range[0], date_range[-1]
    else:
        start_date = end_date = date_range

    window = df[(pure_dates >= start_date) & (pure_dates <= end_date)].copy()
    span_days = (end_date - start_date).days + 1
    period_str = (
        start_date.strftime("%b %d, %Y")
        if start_date == end_date
        else f"{start_date.strftime('%b %d')} – {end_date.strftime('%b %d, %Y')}"
    )

    acts = sorted(df["activity"].unique())
    colours = mw.activity_colors(acts)
    filter_choice = st.segmented_control(
        "Behavior filters",
        ["All"] + acts,
        default="All",
        selection_mode="single",
        label_visibility="collapsed",
        key="pr_hist_filter",
    )
    shown = acts if (not filter_choice or filter_choice == "All") else [filter_choice]
    filtered = mw.filter_by_activity(window, shown)
    if search_q:
        filtered = filtered[
            filtered["activity"].str.lower().str.contains(search_q, na=False)
            | filtered["event_date"].str.lower().str.contains(search_q, na=False)
        ]

    if filtered.empty:
        st.info("No episodes match the selected period, behavior filter, and search query.")
        return

    # History Summary (4 compact metrics)
    active_min = float(filtered[~filtered["activity"].isin(_REST_SET)]["event_duration"].sum())
    top_series = filtered["activity"].value_counts()
    top_act = str(top_series.index[0]) if not top_series.empty else "—"
    top_cnt = int(top_series.iloc[0]) if not top_series.empty else 0

    st.markdown(
        '<div class="pr-metric-grid">'
        '<div class="pr-metric">'
        '<div class="pr-metric-lbl">Selected Date Range</div>'
        f'<div class="pr-metric-val" style="font-size:1.1rem;">{html.escape(period_str)}</div>'
        f'<div class="pr-metric-sub">{span_days} day{"s" if span_days != 1 else ""}</div>'
        '</div>'
        '<div class="pr-metric">'
        '<div class="pr-metric-lbl">Total Episodes</div>'
        f'<div class="pr-metric-val">{len(filtered)}</div>'
        '<div class="pr-metric-sub">Matching filters</div>'
        '</div>'
        '<div class="pr-metric">'
        '<div class="pr-metric-lbl">Most Frequent</div>'
        f'<div class="pr-metric-val" style="font-size:1.2rem;">{html.escape(top_act)}</div>'
        f'<div class="pr-metric-sub">{top_cnt} episode{"s" if top_cnt != 1 else ""}</div>'
        '</div>'
        '<div class="pr-metric">'
        '<div class="pr-metric-lbl">Active Minutes</div>'
        f'<div class="pr-metric-val">{active_min:.1f} <span style="font-size:.8rem;color:var(--pr-muted);">min</span></div>'
        '<div class="pr-metric-sub">Non-resting duration</div>'
        '</div>'
        '</div>',
        unsafe_allow_html=True,
    )

    # Detailed episode records + weather/device context
    labels = mw.model_labels(data) if data else {}
    raw_records = mw.episode_records(data, labels, only_cat=only_cat) if data else []
    start_iso, end_iso = start_date.isoformat(), end_date.isoformat()
    records = [
        r for r in raw_records
        if start_iso <= r["event_date"] <= end_iso
        and r["activity"] in shown
        and (not search_q or search_q in f"{r['activity']} {r['event_date']} {r['source']}".lower())
    ]

    wdf = mw.weather_dataframe(data)
    cat_meta = {}
    for rec in mw.iter_cats(data or {}):
        cat_meta[rec["name"]] = rec.get("via") or ("Simulated collar" if rec.get("simulated") else "Edge-AI collar")

    # Zoomable Visual Timeline + Clickable/Selectable Episode Detail Panel
    ext = df[(pure_dates >= start_date - datetime.timedelta(days=1)) & (pure_dates <= end_date)]
    ext = mw.filter_by_activity(ext, shown)
    frame = mw.daily_segments(ext)
    frame = frame[(frame["day"] >= start_iso) & (frame["day"] <= end_iso)]
    if span_days > 1:
        frame = mw.trim_sparse_edge_days(frame)

    with st.container(border=True):
        st.markdown(
            '<div class="pr-chart-title">Zoomable visual timeline</div>'
            '<div class="pr-chart-desc">Scroll or drag horizontally to zoom; select an episode below to inspect full device &amp; environmental metadata.</div>',
            unsafe_allow_html=True,
        )
        if not frame.empty:
            n_days = frame["day"].nunique()
            zoom_n = st.session_state.get("timeline_zoom_n", 0)
            st.altair_chart(
                mw.event_timeline(frame, colors=colours, height=max(240, 44 + 28 * n_days), zoom_key=zoom_n),
                use_container_width=True,
                key=f"timeline_{zoom_n}",
            )
        else:
            st.caption("No timeline segments available in this date window.")

        if records:
            opts = [
                f"{r['event_date']} · {r['start_str']}–{r['end_str']} · {r['activity']} ({r['duration_str']})"
                for r in records[:100]
            ]
            chosen_idx = st.selectbox(
                "Inspect episode details",
                range(len(opts)),
                format_func=lambda i: opts[i],
                key="pr_hist_inspector",
            )
            sel = records[chosen_idx]
            conf_txt = f"{sel['confidence']}%" if sel["confidence"] is not None else "Rule-based / N/A"
            dev_txt = f"{sel['source']} · via {cat_meta.get(sel['cat'], 'Collar')}"
            day_wx = mw.weather_caption(mw.window_weather(wdf, [sel["event_date"]])) or "Not recorded"
            st.markdown(
                '<div class="pr-ep-detail" style="margin:.5rem 0 0;">'
                f'<div><div class="pr-ep-k">Behavior</div><div class="pr-ep-v">{html.escape(sel["activity"])}</div></div>'
                f'<div><div class="pr-ep-k">Start &amp; End</div><div class="pr-ep-v">{html.escape(sel["start_str"])} – {html.escape(sel["end_str"])}</div></div>'
                f'<div><div class="pr-ep-k">Duration</div><div class="pr-ep-v">{html.escape(sel["duration_str"])}</div></div>'
                f'<div><div class="pr-ep-k">Confidence</div><div class="pr-ep-v">{html.escape(conf_txt)}</div></div>'
                f'<div><div class="pr-ep-k">Device Info</div><div class="pr-ep-v">{html.escape(dev_txt)}</div></div>'
                f'<div><div class="pr-ep-k">Environment</div><div class="pr-ep-v">{html.escape(day_wx)}</div></div>'
                '</div>',
                unsafe_allow_html=True,
            )

    # Expandable Chronological Episode Log
    st.markdown('<div class="pr-kicker" style="margin:1rem 0 .45rem;">Chronological episode log (click any entry to expand)</div>', unsafe_allow_html=True)
    today_iso = datetime.datetime.now(_PHT).date().isoformat()

    if records:
        by_day = {}
        for r in records:
            by_day.setdefault(r["event_date"], []).append(r)

        for day_str, day_recs in by_day.items():
            dt_obj = datetime.date.fromisoformat(day_str)
            day_label = dt_obj.strftime("%B %d, %Y")
            day_tag = "Today" if day_str == today_iso else dt_obj.strftime("%A")
            day_wx = mw.weather_caption(mw.window_weather(wdf, [day_str])) or "Not recorded"
            items = []
            for idx, r in enumerate(day_recs[:25], start=1):
                conf_txt = f"{r['confidence']}%" if r["confidence"] is not None else "Rule-based / N/A"
                dev_txt = cat_meta.get(r["cat"], "Collar")
                items.append(
                    '<details class="pr-ep-exp">'
                    '<summary>'
                    '<div class="pr-ep-sum-l">'
                    f'<div class="pr-tl-num">{idx}</div>'
                    '<div>'
                    f'<div class="pr-tl-main">{html.escape(r["start_str"])} · {html.escape(r["activity"])}</div>'
                    f'<div class="pr-tl-meta">{html.escape(r["start_str"])} – {html.escape(r["end_str"])} · {html.escape(r["source"])}</div>'
                    '</div>'
                    '</div>'
                    f'<span class="pr-ep-sum-r">{html.escape(r["duration_str"])}</span>'
                    '</summary>'
                    '<div class="pr-ep-detail">'
                    f'<div><div class="pr-ep-k">Behavior</div><div class="pr-ep-v">{html.escape(r["activity"])}</div></div>'
                    f'<div><div class="pr-ep-k">Start &amp; End</div><div class="pr-ep-v">{html.escape(r["start_str"])} – {html.escape(r["end_str"])}</div></div>'
                    f'<div><div class="pr-ep-k">Duration</div><div class="pr-ep-v">{html.escape(r["duration_str"])}</div></div>'
                    f'<div><div class="pr-ep-k">Confidence</div><div class="pr-ep-v">{html.escape(conf_txt)}</div></div>'
                    f'<div><div class="pr-ep-k">Device</div><div class="pr-ep-v">{html.escape(dev_txt)}</div></div>'
                    f'<div><div class="pr-ep-k">Environment</div><div class="pr-ep-v">{html.escape(day_wx)}</div></div>'
                    '</div>'
                    '</details>'
                )
            st.markdown(
                '<div class="pr-day-block">'
                '<div class="pr-day-head">'
                f'<div class="pr-day-title">{html.escape(day_label)}</div>'
                f'<div class="pr-day-tag">{html.escape(day_tag)} · {len(day_recs)} episodes</div>'
                '</div>'
                f'{"".join(items)}'
                '</div>',
                unsafe_allow_html=True,
            )

    cat_slug = str(filtered["cat"].iloc[0]).lower().replace(" ", "_")
    bdi = mw.behavioral_diversity_index(filtered)
    ex1, ex2 = st.columns(2, gap="medium")
    with ex1:
        st.download_button(
            label="Export Filtered History (CSV)",
            data=filtered.to_csv(index=False),
            file_name=f"purrception_history_{cat_slug}_{start_date}_{end_date}.csv",
            mime="text/csv",
            use_container_width=True,
        )
    with ex2:
        st.download_button(
            label="Export Welfare Research Report (HTML / Print PDF)",
            data=_research_report_html(filtered, bdi, mw.health_signals(filtered)),
            file_name=f"purrception_bdi_report_{cat_slug}_{start_date}_{end_date}.html",
            mime="text/html",
            use_container_width=True,
        )


def render(df, data=None):
    render_overview(df, data)
