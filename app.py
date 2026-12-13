"""
CareWatch - early-warning review workflow for diabetes support (SIMULATED DATA).
Streamlit version of the Jupyter notebook prototype.
Not a medical device. No real devices, patient records, SMS, calls or alarms.
"""
import copy
import time

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

st.set_page_config(page_title="CareWatch: diabetes early-warning review (simulated)",
                   page_icon="🩸", layout="wide")

# =====================================================================
# PART 1-2: signals, synthetic data, quality check, personal baseline
# =====================================================================
MINUTES = 120
SIGNALS = {
    "glucose": {"mu": 115, "sd": 9, "floor": 5, "valid": (40, 500)},
    "roc":     {"mu": 0,   "sd": 4, "floor": 2, "valid": (-80, 80)},
    "hr":      {"mu": 74,  "sd": 3, "floor": 2, "valid": (30, 220)},
}
LABELS = {
    "glucose": ("Glucose", "mg/dL"),
    "roc": ("Glucose rate of change", "mg/dL per 15 min"),
    "hr": ("Resting heart rate", "bpm"),
}
ALPHA, Z_LIMIT, STREAK_NEEDED, LEARN_LIMIT = 0.02, 3, 3, 2.5
GAP_AFTER, CLEAR_AFTER, GAP_CLEAR = 3, 6, 3


def generate_readings(scenario="normal", minutes=MINUTES, alert_start=60, seed=42):
    """Synthetic minute-by-minute readings for Patient A. scenario: normal | alert | data."""
    rng = np.random.default_rng(seed)
    glu, hr = 115.0, 74.0
    latent, rows = [], []
    for t in range(minutes):
        in_alert = scenario == "alert" and t >= alert_start
        glu_target = 55 if in_alert else 115 + 8 * np.sin(t / 35)
        hr_target = 93 if in_alert else 74 + 3 * np.sin(t / 18)
        glu += (glu_target - glu) * (0.07 if in_alert else 0.35) + rng.normal(0, 2.2)
        hr += (hr_target - hr) * (0.20 if in_alert else 0.35) + rng.normal(0, 1.6)
        latent.append(glu)
        roc = glu - latent[-16] if len(latent) > 15 else 0.0
        rows.append({"minute": t, "glucose": glu, "roc": roc, "hr": hr})
    df = pd.DataFrame(rows)
    if scenario == "data":
        burst = (df.minute >= 30) & (df.minute < 45)          # device off for 15 minutes
        df.loc[burst, ["glucose", "roc", "hr"]] = np.nan
        outside = ~burst
        for col, spike in [("glucose", 600), ("roc", 120), ("hr", 250)]:
            q = rng.random(minutes)
            df.loc[outside & (q < 0.15), col] = np.nan               # missing
            df.loc[outside & (q >= 0.15) & (q < 0.25), col] = spike  # impossible value
    bad = df.glucose.isna() | (df.glucose > 500)
    df.loc[bad, "roc"] = np.nan
    return df


def quality_status(value, cfg):
    if pd.isna(value):
        return "missing"
    lo, hi = cfg["valid"]
    return "ok" if lo <= value <= hi else "implausible"


def run_baseline(df, signals=SIGNALS):
    """Personal moving baseline: z-score, unusual-streak and data status per signal."""
    out = df.copy()
    for key, cfg in signals.items():
        mu, var = cfg["mu"], cfg["sd"] ** 2
        streak, miss = 0, 0
        rec = {k: [] for k in ["mu", "sd", "z", "streak", "status", "miss_run"]}
        for value in df[key]:
            status = quality_status(value, cfg)
            sd = max(np.sqrt(var), cfg["floor"])
            if status == "ok":
                z = (value - mu) / sd
                streak = streak + 1 if abs(z) > Z_LIMIT else 0
                miss = 0
                if abs(z) < LEARN_LIMIT:            # learn only from normal-looking data
                    d = value - mu
                    mu += ALPHA * d
                    var = (1 - ALPHA) * (var + ALPHA * d * d)
            else:
                z = np.nan
                miss += 1
            for k, v in zip(rec, [mu, sd, z, streak, status, miss]):
                rec[k].append(v)
        for k in rec:
            out[f"{key}_{k}"] = rec[k]
    return out


# =====================================================================
# PART 3: review alerts with time, signal and reason
# =====================================================================
def fmt(key, x):
    return f"{x:+.0f}" if key == "roc" else f"{x:.0f}"


def reason_text(row, flagged):
    parts = []
    for k in flagged:
        label, unit = LABELS[k]
        z = row[f"{k}_z"]
        parts.append(
            f"{label} {fmt(k, row[k])} {unit} is {abs(z):.0f}x this patient's usual variation "
            f"{'above' if z > 0 else 'below'} their personal baseline of "
            f"{fmt(k, row[f'{k}_mu'])} {unit}, for {STREAK_NEEDED}+ readings in a row.")
    return " ".join(parts)


def build_alerts(df):
    alerts, health, gap = [], None, None
    h_clear = g_clear = 0
    for _, row in df.iterrows():
        t = int(row.minute)
        flagged = [k for k in SIGNALS
                   if row[f"{k}_streak"] >= STREAK_NEEDED and row[f"{k}_miss_run"] == 0]
        if flagged:
            level = "priority" if len(flagged) > 1 else "review"
            title = ("Several signals differ from baseline" if level == "priority"
                     else "Signal differs from baseline")
            h_clear = 0
            if health is None:
                health = {"minute": t, "type": "health", "level": level, "title": title,
                          "reason": reason_text(row, flagged), "signals": flagged,
                          "cleared_at": None}
                alerts.append(health)
            elif level == "priority" and health["level"] == "review":
                health.update(level=level, title=title,
                              reason=reason_text(row, flagged), signals=flagged)
        elif health is not None:
            h_clear += 1
            if h_clear >= CLEAR_AFTER:
                health["cleared_at"] = t
                health = None
        gapped = [k for k in SIGNALS if row[f"{k}_miss_run"] >= GAP_AFTER]
        if gapped:
            g_clear = 0
            if gap is None:
                names = ", ".join(LABELS[k][0].lower() for k in gapped)
                gap = {"minute": t, "type": "data", "level": "info", "title": "Device data gap",
                       "reason": f"No usable readings for {names} for {GAP_AFTER}+ minutes. "
                                 "Assessment is paused. Missing data is not treated as normal.",
                       "signals": gapped, "cleared_at": None}
                alerts.append(gap)
        elif gap is not None:
            g_clear += 1
            if g_clear >= GAP_CLEAR:
                gap["cleared_at"] = t
                gap = None
    return pd.DataFrame(alerts, columns=["minute", "type", "level", "title",
                                         "reason", "signals", "cleared_at"])


# =====================================================================
# PART 4: Plotly chart
# =====================================================================
def unusable_runs(status):
    runs, start = [], None
    for i, s in enumerate(status):
        if s != "ok" and start is None:
            start = i
        if s == "ok" and start is not None:
            runs.append((start, i - 1))
            start = None
    if start is not None:
        runs.append((start, len(status) - 1))
    return runs


def plot_readings(scored, alerts, title):
    m = scored["minute"]
    fig = make_subplots(rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.07,
                        subplot_titles=[f"{LABELS[k][0]} ({LABELS[k][1]})" for k in SIGNALS])
    for r, key in enumerate(SIGNALS, 1):
        ok = scored[f"{key}_status"] == "ok"
        y = scored[key].where(ok)                       # unusable -> NaN, so the line breaks
        mu, sd = scored[f"{key}_mu"], scored[f"{key}_sd"]
        fig.add_trace(go.Scatter(x=m, y=mu + 2.5 * sd, line=dict(width=0),
                                 hoverinfo="skip", showlegend=False), row=r, col=1)
        fig.add_trace(go.Scatter(x=m, y=mu - 2.5 * sd, line=dict(width=0), fill="tonexty",
                                 fillcolor="rgba(14,124,123,0.18)", hoverinfo="skip",
                                 name="Learned normal range", showlegend=(r == 1)), row=r, col=1)
        fig.add_trace(go.Scatter(x=m, y=mu, line=dict(color="gray", dash="dot", width=1),
                                 name="Personal baseline", showlegend=(r == 1)), row=r, col=1)
        fig.add_trace(go.Scatter(x=m, y=y, mode="lines", connectgaps=False,
                                 line=dict(color="#0e9b99", width=2),
                                 name=LABELS[key][0], showlegend=False), row=r, col=1)
        flag = (scored[f"{key}_streak"] >= STREAK_NEEDED) & ok
        fig.add_trace(go.Scatter(x=m[flag], y=y[flag], mode="markers",
                                 marker=dict(color="#e0463e", size=6),
                                 name="Differs from baseline", showlegend=(r == 1)), row=r, col=1)
        for a, b in unusable_runs(scored[f"{key}_status"]):
            fig.add_vrect(x0=a - 0.5, x1=b + 0.5, fillcolor="orange", opacity=0.25,
                          line_width=0, row=r, col=1)
    for _, a in alerts[alerts.type == "health"].iterrows():
        for r in (1, 2, 3):
            fig.add_vline(x=a.minute, line=dict(color="#e0463e", dash="dash"), row=r, col=1,
                          annotation_text=(f"{a.level} review alert" if r == 1 else None),
                          annotation_position="top left")
    fig.update_xaxes(range=[0, MINUTES])
    fig.update_layout(height=640, title=title, xaxis3_title="Minute (simulated)",
                      legend=dict(orientation="h", y=-0.12), margin=dict(t=90))
    return fig


# =====================================================================
# PART 5-6: care-team queue, mock consent, patient messages
# =====================================================================
NEXT_STEPS = ["Phone check-in with patient (simulated)",
              "Book a telehealth review (simulated)",
              "Ask patient to check sensor (simulated)",
              "Reviewed, no action needed"]
ESCALATE_AFTER = 15


class CareTeamQueue:
    def __init__(self):
        self.items, self.notifications = [], []

    def _notify(self, minute, text):
        self.notifications.append({"minute": minute, "message": text})

    def load_alerts(self, alerts):
        for i, a in alerts.reset_index(drop=True).iterrows():
            self.items.append({"id": i, "minute": int(a.minute), "type": a.type,
                               "level": a.level, "title": a.title, "reason": a.reason,
                               "status": "new", "acked_at": None, "next_step": None,
                               "done_at": None, "escalated": False})
            who = "care coordinator and caregiver" if a.type == "health" else "care coordinator"
            self._notify(int(a.minute),
                         f"Simulated notification to {who}: {a.title}. No SMS, call or alarm is sent.")

    def tick(self, now):
        for it in self.items:
            if (it["type"] == "health" and it["status"] == "new" and not it["escalated"]
                    and now >= it["minute"] + ESCALATE_AFTER):
                it["escalated"] = True
                self._notify(it["minute"] + ESCALATE_AFTER,
                             f"Alert #{it['id']} not acknowledged after {ESCALATE_AFTER} min: "
                             "reminder to backup coordinator (simulated).")

    def acknowledge(self, item_id, now):
        it = self.items[item_id]
        if it["status"] != "new":
            raise ValueError("Only a new alert can be acknowledged.")
        it["status"], it["acked_at"] = "ack", now

    def record_next_step(self, item_id, step, now):
        it = self.items[item_id]
        if it["status"] != "ack":
            raise ValueError("Acknowledge the alert first.")
        if step not in NEXT_STEPS:
            raise ValueError("Choose a step from the list.")
        it["status"], it["next_step"], it["done_at"] = "done", step, now


class PatientConsent:
    def __init__(self):
        self.history = []

    def give(self, minute):
        self.history.append((minute, "given"))

    def withdraw(self, minute):
        self.history.append((minute, "withdrawn"))

    def is_active(self, minute):
        state = False
        for m, event in self.history:
            if m <= minute:
                state = event == "given"
        return state


def monitored(df, consent):
    return df[df.minute.map(consent.is_active)].reset_index(drop=True)


MESSAGES = {
    "paused": "Monitoring is paused because consent has been withdrawn. "
              "Your care team is not receiving readings.",
    "review": "Your care team has been asked to review your recent readings. This is not a "
              "diagnosis. Please follow your agreed care plan. If you feel unwell, contact your "
              "care team or your local emergency number.",
    "followup": "Your care team has reviewed your recent readings and recorded a follow-up step. "
                "This is not a diagnosis. Please follow your agreed care plan. If you feel unwell, "
                "contact your care team or your local emergency number.",
    "sensor": "We haven't received readings from your device recently. Please check that your "
              "glucose sensor is attached and working.",
    "normal": "Your readings are being shared with your care team. Nothing is needed from you "
              "right now.",
}


def alert_open(a, now):
    ended = a.cleared_at is not None and not pd.isna(a.cleared_at) and a.cleared_at <= now
    return a.minute <= now and not ended


def patient_message(now, alerts, queue, consent):
    if not consent.is_active(now):
        return MESSAGES["paused"]
    al = alerts.reset_index(drop=True)
    for i, a in al.iterrows():
        if a.type == "health" and alert_open(a, now):
            d = queue.items[i]["done_at"]
            return MESSAGES["followup"] if d is not None and d <= now else MESSAGES["review"]
    for _, a in al.iterrows():
        if a.type == "data" and alert_open(a, now):
            return MESSAGES["sensor"]
    return MESSAGES["normal"]


# =====================================================================
# PART 7: evaluation on labelled synthetic days
# =====================================================================
EVENT_START, WARMUP = 80, 40


def make_case(case_id, rng, n_events=12):
    is_event = case_id < n_events
    low_base = (not is_event) and case_id % 4 == 0
    gb = rng.uniform(72, 78) if low_base else rng.uniform(100, 180)
    dG, dH = rng.uniform(30, 70), rng.uniform(5, 15)
    t = np.arange(MINUTES)
    ramp = np.clip((t - EVENT_START + 1) / 25, 0, 1) if is_event else np.zeros(MINUTES)
    glu = gb - dG * ramp + rng.normal(0, 2.2, MINUTES)
    hr = 74 + dH * ramp + rng.normal(0, 1.6, MINUTES)
    roc = np.full(MINUTES, np.nan)
    roc[15:] = glu[15:] - glu[:-15]
    df = pd.DataFrame({"minute": t, "glucose": glu, "roc": roc, "hr": hr})
    if not is_event:
        df.loc[rng.random(MINUTES) < 0.04, "glucose"] -= 40
        for col in ["glucose", "roc", "hr"]:
            df.loc[rng.random(MINUTES) < 0.12, col] = np.nan
        df.loc[df.glucose.isna(), "roc"] = np.nan
    return is_event, df


def personal_alert_minutes(df):
    sig = copy.deepcopy(SIGNALS)
    for k in ["glucose", "hr"]:
        sig[k]["mu"] = float(df[k].dropna().iloc[0])
    s = run_baseline(df, signals=sig)
    flag = pd.Series(False, index=s.index)
    for k in SIGNALS:
        flag |= (s[f"{k}_streak"] >= STREAK_NEEDED) & (s[f"{k}_miss_run"] == 0)
    return s.minute[flag].tolist()


def fixed_alert_minutes(df):
    minutes, count = [], 0
    for m, v in zip(df.minute, df.glucose):
        if quality_status(v, SIGNALS["glucose"]) != "ok":
            continue
        count = count + 1 if v < 70 else 0
        if count >= 3:
            minutes.append(m)
    return minutes


@st.cache_data(show_spinner=False)
def evaluate_rules(n_events=12, n_non=12, seed=7):
    rng = np.random.default_rng(seed)
    res = {"Fixed threshold (glucose below 70 for 3 readings)": dict(hit=0, fa=0, d=[]),
           "Personal baseline (3 readings beyond 3x usual variation)": dict(hit=0, fa=0, d=[])}
    fns = list(zip(res.keys(), [fixed_alert_minutes, personal_alert_minutes]))
    for cid in range(n_events + n_non):
        is_event, df = make_case(cid, rng, n_events)
        for name, fn in fns:
            at = [m for m in fn(df) if m >= WARMUP]
            before = [m for m in at if m < EVENT_START]
            after = [m for m in at if m >= EVENT_START]
            r = res[name]
            if is_event:
                if after:
                    r["hit"] += 1
                    r["d"].append(after[0] - EVENT_START)
                if before:
                    r["fa"] += 1
            elif at:
                r["fa"] += 1
    return pd.DataFrame([{
        "Rule": n, "Simulated falls detected": f"{r['hit']} of {n_events}",
        "Days with a false alert": f"{r['fa']} of {n_events + n_non}",
        "Median delay (min)": float(np.median(r["d"])) if r["d"] else None,
    } for n, r in res.items()])


# =====================================================================
# APP STATE
# =====================================================================
ss = st.session_state
SCENARIOS = {"normal": "Normal day",
             "alert": "Alert example (falling glucose)",
             "data": "Missing / noisy data"}


def recompute():
    raw = generate_readings(ss.scenario)
    ss.scored = run_baseline(monitored(raw, ss.consent))
    ss.alerts = build_alerts(ss.scored)


def rebuild_queue():
    new = CareTeamQueue()
    new.load_alerts(ss.alerts)
    old = ss.get("queue")
    if old:                                   # keep what the care team already did
        done = {(i["type"], i["minute"]): i for i in old.items}
        for it in new.items:
            o = done.get((it["type"], it["minute"]))
            if o:
                it.update({k: o[k] for k in ["status", "acked_at", "next_step",
                                             "done_at", "escalated"]})
        new.notifications += [n for n in old.notifications if "reminder" in n["message"]]
    ss.queue = new


def full_reset():
    ss.consent = PatientConsent()
    ss.consent.give(0)
    ss.consent_on = True
    ss.queue, ss.last_tick, ss.minute, ss.playing, ss.notice = None, -1, 0, False, ""
    recompute()
    rebuild_queue()


def on_consent():
    (ss.consent.give if ss.consent_on else ss.consent.withdraw)(ss.minute)
    recompute()
    rebuild_queue()


def on_ack():
    try:
        ss.queue.acknowledge(ss.target_alert, ss.minute)
        ss.notice = ""
    except ValueError as e:
        ss.notice = str(e)


def on_record():
    try:
        ss.queue.record_next_step(ss.target_alert, ss.step_choice, ss.minute)
        ss.notice = ""
    except ValueError as e:
        ss.notice = str(e)


def start_play():
    ss.playing = True


def advance(now):
    while ss.last_tick < now:                 # one simulated minute at a time
        ss.last_tick += 1
        ss.queue.tick(ss.last_tick)


def status_text(now):
    q, al = ss.queue, ss.alerts.reset_index(drop=True)
    if not ss.consent.is_active(now):
        return ":gray[**Monitoring paused: no consent**]"
    health = any(a.type == "health" and alert_open(a, now) and
                 not (q.items[i]["done_at"] is not None and q.items[i]["done_at"] <= now)
                 for i, a in al.iterrows())
    gap = any(a.type == "data" and alert_open(a, now) for _, a in al.iterrows())
    if health:
        return ":red[**Review suggested**]"
    if gap:
        return ":orange[**Data unavailable**]"
    return ":green[**Within personal baseline**]"


def show_queue(now):
    items = [it for it in ss.queue.items if it["minute"] <= now]
    if not items:
        st.caption("No alerts yet.")
    boxes = {"priority": st.error, "review": st.warning, "info": st.info}
    for it in reversed(items):
        if it["status"] == "new":
            action = "Waiting for acknowledgement."
        elif it["status"] == "ack":
            action = f"Acknowledged at minute {it['acked_at']}."
        else:
            action = (f"Acknowledged at {it['acked_at']}, recorded at {it['done_at']}: "
                      f"**{it['next_step']}**")
        warn = ("\n\n**Not acknowledged for 15 min: reminder to backup coordinator (simulated).**"
                if it["escalated"] and it["status"] == "new" else "")
        boxes[it["level"]](f"**#{it['id']} {it['title']} · minute {it['minute']}**\n\n"
                           f"{it['reason']}\n\n*Prompt for review, not a diagnosis.*\n\n{action}{warn}")


def show_log(now):
    rows = sorted([n for n in ss.queue.notifications if n["minute"] <= now],
                  key=lambda n: n["minute"])
    st.markdown("**Simulated notifications (in-app only)**")
    if not rows:
        st.caption("None yet.")
    for n in rows:
        st.markdown(f"- minute {n['minute']}: {n['message']}")


def show_chart(now, key):
    sc = ss.scored[ss.scored.minute <= now]
    al = ss.alerts[ss.alerts.minute <= now]
    if len(sc):
        st.plotly_chart(plot_readings(sc, al, f"Scenario: {ss.scenario} · minute {now}"), key=key)
    else:
        st.caption("No readings are being used (consent not given).")


# =====================================================================
# UI
# =====================================================================
if "consent" not in ss:
    ss.scenario = "alert"
    full_reset()
if "_pending_minute" in ss:                   # set by Play, applied before the slider exists
    ss.minute = ss.pop("_pending_minute")

with st.sidebar:
    st.header("Replay controls")
    st.selectbox("Scenario", list(SCENARIOS), format_func=SCENARIOS.get,
                 key="scenario", on_change=full_reset)
    st.slider("Minute", 0, MINUTES - 1, key="minute", disabled=ss.playing)
    st.toggle("Consent given (mock)", key="consent_on", on_change=on_consent)
    c1, c2 = st.columns(2)
    c1.button("▶ Play", on_click=start_play, use_container_width=True)
    c2.button("Reset", on_click=full_reset, use_container_width=True)
    st.caption("Play advances 2 simulated minutes per step. Replaying works best going forward; "
               "use Reset to start over.")
    st.warning("SIMULATED DATA · DEMO ONLY. Not a medical device. No real SMS, calls or alarms.")

st.title("CareWatch: early-warning review workflow")
st.caption("Patient A (synthetic) · adult with type 2 diabetes using a glucose sensor at home")

advance(ss.minute)
tab_care, tab_pat, tab_about = st.tabs(["Care-team view", "Patient view", "About & evaluation"])

with tab_care:
    if ss.playing:                            # animated replay (no buttons while it runs)
        holder = st.empty()
        for m in range(ss.minute + 1, MINUTES, 2):
            advance(m)
            with holder.container():
                st.markdown(f"**Minute {m}** · {status_text(m)}")
                show_chart(m, key=f"play_{m}")
                show_queue(m)
            time.sleep(0.3)
        ss["_pending_minute"] = MINUTES - 1
        ss.playing = False
        st.rerun()
    now = ss.minute
    st.markdown(f"**Minute {now}** · {status_text(now)}")
    show_chart(now, key="chart")
    left, right = st.columns([3, 2])
    with left:
        st.subheader("Alert queue")
        show_queue(now)
    with right:
        st.subheader("Care-team action")
        open_ids = [it["id"] for it in ss.queue.items if it["minute"] <= now and it["status"] != "done"]
        if open_ids:
            titles = {it["id"]: f"#{it['id']} {it['title']} (min {it['minute']})" for it in ss.queue.items}
            st.selectbox("Alert", open_ids, format_func=titles.get, key="target_alert")
            st.button("Acknowledge", on_click=on_ack, type="primary", key="ack")
            st.selectbox("Next step", NEXT_STEPS, key="step_choice")
            st.button("Record next step", on_click=on_record, type="primary", key="rec")
            if ss.notice:
                st.error(ss.notice)
        else:
            st.caption("No open alerts.")
        show_log(now)

with tab_pat:
    now = ss.minute
    st.subheader("Hello, Patient A")
    st.caption("Sharing glucose, glucose trend and resting heart rate"
               if ss.consent.is_active(now) else "Consent not given")
    with st.container(border=True):
        msg = patient_message(now, ss.alerts, ss.queue, ss.consent)
        (st.info if msg != MESSAGES["normal"] else st.success)(msg)
    st.caption("This view never shows readings, a diagnosis or treatment advice.")

with tab_about:
    st.subheader("Problem and scope")
    st.markdown(
        "**Problem:** between appointments, a fall or swing in a person's glucose can go unnoticed "
        "until it becomes urgent. This prototype shows how earlier visibility could reach a care "
        "team as a *prompt for review*.\n\n"
        "**Patient group:** adults managing type 2 diabetes at home with a continuous glucose sensor.  \n"
        "**Primary user:** a diabetes care coordinator or nurse.  \n"
        "**Signals (3):** glucose, glucose rate of change, resting heart rate.  \n"
        "**Why a baseline rule:** each person's normal is different, and the rule is simple to explain. "
        "A fixed threshold is the comparison below.")
    st.graphviz_chart("""digraph G { rankdir=LR; node [shape=box, style=rounded];
        "Synthetic readings\\n(script)" -> "Quality check\\n(missing / implausible)" ->
        "Personal baseline rule" -> "Review alert\\n(time, signal, reason)" ->
        "Care-team view" ; "Review alert\\n(time, signal, reason)" -> "Patient view"; }""")
    st.caption("Everything runs in this app. No real devices, patient records, SMS, calls or alarms.")
    st.markdown("**If nobody acknowledges an alert:** after 15 simulated minutes the queue shows a "
                "reminder to a backup coordinator (simulated).")
    st.markdown("**Out of scope:** real wearable integration, real clinical records, diagnosis, "
                "treatment or insulin-dosing advice, real emergency response, and any claim of "
                "preventing emergencies or readmissions. Those need clinical validation.")
    st.divider()
    st.subheader("Prototype checks on synthetic data")
    st.write("24 labelled synthetic days (12 with a simulated glucose fall, 12 without; some with "
             "dropouts, single-reading sensor dips and a lower-normal glucose baseline).")
    seed = st.number_input("Random seed", 1, 999, 7, key="seed")
    if st.button("Run evaluation", type="primary", key="eval"):
        st.dataframe(evaluate_rules(seed=int(seed)), hide_index=True)
        st.caption("Small synthetic test set. It checks the rules and the interface only, not clinical "
                   "accuracy, safety or any effect on admissions. Results change with the seed.")
