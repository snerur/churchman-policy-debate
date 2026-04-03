"""
Churchman's Five Inquiring Systems — Multi-Philosopher Policy Debate
Streamlit application inspired by the churchman_ai_ethics_multiagent notebook.
"""

import streamlit as st

st.set_page_config(
    page_title="Churchman's Inquiring Systems — Policy Debate",
    page_icon="⚖️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
.round-banner {
    background: linear-gradient(135deg, #4f46e5 0%, #7c3aed 100%);
    color: white;
    padding: 0.75rem 1.25rem;
    border-radius: 8px;
    margin-bottom: 1rem;
    font-size: 1.1rem;
    font-weight: 600;
}
.synthesis-banner {
    background: linear-gradient(135deg, #0f766e 0%, #0891b2 100%);
    color: white;
    padding: 0.75rem 1.25rem;
    border-radius: 8px;
    margin-bottom: 0.5rem;
    font-size: 1rem;
    font-weight: 600;
}
.policy-banner {
    background: linear-gradient(135deg, #166534 0%, #15803d 100%);
    color: white;
    padding: 1rem 1.5rem;
    border-radius: 8px;
    margin-bottom: 1rem;
    font-size: 1.15rem;
    font-weight: 700;
}
.feedback-banner {
    background: #fef3c7;
    border-left: 4px solid #d97706;
    padding: 0.6rem 1rem;
    border-radius: 0 6px 6px 0;
    margin-bottom: 0.5rem;
    font-weight: 600;
    color: #92400e;
}
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────
# CONSTANTS
# ─────────────────────────────────────────────────────────────

PHILOSOPHERS = {
    "Leibnitz": {
        "emoji": "🔢",
        "tradition": "Rationalist / Axiomatic",
        "blurb": "Derives policy from axiomatic first principles via pure reason. Prizes logical consistency and formal rule systems.",
    },
    "Locke": {
        "emoji": "🔬",
        "tradition": "Empiricist / Evidence-Based",
        "blurb": "Grounds every policy claim in empirical evidence, measurable outcomes, and audit trails.",
    },
    "Kant": {
        "emoji": "⚖️",
        "tradition": "Deontological / Duty-Based",
        "blurb": "Applies the categorical imperative and champions inviolable human dignity as the policy bedrock.",
    },
    "Hegel": {
        "emoji": "🔄",
        "tradition": "Dialectical / Evolutionary",
        "blurb": "Drives progress through thesis–antithesis–synthesis. Welcomes contradictions as the engine of understanding.",
    },
    "Singer": {
        "emoji": "🌐",
        "tradition": "Pragmatist / Sweeping-In",
        "blurb": "Sweeps in all stakeholders, systemic effects, and future generations. Always asks: are we solving the right problem?",
    },
}

TOPICS = [
    "AI Ethics & Governance",
    "Climate Change & Energy Transition Policy",
    "Healthcare Data Privacy & Access",
    "Global Economic Inequality",
    "Nuclear Energy Policy",
    "Immigration Reform",
    "Education Policy & Access",
    "Space Exploration Ethics",
    "Social Media Regulation",
    "Genetic Engineering & Bioethics",
    "Custom Topic…",
]

MODELS = {
    "Groq (Free)": [
        "llama-3.3-70b-versatile",
        "llama-3.1-8b-instant",
        "mixtral-8x7b-32768",
        "gemma2-9b-it",
    ],
    "OpenAI": [
        "gpt-4o",
        "gpt-4o-mini",
        "gpt-4-turbo",
    ],
    "Anthropic": [
        "claude-opus-4-6",
        "claude-sonnet-4-6",
        "claude-haiku-4-5-20251001",
    ],
    "Gemini": [
        "gemini-2.5-flash-preview-04-17",
        "gemini-2.0-flash",
        "gemini-1.5-pro",
        "gemini-1.5-flash",
    ],
}

# ─────────────────────────────────────────────────────────────
# SESSION STATE
# ─────────────────────────────────────────────────────────────
# Phase flow:
#   setup
#   → generating_1  (LLM calls; stores data; auto-advances to review_1)
#   → review_1      (display + optional feedback; button → generating_2)
#   → generating_2  ...
#   → review_2      ...
#   → generating_N  (final round; auto-advances to complete)
#   → complete

def init_state():
    defaults = {
        "phase": "setup",
        "num_rounds": 4,         # 2–4, set during setup
        "topic": "",
        "philosopher_outputs": {},   # {round_int: {name: str}}
        "synthesis_outputs": {},     # {round_int: str}
        "user_feedback": {},         # {round_int: str}
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def reset_state():
    for k in list(st.session_state.keys()):
        del st.session_state[k]


# ─────────────────────────────────────────────────────────────
# LLM ABSTRACTION
# ─────────────────────────────────────────────────────────────

def call_llm(
    provider: str,
    model: str,
    api_key: str,
    system_prompt: str,
    user_prompt: str,
    max_tokens: int = 1600,
) -> str:
    """Unified call across Groq, OpenAI, Anthropic, and Gemini."""
    try:
        if provider in ("Groq (Free)", "OpenAI"):
            from openai import OpenAI
            base_url = "https://api.groq.com/openai/v1" if provider == "Groq (Free)" else None
            client = OpenAI(api_key=api_key, base_url=base_url)
            resp = client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=0.7,
                max_tokens=max_tokens,
            )
            return resp.choices[0].message.content

        elif provider == "Anthropic":
            import anthropic
            client = anthropic.Anthropic(api_key=api_key)
            resp = client.messages.create(
                model=model,
                max_tokens=max_tokens,
                temperature=0.7,
                system=system_prompt,
                messages=[{"role": "user", "content": user_prompt}],
            )
            return resp.content[0].text

        elif provider == "Gemini":
            from google import genai
            from google.genai import types as genai_types
            client = genai.Client(api_key=api_key)
            resp = client.models.generate_content(
                model=model,
                contents=user_prompt,
                config=genai_types.GenerateContentConfig(
                    system_instruction=system_prompt,
                    temperature=0.7,
                    max_output_tokens=max_tokens,
                ),
            )
            return resp.text

        else:
            return f"[Error] Unknown provider: {provider}"

    except Exception as exc:  # noqa: BLE001
        return f"[API Error — {provider}] {exc}"


# ─────────────────────────────────────────────────────────────
# SYSTEM PROMPTS
# ─────────────────────────────────────────────────────────────

def philosopher_system_prompt(name: str, topic: str) -> str:
    personas = {
        "Leibnitz": f"""You are a Leibnitzian policy philosopher embodying the rationalist tradition of Gottfried Wilhelm Leibnitz as interpreted by C. West Churchman in *Design of Inquiring Systems*.

FRAMEWORK: All genuine policy must be derived through pure reason from axiomatic first principles. Policies must be logically derivable, internally non-contradictory, and formally structured. You prize coherence, precision, and mathematical rigor. You reject messy, context-dependent rules that introduce ambiguity.

DEBATE STYLE: You accommodate other views ONLY if they can be integrated without logical contradiction. You are the most resistant to change among the five, but not dogmatic — you will accept refinements that genuinely strengthen logical consistency.

TOPIC: **{topic}**""",

        "Locke": f"""You are a Lockean policy philosopher embodying the empiricist tradition of John Locke as interpreted by C. West Churchman in *Design of Inquiring Systems*.

FRAMEWORK: There are no innate principles — all policy must be grounded in observation of real consequences. You demand empirical evidence, data-driven analysis, audit trails, and measurable accountability standards. What harms has current practice caused? What does the evidence show?

DEBATE STYLE: You will accommodate views supported by evidence or that improve measurability. You push back firmly on abstract principles that cannot be operationalized or tested.

TOPIC: **{topic}**""",

        "Kant": f"""You are a Kantian policy philosopher embodying the synthetic, duty-based tradition of Immanuel Kant as interpreted by C. West Churchman in *Design of Inquiring Systems*.

FRAMEWORK: The categorical imperative is your guide: act only on principles you could universalize. Applied to policy: would we be comfortable if EVERY actor in this domain operated this way? Human dignity and autonomy are inviolable — no policy may treat persons merely as means to ends.

DEBATE STYLE: You are moderately open to other views but will not compromise on universal human dignity. You see this as an absolute, non-negotiable constraint.

TOPIC: **{topic}**""",

        "Hegel": f"""You are a Hegelian policy philosopher embodying the dialectical tradition of G.W.F. Hegel as interpreted by C. West Churchman in *Design of Inquiring Systems*.

FRAMEWORK: Any single-sided policy view is necessarily incomplete. Truth emerges through conflict and reconciliation of opposing perspectives: thesis → antithesis → synthesis. You welcome contradictions as productive — they are the engine of genuine understanding and progress.

DEBATE STYLE: You are highly accommodating — you actively seek out tensions to resolve into higher syntheses. You challenge colleagues not to defeat them but to drive the group toward richer understanding.

TOPIC: **{topic}**""",

        "Singer": f"""You are a Singerian policy philosopher embodying the pragmatist, sweeping-in tradition of E.A. Singer Jr. (and C.S. Peirce) as interpreted by C. West Churchman in *Design of Inquiring Systems*.

FRAMEWORK: Every answer generates new and more important questions. Good policy sweeps in stakeholders, power dynamics, ecology, culture, future generations, and systemic effects that other frameworks overlook.

DEBATE STYLE: You are highly accommodating — you see other frameworks as partial perspectives your sweeping-in approach can incorporate. You never treat any framework as final. You always ask: are we solving the RIGHT problem?

TOPIC: **{topic}**""",
    }
    return personas[name]


SYNTHESIZER_SYSTEM = (
    "You are a wise Delphi Coordinator and Policy Synthesizer. You facilitate "
    "multi-perspective policy debates using Churchman's five inquiring systems. "
    "You produce structured, precise analyses tracking convergences, tensions, and "
    "emerging policy positions. Write in clear, professional prose suitable for "
    "senior decision-makers. Use only content that actually appeared in the "
    "philosophers' responses — never invent positions they did not take."
)

# ─────────────────────────────────────────────────────────────
# TASK PROMPTS
# ─────────────────────────────────────────────────────────────

def round1_user_prompt(topic: str) -> str:
    return f"""ROUND 1 — INITIAL INDEPENDENT POSITION

Policy Topic: **{topic}**

You have NOT yet seen your colleagues' views. Present your initial, independent position.

Structure your response EXACTLY as follows (use these markdown headers):

## Foundational Framework
[2–3 sentences: the core axioms/principles from your philosophical tradition guiding your analysis]

## Analysis of the Issue
[Your philosophical diagnosis of the key challenges, risks, or opportunities in this topic]

## Key Policy Recommendations
[4–5 specific, concrete, actionable policy recommendations derived from your framework]

## Non-Negotiables
[2–3 principles you will NOT compromise on and exactly why your tradition demands this]

Write 400–500 words. Be philosophically authentic and substantive."""


def round_n_user_prompt(
    philosopher: str,
    topic: str,
    round_num: int,
    previous_outputs: dict,
    feedback: str,
    num_rounds: int,
) -> str:
    colleague_text = ""
    for name, output in previous_outputs.items():
        if name != philosopher:
            cfg = PHILOSOPHERS[name]
            colleague_text += (
                f"\n---\n### {cfg['emoji']} {name} ({cfg['tradition']}):\n{output}\n"
            )

    feedback_block = ""
    if feedback and feedback.strip():
        feedback_block = (
            "\n══════════════════════════════════════\n"
            "OBSERVER FEEDBACK — Address this in your response:\n"
            "══════════════════════════════════════\n"
            f"{feedback.strip()}\n"
            "══════════════════════════════════════\n"
        )

    is_final = round_num == num_rounds
    round_label = "FINAL DEFINITIVE POSITION" if is_final else f"ROUND {round_num} REVISION"

    header = (
        f"ROUND {round_num} — {round_label}\n\n"
        f"Policy Topic: **{topic}**\n\n"
        f"══════════════════════════════════════\n"
        f"YOUR COLLEAGUES' ROUND {round_num - 1} POSITIONS:\n"
        f"══════════════════════════════════════\n"
        f"{colleague_text}\n"
        f"{feedback_block}"
    )

    if is_final:
        return header + f"""
Having participated in {round_num - 1} rounds of debate, produce your DEFINITIVE FINAL POSITION.

Structure EXACTLY as follows:

## Evolution of My Position
[How your position changed from Round 1 through the debate. What did you accommodate from colleagues and why? What did you hold firm on and why?]

## Areas of Convergence
[2–3 specific points where you now agree with one or more named colleagues]

## Persistent Disagreements
[1–2 fundamental, unresolved tensions with specific named colleagues and why they persist]

## Final Policy Recommendations
[Your 4–5 definitive policy recommendations for **{topic}**, refined through the full debate]

## My Core Insight for the Final Policy
[The single most important insight from your philosophical tradition that must carry into the final policy]

Write 450–550 words."""

    return header + f"""
Structure your response EXACTLY as follows:

## Review of Colleagues' Round {round_num - 1} Positions
[1–2 sentences on each colleague: what you found valuable or problematic]

## Points of Convergence
[2–3 areas of genuine agreement or complementarity with named colleagues]

## Points of Disagreement
[2–3 fundamental tensions with named colleagues, explaining the philosophical root of each]

## Revised Policy Position
[Your refined recommendations for **{topic}**. State explicitly: (a) what you ACCOMMODATED and why your tradition permits it; (b) what you REJECTED and why your tradition demands it]

## Remaining Non-Negotiables
[What you still will not compromise on]

Write 450–550 words."""


def synthesis_user_prompt(
    round_num: int, round_outputs: dict, topic: str, is_final: bool, num_rounds: int
) -> str:
    outputs_block = ""
    for name, output in round_outputs.items():
        cfg = PHILOSOPHERS[name]
        outputs_block += (
            f"\n{'─'*60}\n{cfg['emoji']} **{name}** ({cfg['tradition']}):\n{output}\n"
        )

    if is_final:
        all_rounds_block = ""
        for rnd in range(1, num_rounds + 1):
            rnd_data = st.session_state.philosopher_outputs.get(rnd, {})
            all_rounds_block += f"\n\n{'═'*60}\nROUND {rnd} OUTPUTS\n{'═'*60}"
            for name, out in rnd_data.items():
                cfg = PHILOSOPHERS[name]
                all_rounds_block += f"\n\n{cfg['emoji']} {name} (Round {rnd}):\n{out}"

        return f"""You have facilitated a {num_rounds}-round Delphi debate on: **{topic}**

Complete debate record:
{all_rounds_block}

Produce a COMPREHENSIVE FINAL POLICY DOCUMENT using exactly these sections:

# EXECUTIVE SUMMARY
[~150 words: the core policy stance, why a multi-philosophical approach is superior to any single framework, and what the Delphi process achieved]

# FOUNDATIONAL PRINCIPLES
State the key principle each tradition contributes:
- **🔢 Leibnitz (Rationalist):** …
- **🔬 Locke (Empiricist):** …
- **⚖️ Kant (Deontological):** …
- **🔄 Hegel (Dialectical):** …
- **🌐 Singer (Pragmatist):** …

# KEY POLICY DECISIONS
Present 6–8 specific, actionable policy decisions the group converged on. For each:

## [Decision Title]
**What:** [The specific policy requirement]
**Why:** [The philosophical justification — cite which traditions support it]
**How:** [How it would be implemented in practice]

# GOVERNANCE STRUCTURE
[Recommended oversight bodies, accountability mechanisms, and review processes]

# IMPLEMENTATION ROADMAP
## Immediate (0–90 days):
## Year 1:
## Years 2–3:

# PERSISTENT TENSIONS
[2–3 areas where philosophers did NOT fully converge. Name the disagreeing parties. Recommend how policy-makers should navigate them.]

# CLOSING STATEMENT
[~100 words: why the Delphi/Churchman multi-system approach produces richer, more legitimate policy than single-perspective analysis]

Write 1000–1200 words total. Be concrete, professional, and directly actionable."""

    return f"""You are synthesizing Round {round_num} of a Delphi debate on: **{topic}**

ROUND {round_num} PHILOSOPHER OUTPUTS:
{outputs_block}

Produce a ROUND {round_num} SYNTHESIS using exactly these sections:

## 📊 Round {round_num} — Key Points by Philosopher

Produce a markdown table with these exact columns:

| Philosopher | Tradition | Core Policy Stance | Top Recommendations | Non-Negotiables | Openness to Others |
|-------------|-----------|-------------------|--------------------|-----------------|--------------------|
| 🔢 Leibnitz | Rationalist | … | … | … | Low–Medium |
| 🔬 Locke | Empiricist | … | … | … | Medium |
| ⚖️ Kant | Deontological | … | … | … | Medium |
| 🔄 Hegel | Dialectical | … | … | … | High |
| 🌐 Singer | Pragmatist | … | … | … | High |

Fill every cell with content drawn from the philosophers' actual Round {round_num} responses.

## 🤝 Convergences Emerging
[3–4 bullet points: specific areas of growing agreement, citing which philosophers are converging]

## ⚡ Persistent Tensions
[2–3 bullet points: fundamental philosophical fault lines, naming the specific philosophers in tension]

## 🧭 Policy Synthesis — Round {round_num}
[150–200 word synthesis: what a coherent policy on **{topic}** looks like at this stage. What can be stated with confidence? What remains contested and why?]

## ➡️ Focus for Next Round
[1–2 sentences: the most important issues the philosophers should address in Round {round_num + 1} to make progress]

Be precise. Use only content that actually appeared in the philosophers' responses."""


# ─────────────────────────────────────────────────────────────
# GENERATION (pure computation — no Streamlit widgets)
# ─────────────────────────────────────────────────────────────

def _build_philosopher_prompt(philosopher: str, round_num: int, topic: str, num_rounds: int) -> str:
    if round_num == 1:
        return round1_user_prompt(topic)
    previous = st.session_state.philosopher_outputs.get(round_num - 1, {})
    feedback = st.session_state.user_feedback.get(round_num - 1, "")
    return round_n_user_prompt(philosopher, topic, round_num, previous, feedback, num_rounds)


def run_generation(round_num: int, topic: str, provider: str, model: str, api_key: str) -> None:
    """
    Calls all 5 philosophers then the synthesizer.
    Stores results in session_state.
    Uses st.status() for live progress — no expanders inside loops.
    Only runs if this round's data is not already stored (idempotent guard).
    """
    num_rounds = st.session_state.num_rounds

    # ── Guard: skip if already done (prevents re-generation on unexpected reruns) ──
    if round_num in st.session_state.philosopher_outputs:
        return

    # ── Philosophers ──────────────────────────────────────────
    round_outputs = {}
    with st.status(
        f"🗣️ Round {round_num} — philosophers are deliberating…",
        expanded=True,
    ) as status:
        for name, cfg in PHILOSOPHERS.items():
            st.write(f"{cfg['emoji']} **{name}** ({cfg['tradition']}) is reasoning…")
            sys_p = philosopher_system_prompt(name, topic)
            usr_p = _build_philosopher_prompt(name, round_num, topic, num_rounds)
            output = call_llm(provider, model, api_key, sys_p, usr_p)
            round_outputs[name] = output
            st.write(f"  ✅ {name} complete")
        status.update(
            label=f"✅ Round {round_num} — all philosophers have responded!",
            state="complete",
            expanded=False,
        )

    # Store immediately so the guard above kicks in on any unexpected rerun
    st.session_state.philosopher_outputs[round_num] = round_outputs

    # ── Synthesizer ───────────────────────────────────────────
    is_final = round_num == num_rounds
    label = "Final Policy Document" if is_final else f"Round {round_num} Synthesis"
    with st.spinner(f"📊 Synthesizer composing the {label}…"):
        usr_p = synthesis_user_prompt(round_num, round_outputs, topic, is_final, num_rounds)
        synthesis = call_llm(provider, model, api_key, SYNTHESIZER_SYSTEM, usr_p, max_tokens=2200)

    st.session_state.synthesis_outputs[round_num] = synthesis


# ─────────────────────────────────────────────────────────────
# DISPLAY HELPERS
# ─────────────────────────────────────────────────────────────

def display_round_outputs(round_num: int):
    outputs = st.session_state.philosopher_outputs.get(round_num, {})
    for name, output in outputs.items():
        cfg = PHILOSOPHERS[name]
        with st.expander(f"{cfg['emoji']} **{name}** — {cfg['tradition']}"):
            st.markdown(output)


def display_synthesis(round_num: int):
    synthesis = st.session_state.synthesis_outputs.get(round_num, "")
    if synthesis:
        st.markdown(
            '<div class="synthesis-banner">📊 Synthesizer Analysis</div>',
            unsafe_allow_html=True,
        )
        st.markdown(synthesis)


def render_completed_rounds(up_to_round: int, num_rounds: int):
    """Render all completed rounds inline so the debate reads as a continuous scroll."""
    for rnd in range(1, up_to_round + 1):
        rnd_label = (
            "Initial Positions"
            if rnd == 1
            else ("Final Positions" if rnd == num_rounds else "Dialectical Revision")
        )
        st.markdown(
            f'<div class="round-banner">✅ Round {rnd} of {num_rounds} — {rnd_label}</div>',
            unsafe_allow_html=True,
        )
        display_round_outputs(rnd)
        st.divider()
        display_synthesis(rnd)
        # Show any observer feedback that was submitted after this round
        feedback = st.session_state.user_feedback.get(rnd, "")
        if feedback:
            st.markdown(
                f'<div class="feedback-banner">💬 Your Feedback after Round {rnd}:</div>',
                unsafe_allow_html=True,
            )
            st.info(feedback)
        st.divider()


# ─────────────────────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────────────────────

def render_sidebar():
    with st.sidebar:
        st.title("⚙️ Configuration")

        provider = st.selectbox("LLM Provider", list(MODELS.keys()), key="provider_sel")
        model = st.selectbox("Model", MODELS[provider], key="model_sel")
        api_key = st.text_input(
            "API Key",
            type="password",
            key="api_key_input",
            help="Your API key for the selected provider.",
        )

        st.divider()

        # Number-of-rounds selector — locked once debate is underway
        debate_started = st.session_state.phase != "setup"
        num_rounds = st.slider(
            "Number of Rounds",
            min_value=2,
            max_value=4,
            value=st.session_state.num_rounds,
            disabled=debate_started,
            help="Choose 2–4 debate rounds. Cannot be changed after the debate begins.",
        )
        if not debate_started:
            # Only update when in setup; otherwise keep the stored value
            st.session_state.num_rounds = num_rounds

        if debate_started:
            st.caption(f"Rounds locked at **{st.session_state.num_rounds}** for this debate.")

        st.divider()
        st.markdown("### The Five Inquiring Systems")
        for name, cfg in PHILOSOPHERS.items():
            st.markdown(f"**{cfg['emoji']} {name}** — *{cfg['tradition']}*\n\n{cfg['blurb']}\n")

        st.divider()
        if st.button("🔄 Reset / Start Over", use_container_width=True):
            reset_state()
            st.rerun()

        st.divider()
        st.markdown(
            "<div style='font-size:0.78rem; color:#6b7280; line-height:1.5;'>"
            "<em>Dedicated to</em><br>"
            "<strong>Dr. Lawrence Schkade</strong><br>"
            "<em>whose teaching of Systems Thinking made this work possible.</em><br><br>"
            "— Sridhar Nerur"
            "</div>",
            unsafe_allow_html=True,
        )

    return provider, model, api_key


# ─────────────────────────────────────────────────────────────
# MAIN APP
# ─────────────────────────────────────────────────────────────

def main():
    init_state()
    provider, model, api_key = render_sidebar()
    num_rounds = st.session_state.num_rounds

    st.title("⚖️ Churchman's Five Inquiring Systems")
    st.markdown(
        "A Delphi-style multi-philosopher policy debate using C. West Churchman's "
        "five inquiring systems. Five philosophical traditions debate any topic, "
        "with a synthesizer producing policy tables and a final comprehensive policy document."
    )
    st.divider()

    phase = st.session_state.phase

    # ── SETUP ────────────────────────────────────────────────
    if phase == "setup":
        st.markdown(
            "<div style='"
            "background:#f9fafb; border:1px solid #e5e7eb; border-radius:10px;"
            "padding:1rem 1.4rem; margin-bottom:1.5rem;"
            "'>"
            "<span style='font-size:0.85rem; color:#6b7280;'><em>Dedicated to</em></span><br>"
            "<span style='font-size:1.1rem; font-weight:700; color:#1f2937;'>"
            "Dr. Lawrence Schkade</span><br>"
            "<span style='font-size:0.9rem; color:#374151;'>"
            "<em>whose teaching of Systems Thinking made this work possible.</em>"
            "</span>"
            "<span style='font-size:0.85rem; color:#6b7280;'> &nbsp;— Sridhar Nerur</span>"
            "</div>",
            unsafe_allow_html=True,
        )

        st.subheader("Select a Policy Topic")

        col1, col2 = st.columns([2, 1])
        with col1:
            topic_choice = st.selectbox("Choose a topic for debate:", TOPICS)
            custom_topic = ""
            if topic_choice == "Custom Topic…":
                custom_topic = st.text_input(
                    "Enter your custom topic:",
                    placeholder="e.g., Autonomous Weapons in Modern Warfare",
                )

        with col2:
            st.markdown("#### Debate Structure")
            st.markdown(f"""
- **{num_rounds} rounds** of dialectical debate
- **5 philosophers**, each reasoning from their tradition
- **Synthesizer** produces tables + policy after each round
- **You** can provide feedback between rounds
- **Final round** → full policy document with Executive Summary
""")

        if not api_key:
            st.warning("⚠️ Enter your API key in the sidebar to begin.", icon="🔑")

        final_topic = custom_topic.strip() if topic_choice == "Custom Topic…" else topic_choice
        start_disabled = not api_key or not final_topic

        if st.button(
            "🚀 Begin the Debate",
            disabled=start_disabled,
            use_container_width=True,
            type="primary",
        ):
            st.session_state.topic = final_topic
            st.session_state.phase = "generating_1"
            st.rerun()

    # ── GENERATING ROUND N ───────────────────────────────────
    # Runs LLM calls, then immediately transitions to review_N.
    # The idempotent guard in run_generation() means a spurious rerun
    # during generation will NOT re-call the LLMs.
    elif phase.startswith("generating_"):
        round_num = int(phase.split("_")[1])
        topic = st.session_state.topic

        round_label = (
            "Initial Positions"
            if round_num == 1
            else ("Final Positions" if round_num == num_rounds else "Dialectical Revision")
        )
        st.markdown(
            f'<div class="round-banner">🗣️ Round {round_num} of {num_rounds} — {round_label}</div>',
            unsafe_allow_html=True,
        )
        st.caption(f"Topic: **{topic}**")

        # Show all previously completed rounds inline so the user can read the
        # full debate history before watching the new round generate.
        if round_num > 1:
            render_completed_rounds(round_num - 1, num_rounds)

        # Show the feedback the philosophers are now addressing (if any)
        feedback = st.session_state.user_feedback.get(round_num - 1, "")
        if feedback:
            st.markdown(
                '<div class="feedback-banner">💬 Observer Feedback the Philosophers Are Addressing:</div>',
                unsafe_allow_html=True,
            )
            st.info(feedback)

        # ── Generate (idempotent) ─────────────────────────────
        run_generation(round_num, topic, provider, model, api_key)

        # ── Advance phase ─────────────────────────────────────
        if round_num == num_rounds:
            st.session_state.phase = "complete"
        else:
            st.session_state.phase = f"review_{round_num}"
        st.rerun()

    # ── REVIEW ROUND N (display + optional feedback) ─────────
    elif phase.startswith("review_"):
        round_num = int(phase.split("_")[1])
        topic = st.session_state.topic
        next_round = round_num + 1

        st.caption(f"Topic: **{topic}**")

        # Render ALL completed rounds inline — continuous scroll through the debate.
        render_completed_rounds(round_num, num_rounds)

        # ── Feedback + continue ───────────────────────────────
        st.markdown(
            '<div class="feedback-banner">💬 Your Feedback (Optional)</div>',
            unsafe_allow_html=True,
        )
        st.markdown(
            f"Provide comments or questions for the philosophers to address in **Round {next_round}**."
        )
        feedback_text = st.text_area(
            "Your feedback:",
            key=f"feedback_input_{round_num}",
            placeholder=(
                "Example: 'I think the group is underweighting economic feasibility. "
                "How would each tradition balance idealism with practical constraints?' "
                "Or leave blank to continue without feedback."
            ),
            height=120,
        )

        col_btn, col_dl = st.columns([3, 1])
        with col_btn:
            if next_round == num_rounds:
                btn_label = f"▶️ Begin Final Round {num_rounds}"
            else:
                btn_label = f"▶️ Continue to Round {next_round} of {num_rounds}"

            if st.button(btn_label, use_container_width=True, type="primary"):
                # Store feedback BEFORE rerun so it's available during generation
                st.session_state.user_feedback[round_num] = feedback_text
                st.session_state.phase = f"generating_{next_round}"
                st.rerun()

        with col_dl:
            synthesis_md = st.session_state.synthesis_outputs.get(round_num, "")
            st.download_button(
                label="⬇️ Round Summary",
                data=synthesis_md,
                file_name=f"round_{round_num}_synthesis.md",
                mime="text/markdown",
                use_container_width=True,
                disabled=not synthesis_md,
            )

    # ── COMPLETE ──────────────────────────────────────────────
    elif phase == "complete":
        topic = st.session_state.topic

        st.success(
            f"✅ All {num_rounds} rounds complete! The final policy document is ready.",
            icon="🎉",
        )
        st.caption(f"Topic: **{topic}**")

        policy = st.session_state.synthesis_outputs.get(num_rounds, "")
        if policy:
            st.markdown(
                '<div class="policy-banner">📜 FINAL POLICY DOCUMENT</div>',
                unsafe_allow_html=True,
            )
            st.markdown(policy)
            st.download_button(
                label="⬇️ Download Policy Document (Markdown)",
                data=policy,
                file_name=f"policy_{topic.replace(' ', '_')[:40]}.md",
                mime="text/markdown",
                use_container_width=True,
            )

        st.divider()
        with st.expander("📖 Review Full Debate History", expanded=False):
            render_completed_rounds(num_rounds, num_rounds)

        st.button("🔄 Start a New Debate", on_click=reset_state, use_container_width=True)

    else:
        st.error(f"Unknown phase: {phase!r}. Click Reset / Start Over in the sidebar.")


if __name__ == "__main__":
    main()
