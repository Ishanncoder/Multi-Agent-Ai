import streamlit as st
from dotenv import load_dotenv

load_dotenv()

from pipeline import run_research_pipeline

st.set_page_config(page_title="Multi Agent AI", page_icon="🔬", layout="centered")

st.markdown(
    """
    <style>
    .block-container {max-width: 860px; padding-top: 4.5rem;}
    .hero {
        background: linear-gradient(135deg, #4f46e5 0%, #7c3aed 55%, #db2777 100%);
        border-radius: 20px; padding: 2.2rem 2rem; margin-bottom: 1.4rem;
        color: #fff; box-shadow: 0 12px 30px rgba(79, 70, 229, .28);
    }
    .hero h1 {color: #fff; margin: 0; padding: 0; font-size: 2.3rem;}
    .hero p {margin: .5rem 0 0; opacity: .92; font-size: 1.05rem;}
    .agents {display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr));
             gap: .7rem; margin-bottom: 1.4rem;}
    .agent {border: 1px solid rgba(128, 128, 128, .28); border-radius: 14px;
            padding: .85rem 1rem; background: rgba(124, 58, 237, .07);}
    .agent b {display: block;}
    .agent span {font-size: .85rem; opacity: .7;}
    .stButton button, .stFormSubmitButton button, .stDownloadButton button {
        border-radius: 12px; font-weight: 600;
    }
    .stFormSubmitButton button {
        background: linear-gradient(90deg, #4f46e5, #7c3aed); color: #fff; border: 0;
    }
    .stFormSubmitButton button:hover {filter: brightness(1.12); color: #fff;}
    </style>

    <div class="hero">
        <h1>🔬 Multi Agent AI</h1>
        <p>Give me a topic. Four agents will search, read, write and review it.</p>
    </div>
    <div class="agents">
        <div class="agent"><b>🔎 Search</b><span>Finds sources with Tavily</span></div>
        <div class="agent"><b>📄 Reader</b><span>Scrapes pages with bs4</span></div>
        <div class="agent"><b>✍️ Writer</b><span>Drafts the report with Groq</span></div>
        <div class="agent"><b>🧐 Critic</b><span>Reviews the report with Groq</span></div>
    </div>
    """,
    unsafe_allow_html=True,
)


def set_topic(value):
    st.session_state.topic = value


def as_text(output):
    """Works whether a chain returns a string or a chat message."""
    return getattr(output, "content", output)


examples = ["AI agents in healthcare", "Quantum computing", "Future of EVs in India"]
for column, example in zip(st.columns(len(examples)), examples):
    column.button(example, on_click=set_topic, args=(example,), width="stretch")

with st.form("research_form"):
    topic = st.text_input(
        "Research topic", key="topic", placeholder="e.g. Latest trends in multi-agent AI"
    )
    submitted = st.form_submit_button("🚀 Start research", width="stretch")

if submitted:
    st.session_state.pop("result", None)

    if not topic.strip():
        st.warning("Please enter a research topic.")
    else:
        messages = {
            1: "🔎 Searching the web",
            2: "📄 Reading webpages",
            3: "✍️ Writing the report",
            4: "🧐 Reviewing the report",
        }
        progress = st.progress(0)

        with st.status("Agents are working...", expanded=True) as status:

            def on_step(number, _message):
                progress.progress((number - 1) / 4, text=f"Step {number} of 4")
                st.write(messages[number])

            try:
                result = run_research_pipeline(topic.strip(), on_step=on_step)
                st.session_state.result = result
                st.session_state.result_topic = topic.strip()
                progress.progress(1.0, text="Done")
                status.update(label="Research complete", state="complete", expanded=False)
            except Exception as e:
                status.update(label="Research failed", state="error")
                st.error(f"Pipeline error: {e}")

if "result" in st.session_state:
    result = st.session_state.result
    report = as_text(result["report"])
    feedback = as_text(result["feedback"])

    st.subheader(st.session_state.result_topic)

    col1, col2, col3 = st.columns(3)
    col1.metric("Time taken", f"{result['time']} s", border=True)
    col2.metric("Sources read", len(result["sources"]), border=True)
    col3.metric("Report words", len(report.split()), border=True)

    report_tab, feedback_tab, sources_tab = st.tabs(
        ["📝 Report", "🧐 Critic feedback", "🔗 Sources"]
    )

    with report_tab:
        with st.container(border=True):
            st.markdown(report)
        st.download_button(
            "⬇️ Download report",
            data=report,
            file_name="research_report.md",
            mime="text/markdown",
            on_click="ignore",
        )

    with feedback_tab:
        with st.container(border=True):
            st.markdown(feedback)

    with sources_tab:
        for number, url in enumerate(result["sources"], start=1):
            st.markdown(f"{number}. {url}")
