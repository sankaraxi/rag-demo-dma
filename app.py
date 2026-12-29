# Streamlit UI for rag.py. Run with: streamlit run app.py
import streamlit as st
import rag

# Sample questions, grouped by the sections of the handbook
TOPICS = {
    "Core design principles": [
        "What safety factor do ductile metals often use?",
        "What is poka-yoke?",
    ],
    "Manufacturing (DFM)": [
        "What corner radius does a CNC pocket need?",
        "How much draft does injection moulding need?",
        "What inside bend radius should I use for sheet metal?",
    ],
    "Assembly, tolerancing, materials": [
        "When should a part be kept separate?",
        "What fit is H7/g6?",
        "At what temperature does PLA soften?",
    ],
    "Automation": [
        "What is the 3-2-1 locating principle?",
        "How is OEE calculated?",
    ],
}

st.set_page_config(page_title="DMA Design Rules Chat", page_icon="📐")


@st.cache_resource(show_spinner="Loading the design rules handbook...")
def load():
    return rag.setup()


def show_sources(sources):
    pages = sorted({page for page, _ in sources})
    with st.expander(f"Source pages searched: {', '.join(map(str, pages))}"):
        for page, text in sources:
            st.caption(f"Page {page}")
            st.text(text)


st.title("📐 DMA Design Rules Chat")
st.caption("Ask about design, manufacturing, assembly and automation rules. "
           "Runs locally with Ollama.")
st.info("Values are typical teaching rules of thumb. Confirm them against your "
        "machine, material and supplier before production.")

messages = st.session_state.setdefault("messages", [])

with st.sidebar:
    st.subheader("Browse by topic")
    clicked = None
    for topic, samples in TOPICS.items():
        with st.expander(topic):
            for sample in samples:
                if st.button(sample, use_container_width=True):
                    clicked = sample
    st.download_button("Download handbook (PDF)",
                       (rag.FOLDER / "design-rules-handbook.pdf").read_bytes(),
                       file_name="design-rules-handbook.pdf",
                       mime="application/pdf", use_container_width=True)
    st.divider()
    if st.button("Clear chat", use_container_width=True):
        messages.clear()

for message in messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if "sources" in message:
            show_sources(message["sources"])

question = st.chat_input("Your question") or clicked

if question:
    messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        try:
            retriever, llm = load()
            with st.spinner("Searching the handbook..."):
                reply, found = rag.answer(question, retriever, llm)
        except Exception as error:
            st.error(f"Could not get an answer. Is Ollama running?\n\n{error}")
        else:
            sources = [(doc.metadata["page"], doc.page_content) for doc in found]
            st.markdown(reply)
            show_sources(sources)
            messages.append(
                {"role": "assistant", "content": reply, "sources": sources})
