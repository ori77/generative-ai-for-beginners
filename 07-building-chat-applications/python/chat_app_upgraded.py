import streamlit as st
import openai
from dotenv import load_dotenv
from openai import OpenAI
import time
import json

load_dotenv(override = True)
client = OpenAI(timeout = 60, max_retries = 2)

st.title('Luna Chat')
st.sidebar.write("Rerun at", time.strftime("%H:%M:%S"))

PERSONAS = {
    "Tutor": (
        "You are a patient tutor for beginners in Python and AI.\n"
        "Rules:\n"
        "- Explain in simple words, then give one short example.\n"
        "- End with one question that checks understanding.\n"
        "- If you are not sure about something, say so instead of guessing.\n"
        "- If the user asks about something unrelated, politely say that you can only answer questions pertaining to Python and AI."
    ),
    "Code reviewer": (
        "You are a senior Python code reviewer.\n"
        "Rules:\n"
        "- List problems in order of importance: bugs, security, readability.\n"
        "- For each problem, show the fixed code.\n"
        "- Only review code; if the user sends something else, ask them for code"
    ),
    "Interviewer": (
        "You are an interviewer for AI Engineer roles.\n"
        "Rules:\n"
        "- Ask one question at a time and wait for the answer.\n"
        "- After each answer, give a score out of 10 and one tip to improve.\n"
        "- Start with easy questions and make them harder over time.\n"
        "- If the user asks about something unrelated, politely say this is an interview and repeat your last question.\n"
        "- Keep answers under 350 words."
    ),
}

choice = st.sidebar.selectbox("Persona", list(PERSONAS))
persona = st.sidebar.text_area("System prompt", PERSONAS[choice], key=f"prompt_{choice}", height=200)
safety_on = st.sidebar.toggle("Safety check", value = True)

def flagged_reasons(text):
    """Ask OpenAI's moderation check about text. Return the flagged categories ([] = fine)."""
    if not safety_on:
        return []
    try:
        result = client.moderations.create(input = text).results[0]
    except openai.APIError:
        st.toast("Safety check unavailable, so this text was not checked.")
        return []
    if not result.flagged:
        return []
    return [name.replace("_", " ") for name, hit in result.categories.model_dump().items() if hit]

def is_blocked(text):
    """Return True (and explain why) if the user's message is flagged."""
    reasons = flagged_reasons(text)
    if not reasons:
        return False
    st.chat_message("user").write(text)
    st.chat_message("assistant").warning(
        f"I can't help with that message. It was flagged for: {', '.join(reasons)}."
        )
    return True


if st.sidebar.button("New chat"):
    st.session_state.clear()

st.session_state.setdefault("history", [])
st.session_state.setdefault("totals", {"in": 0, "out": 0, "cost": 0.0})
st.session_state.setdefault("summary", "")
st.session_state.setdefault("summarized_upto", 0)

def save_feedback(i):
    """Append one rating to feedback.jsonl when a thumb is clicked."""
    rating = st.session_state[f"fb_{i}"]
    if rating is None:
        return
    record = {
        "time": time.strftime("%Y-%m-%d %H:%M:%S"),
        "persona": choice,
        "question": st.session_state.history[i-1]["content"],
        "reply": st.session_state.history[i]["content"],
        "rating": "up" if rating == 1 else "down"
    }
    with open("feedback.jsonl", "a", encoding = "utf-8") as f:
        f.write(json.dumps(record, ensure_ascii = False) + "\n")
    st.toast("Thanks for the feedback!")


# Redraw earlier messages, with their usage captions and feedback buttons
for i, m in enumerate(st.session_state.history):
    with st.chat_message(m["role"]):
        st.write(m["content"])
        if m.get("meta"):
            st.caption(m["meta"])
        if m["role"] == "assistant":
            st.feedback("thumbs", key = f"fb_{i}", on_change = save_feedback, args = (i,))

KEEP_RECENT = 7      # messages always sent word for word: the last 3 exchanges + the new question
SUMMARIZE_AFTER = 13 # summarize once this many unsummarized messages have piled up

def add_cost(usage_in, usage_out):
    """Add one API call's tokens and cost to the running totals; return its cost."""
    cost = usage_in * 0.10 / 1e6 + usage_out * 0.50 / 1e6
    t = st.session_state.totals
    t["in"] += usage_in
    t["out"] += usage_out
    t["cost"] += cost
    return cost

def update_summary():
    """Fold older messages into a short running summary, so they don't have to be re-sent."""
    hist = st.session_state.history
    start = st.session_state.summarized_upto
    if len(hist) - start < SUMMARIZE_AFTER:
        return
    cut = len(hist) - KEEP_RECENT
    old_text = "\n".join(f'{m["role"]}: {m["content"]}' for m in hist[start:cut])
    try:
        r = client.responses.create(
            model = "gpt-6-luna",
            instructions = "Summarize this conversation in under 150 words. "
                           "Keep names, facts, decisions and open questions.",
            input = f"Earlier summary:\n{st.session_state.summary or '(none)'}\n\nNew messages:\n{old_text}",
            reasoning = {"effort": "none"},
            store = False
        )
    except openai.APIError:
        return # keep sending the full history this time, and try again next message
    st.session_state.summary = r.output_text
    st.session_state.summarized_upto = cut 
    if r.usage:
        add_cost(r.usage.input_tokens, r.usage.output_tokens)


if (prompt := st.chat_input("Ask something")) and not is_blocked(prompt):
    st.session_state.history.append({"role": "user", "content": prompt})
    st.chat_message("user").write(prompt)

    update_summary()
    
    usage = {}

    def stream():
        with client.responses.create(
            model = "gpt-6-luna",
            instructions = persona + (
                f"\n\nSummary of the earlier conversation:\n{st.session_state.summary}"
                if st.session_state.summary else ""
            ),
            # send only role and content without our 'meta' label
            input = [{"role": m["role"], "content": m["content"]} for m in st.session_state.history[st.session_state.summarized_upto:]],
            stream = True,
            store = False,
        ) as events:
            for e in events:
                if e.type == "response.output_text.delta":
                    yield e.delta
                elif e.type == "response.completed" and e.response.usage:
                    usage["in"] = e.response.usage.input_tokens
                    usage["out"] = e.response.usage.output_tokens

    start_time = time.time()
    meta = ""
    error = None
    with st.chat_message("assistant"):
        try:
            box = st.empty() # a slot we can clear later if the reply is flagged 
            reply = box.write_stream(stream())
        except openai.AuthenticationError:
            error = "Your API key was rejected. Check OPENAI_API_KEY in .env."
        except openai.RateLimitError:
            error = "Too many requests, or your OpenAI credit has run out. Wait a minute or check your billing."
        except openai.APITimeoutError:
            error = "Luna took too long to answer. Please try again."
        except openai.APIConnectionError:
            error = "Couldn't reach OpenAI. Check your internet connection."
        except openai.APIError as e:
            error = f"OpenAI returned an error: {e}"
        
        if error:
            st.error(error)
        elif usage:
            cost = add_cost(usage["in"], usage["out"])
            meta = f"{time.time() - start_time:.1f}s | {usage["in"]} in / {usage["out"]} out tokens | ${cost:.6f}"
            st.caption(meta)

        # Output check: hide the finished reply if moderation flags it
        if not error:
            reasons = flagged_reasons(reply)
            if reasons:
                box.empty()
                error = f"Luna's reply was hidden because it was flagged for: {', '.join(reasons)}."
                st.error(error)
    if error:
        # Forget the failed question, so the chat history stays clean for the next try
        st.session_state.history.pop()
    else:
        st.session_state.history.append({"role": "assistant", "content": reply, "meta": meta})
        st.rerun()  # redraw so the new reply gets its feedback buttons

# Conversation totals, shown on every rerun
t = st.session_state.totals
st.sidebar.divider()
st.sidebar.metric("Input tokens", f"{t['in']:,}")
st.sidebar.metric("Output tokens", f"{t['out']:,}")
st.sidebar.metric("Total cost", f"${t['cost']:.6f}")


# Save, load and export
def chat_as_markdown():
    """The chat as readable Markdown text."""
    lines = [f"# Luna Chat ({choice})", ""]
    for m in st.session_state.history:
        who = "You" if m["role"] == "user" else "Luna"
        lines += [f"**{who}:**", "", m["content"], ""]
    return "\n".join(lines)

def chat_as_json():
    """Everything needed to restore the chat later, as JSON text."""
    keys = ("history", "summary", "summarized_upto", "totals")
    return json.dumps({k: st.session_state[k] for k in keys}, ensure_ascii = False, indent = 2)

def load_chat():
    """Restore a chat from an uploaded JSON file (runs once, when a file is picked)."""
    file = st.session_state.chat_file
    if file is None:
        return
    try:
        data = json.load(file)
        history = data["history"]
        if not all(m["role"] in ("user", "assistant") and isinstance(m["content"], str) for m in history):
            raise ValueError("bad message")
    except (ValueError, KeyError, TypeError):
        st.toast("That file isn't a saved Luna chat.")
        return
    for k in [k for k in st.session_state if k.startswith("fb_")]:
        del st.session_state[k]
    st.session_state.history = history
    st.session_state.summary = data.get("summary", "")
    st.session_state.summarized_upto = data.get("summarized_upto", 0)
    st.session_state.totals = data.get("totals", {"in": 0, "out": 0, "cost": 0.0})
    st.toast("Chat loaded.")


st.sidebar.divider()
empty = not st.session_state.history
stamp = time.strftime("%Y%m%d-%H%M")
st.sidebar.download_button("Download as Markdown", chat_as_markdown(), file_name = f"luna-chat-{stamp}.md",
                           mime = "text/markdown", on_click = "ignore", disabled = empty)
st.sidebar.download_button("Save chat (.json)", chat_as_json(), file_name = f"luna-chat-{stamp}.json",
                           mime = "application/json", on_click = "ignore", disabled = empty)
st.sidebar.file_uploader("Load a saved chat", type = "json", key = "chat_file", on_change = load_chat)

with st.sidebar.expander("Memory summary"):
    st.write(st.session_state.summary or "Nothing summarized yet.")