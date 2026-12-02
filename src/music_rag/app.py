"""Gradio chat UI.  Run:  python -m music_rag.app  [--share]"""

from __future__ import annotations

import argparse
import uuid

from .config import Settings
from .llm import LLMError
from .runtime import build_recommender


def format_reply(rec) -> str:
    meta = f"\n\n<sub>intent: `{rec.intent.intent}` · retrieval: `{rec.strategy}`"
    if rec.relaxed_filters:
        meta += " · filters relaxed"
    if rec.expanded_genres:
        meta += f" · + similar genres: {', '.join(rec.expanded_genres)}"
    meta += f" · {sum(rec.timings.values()):.1f}s</sub>"
    return rec.explanation + meta


def build_ui(recommender):
    import gradio as gr

    def respond(message, history, session_id):
        session_id = session_id or str(uuid.uuid4())
        try:
            reply = format_reply(recommender.recommend(message, session_id))
        except LLMError as exc:
            reply = f"⚠️ LLM error: {exc}"
        return reply, session_id

    with gr.Blocks(title="Music RAG Recommender") as demo:
        gr.Markdown("# 🎵 音樂推薦（RAG）\n輸入歌手、曲風、心情或情境，例如「適合專注工作的背景音樂」。"
                    f"\n\nLLM: `{recommender.llm.model}`")
        session = gr.State(None)
        chatbot = gr.Chatbot(height=480, type="messages")
        msg = gr.Textbox(placeholder="例如：給我一些日本流行歌", show_label=False)
        clear = gr.Button("清除對話")

        def on_submit(message, chat, session_id):
            if not message.strip():
                return "", chat, session_id
            reply, session_id = respond(message, chat, session_id)
            chat = chat + [{"role": "user", "content": message}, {"role": "assistant", "content": reply}]
            return "", chat, session_id

        def on_clear(session_id):
            if session_id:
                recommender.reset(session_id)
            return [], session_id

        msg.submit(on_submit, [msg, chatbot, session], [msg, chatbot, session])
        clear.click(on_clear, [session], [chatbot, session])
    return demo


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--share", action="store_true", help="create a public gradio.live link")
    parser.add_argument("--model", default=None, help="override LLM_MODEL")
    args = parser.parse_args()
    recommender = build_recommender(Settings.from_env(), model=args.model)
    build_ui(recommender).launch(share=args.share)


if __name__ == "__main__":
    main()
