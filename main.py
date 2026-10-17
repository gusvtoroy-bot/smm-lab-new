"""Interactive CLI — one unified chat (same flow as the Telegram bot).

Just type: the Haiku router classifies each message (script / analyze /
ideas / chat) and the answer comes from Sonnet 5.5. 'quit' exits.
"""

from anthropic_client import session_summary
from assistant import Reply, State, respond

BANNER = """=== SMM Kontent Laboratoriyası ===
Bir söhbət, üç imkan: ssenari, hesab təhlili, trend ideyalar.
Sadəcə yazın — agenti özünüz seçməyinizə ehtiyac yoxdur.
(Çıxış üçün 'quit' yazın)
"""

ROUTE_NAMES = {
    "script": "✍️ Ssenari",
    "analyze": "📊 Təhlil",
    "ideas": "💡 Fikirlər",
    "chat": "💬 Cavab",
}


def main():
    print(BANNER)
    state = State()

    while True:
        try:
            text = input("Sən: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nSağ ol!")
            break
        if not text:
            continue
        if text.lower() in ("quit", "exit", "q"):
            print("Sağ ol!")
            break

        try:
            reply: Reply = respond(text, state)
        except Exception as e:
            # Network/API failures land here — report and keep the chat alive.
            print(f"\nXəta: {e}\n")
            continue

        if reply.ig_missing:
            print("\n⚠️ Instagram məlumatları yüklənmədi — təhlil rejimi işə düşmədi.")
            print("Başqa mövzular (ssenari, ideyalar, söhbət) yenə də işləyir.\n")
            continue

        print(f"\n{ROUTE_NAMES.get(reply.route, '💬 Cavab')}: {reply.text}")
        if reply.filepath:
            print(f"💾 {reply.filepath}")
        print()

    print(session_summary())


if __name__ == "__main__":
    main()
