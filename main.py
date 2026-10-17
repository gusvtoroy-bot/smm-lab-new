"""Interactive CLI — one unified chat (same flow as the Telegram bot).

Just type: the Haiku router classifies each message (script / analyze /
ideas / chat) and the Sonnet answer streams in as it is generated.
'quit' exits.
"""

import analyst
from anthropic_client import session_summary
from assistant import Reply, State, respond_stream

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
    analyst.start_prefetch()  # warm the IG snapshot in the background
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

        label = ROUTE_NAMES["chat"]
        started = False
        reply: Reply | None = None
        try:
            stream = respond_stream(text, state)
            while True:
                try:
                    delta = next(stream)
                except StopIteration as stop:
                    reply = stop.value
                    break
                if delta.route:
                    label = ROUTE_NAMES.get(delta.route, "💬 Cavab")
                if delta.chunk:
                    if not started:
                        print(f"\n{label}: ", end="", flush=True)
                        started = True
                    print(delta.chunk, end="", flush=True)
            if started:
                print()
        except Exception as e:
            # Network/API failures land here — report and keep the chat alive.
            print(f"\nXəta: {e}\n")
            continue

        if reply is None:
            continue

        if reply.ig_missing:
            print("\n⚠️ Instagram məlumatları yüklənmədi — təhlil rejimi işə düşmədi.")
            print("Başqa mövzular (ssenari, ideyalar, söhbət) yenə də işləyir.\n")
            continue

        if not started:  # no chunks streamed (e.g. empty answer)
            print(f"\n{label}: {reply.text}")
        if reply.filepath:
            print(f"💾 {reply.filepath}")
        print()

    print(session_summary())


if __name__ == "__main__":
    main()
