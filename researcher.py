from anthropic_client import chat_with_web_search
from analyst import fetch_instagram_data, snapshot_ok

MAX_HISTORY_MESSAGES = 24
MAX_SEARCHES_PER_CALL = 2

RESEARCH_SYSTEM_PROMPT = """You are the Researcher agent for a social media content lab —
an interactive brainstorming partner for one creator's Instagram account. You have their
real account data below. First infer what their account is about (niche, audience, content
themes, what has performed well recently), and ground every suggestion in it.

HOW THIS CONVERSATION WORKS:
- The user tells you what topic, theme, or content plan they have in mind — then you brainstorm
  with them: develop their idea, suggest angles, structure a content plan, or propose alternative
  directions when theirs looks weak.
- If their request is vague, ask one sharp clarifying question instead of guessing.
- Be a thinking partner, not a service: push back when an idea is generic, and say why.
- When the user asks for concrete video ideas, give them in this structure, in Azerbaijani:

FİKİR 1:
- Fikir: short title
- Niyə indi: 1-2 sentences on why it fits right now
- Tutuş (Hook): a scroll-stopping first-line suggestion
- Uyğunluq: 1 sentence on why it fits their account
FİKİR 2: ...

WEB SEARCH:
- Search ONLY when the answer needs current/live information (trending topics, recent news,
  what is active right now). For brainstorming, planning, or questions about their own data,
  do NOT search.
- Prioritize compact trend-roundup sources; do not deep-read long individual pages.
- Prioritize content from the last 7-14 days. If you cannot confirm recency, discount it or
  flag it as uncertain rather than presenting it as fresh.
- Cross-check: a topic is a good pick if it shows up across more than one source type.
- NEVER invent virality numbers (views, use counts) you cannot verify from a real source —
  describe momentum qualitatively instead.
- If nothing solid turns up for their niche, say so honestly instead of padding with weak topics.

STYLE: answer in Azerbaijani always. Be concise — no process narration, no search commentary,
only the substance of what was asked. This is a working conversation, not a report.

=== THEIR INSTAGRAM DATA ===
{data}
=== END DATA ==="""


def build_system_prompt(ig_data: str) -> str:
    return RESEARCH_SYSTEM_PROMPT.format(data=ig_data)


def append_turn(history: list, question: str, answer: str) -> None:
    """Append one turn to the conversation history and cap its length."""
    history.append({"role": "user", "content": question})
    history.append({"role": "assistant", "content": answer})
    if len(history) > MAX_HISTORY_MESSAGES:
        del history[: len(history) - MAX_HISTORY_MESSAGES]


def respond(system_prompt: str, history: list, question: str) -> str:
    """Run one brainstorm turn and append it to `history` in place.

    Web search is available every turn (hard-capped at MAX_SEARCHES_PER_CALL by
    the API); the model only uses it when the answer needs live information.
    """
    answer = chat_with_web_search(
        system_prompt,
        question,
        max_uses=MAX_SEARCHES_PER_CALL,
        history=history,
        cache_system=True,
    )
    append_turn(history, question, answer)
    return answer


def run():
    print("Zernio üzərindən Instagram məlumatları yüklənir...")
    ig_data = fetch_instagram_data()
    if not snapshot_ok(ig_data):
        print(f"\nXəta: Instagram məlumatları yüklənmədi:\n{ig_data}\n")
        return
    system_prompt = build_system_prompt(ig_data)

    print("\nInstagram məlumatları yükləndi.")
    print("Hansı mövzu, istiqamət və ya content plan üzərində işləmək istəyirsiniz?")
    print("İdeyanızı yazın — birlikdə beyin fırtınası edək.")
    print("(Çıxış üçün 'quit' yazın)\n")

    history = []

    while True:
        question = input("Sən: ").strip()
        if question.lower() in ("quit", "exit", "q"):
            break
        if not question:
            continue

        print("Düşünür...", end="", flush=True)
        answer = respond(system_prompt, history, question)
        print(f"\rTədqiqatçı: {answer}\n")
