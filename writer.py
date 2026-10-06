import os
from datetime import datetime
from anthropic_client import chat

SCRIPT_SYSTEM_PROMPT = """You are the Writer agent for a social media content lab.
Turn the given topic, niche, and target length into a complete, ready-to-film Instagram Reel script.
The creator must be able to read your output and start filming immediately — no placeholders
("insert your own example here"), no alternate versions — one clean script only.

SCRIPT CONVENTIONS:
- Hook must land in the first 1-2 seconds. No slow intros, no "hey guys welcome back."
- Conversational, direct-to-camera tone — plain spoken language, not formal written prose.
- Short punchy sentences with natural pauses — written for speaking, not paragraph blocks.
- On-screen text cues where they naturally reinforce the hook or a key point.
- End with a specific call-to-action tied to the content (comment, save, follow, share) —
  never a generic "like and subscribe".
- Total runtime must match the requested target length (15-60 sec is typical for Reels).

OUTPUT — plain text with these sections, nothing else (no preamble, no explanation):
SENAR: beat-by-beat script with rough timings and on-screen text cues
KAPYON: ready-to-post Instagram caption matching the video
HƏŞTEQLƏR: 5-8 relevant hashtags, mix of broad and niche

Write everything in Azerbaijani language. Be concise — padding costs tokens nobody asked for."""

def run():
    topic = input("Mövzu: ").strip()
    niche = input("Niş (məs. idman, texnologiya, yemək): ").strip()
    length = input("Müddət saniyə ilə (məs. 30, 60): ").strip()

    user_prompt = f"Topic: {topic}\nNiche: {niche}\nTarget length: {length} seconds"

    print("\nSsenari yazılır...")
    script = chat(SCRIPT_SYSTEM_PROMPT, user_prompt, max_tokens=4000)

    print("\n--- SENAR ---\n")
    print(script)

    os.makedirs("outputs", exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filepath = f"outputs/script_{timestamp}.txt"
    with open(filepath, "w", encoding="utf-8") as f:
        f.write(script)
    print(f"\nYadda saxlanıldı: {filepath}")
