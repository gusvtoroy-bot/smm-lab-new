"""Telegram interface for the SMM Content Lab — inline-keyboard UI.

Run:  python telegram_bot.py   (long-polling; the CLI in main.py still works)

Only TELEGRAM_ALLOWED_USER_ID may talk to the bot; anyone else is ignored
(and their user id is printed to the console so you can whitelist yourself).

All outgoing messages are rendered HTML (see ui.py): menus, prompts and agent
answers are styled, and every chat flow is driven by inline buttons.
"""

import contextlib
import functools
import os
import re
import threading
import time
import traceback
from dataclasses import dataclass, field
from datetime import datetime

import telebot
from dotenv import load_dotenv

import ui
import charting
from anthropic_client import chat, reset_session_usage, session_calls, session_summary
from writer import SCRIPT_SYSTEM_PROMPT
from analyst import build_system_prompt as build_analyst_prompt
from analyst import fetch_instagram_data, snapshot_ok
from researcher import build_system_prompt as build_researcher_prompt
from researcher import respond as researcher_respond

load_dotenv()

TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN")
try:
    ALLOWED_USER_ID = int(os.getenv("TELEGRAM_ALLOWED_USER_ID") or 0)
except ValueError:
    raise SystemExit(
        "TELEGRAM_ALLOWED_USER_ID must be a number (your Telegram user id), "
        f"got: {os.getenv('TELEGRAM_ALLOWED_USER_ID')!r}"
    )

if not TELEGRAM_BOT_TOKEN:
    raise SystemExit("TELEGRAM_BOT_TOKEN is missing from .env")
if not ALLOWED_USER_ID:
    print("WARNING: TELEGRAM_ALLOWED_USER_ID not set — everyone will be denied,")
    print("         and their user id will be printed here. Paste it into .env.")

MAX_HISTORY_MESSAGES = 24
ANALYST_MAX_TOKENS = 2000
WRITER_MAX_TOKENS = 4000
WRITER_MIN_LEN = 200  # retry once if the model returns a stub
IG_CACHE_TTL = 600  # reuse the IG snapshot when switching agents

NICHES = [
    ("🏋️ İdman", "İdman"),
    ("💻 Texnologiya", "Texnologiya"),
    ("🍳 Yemək", "Yemək"),
    ("✈️ Səyahət", "Səyahət"),
    ("🎓 Təhsil", "Təhsil"),
    ("💼 Biznes", "Biznes"),
]
LENGTHS = (15, 30, 45, 60)

QUICK_QUESTIONS = {
    "analyst": [
        ("💪 Ən güclü postlar", "Hansı paylaşımlar ən yaxşı nəticə verdi və niyə?"),
        ("📈 Reach dəyişimi", "Son 30 gündə reach və baxışlar necə dəyişib, səbəbləri nədir?"),
        ("⏰ Posting tezliyi", "Posting tezliyimi necə tənzimləyim? Nə qədər tez-tez paylaşım edim?"),
    ],
    "researcher": [
        ("🔥 Trend mövzular", "Hesabım üçün cari trend mövzuları göstər."),
        ("💡 3 Reel fikri", "Bu həftə üçün uyğun 3 Reel fikri ver."),
        ("🗓 Content plan", "Birlikdə 1 həftəlik content plan quraq."),
    ],
}


# ---------------------------------------------------------------- state


@dataclass
class Session:
    mode: str | None = None  # None | "writer" | "analyst" | "researcher"
    writer_step: str = "topic"
    writer_answers: dict = field(default_factory=dict)
    system_prompt: str = ""
    history: list = field(default_factory=list)
    busy: bool = False
    username: str | None = None
    last_file: str | None = None
    ig_data: str = ""
    ig_fetched_at: float = 0.0


bot = telebot.TeleBot(TELEGRAM_BOT_TOKEN)
sessions: dict[int, Session] = {}
state_lock = threading.Lock()


def get_session(user_id: int) -> Session:
    with state_lock:
        return sessions.setdefault(user_id, Session())


def try_acquire(sess: Session) -> bool:
    with state_lock:
        if sess.busy:
            return False
        sess.busy = True
        return True


def release(sess: Session) -> None:
    with state_lock:
        sess.busy = False


def allowed_user(user) -> bool:
    uid = user.id
    if ALLOWED_USER_ID and uid == ALLOWED_USER_ID:
        return True
    print(f"[blocked] user id={uid} username={user.username!r}")
    if not ALLOWED_USER_ID:
        print(f"         -> set TELEGRAM_ALLOWED_USER_ID={uid} in .env")
    return False


ERROR_TEXT = "⚠️ Xəta baş verdi, yenidən cəhd edin. (Detallar konsolda)"


def guard(handler):
    """Run a message handler safely; never let an exception kill the bot."""

    @functools.wraps(handler)
    def wrapper(message):
        if not allowed_user(message.from_user):
            return
        sess = get_session(message.from_user.id)
        if not try_acquire(sess):
            bot.reply_to(message, "⏳ Davam edir, bir az gözləyin…")
            return
        try:
            handler(message, sess)
        except Exception:
            traceback.print_exc()
            try:
                bot.reply_to(message, ERROR_TEXT)
            except Exception:
                pass
        finally:
            release(sess)

    return wrapper


def guard_cb(handler):
    """Same guard for callback queries; always answers the callback."""

    @functools.wraps(handler)
    def wrapper(call):
        if not allowed_user(call.from_user):
            bot.answer_callback_query(call.id, "⛔ İcazə yoxdur.", show_alert=True)
            return
        sess = get_session(call.from_user.id)
        if not try_acquire(sess):
            bot.answer_callback_query(call.id, "⏳ Davam edir, bir az gözləyin…")
            return
        bot.answer_callback_query(call.id)
        try:
            handler(call, sess)
        except Exception:
            traceback.print_exc()
            try:
                if call.message:
                    bot.send_message(call.message.chat.id, ERROR_TEXT)
            except Exception:
                pass
        finally:
            release(sess)

    return wrapper


# ---------------------------------------------------------------- keyboards


def kb(*buttons):
    """Each (text, callback_data) pair becomes its own row."""
    markup = telebot.types.InlineKeyboardMarkup()
    for t, d in buttons:
        markup.row(telebot.types.InlineKeyboardButton(text=t, callback_data=d))
    return markup


def kb_grid(rows):
    """Rows of (text, callback_data) pairs."""
    markup = telebot.types.InlineKeyboardMarkup()
    for row in rows:
        markup.row(
            *[
                telebot.types.InlineKeyboardButton(text=t, callback_data=d)
                for t, d in row
            ]
        )
    return markup


def kb_home():
    return kb_grid(
        [
            [("✍️ Ssenari yaz", "w"), ("📊 Hesab analizi", "a")],
            [("🔍 Trend mövzular", "r"), ("ℹ️ Haqqında", "info")],
        ]
    )


def kb_back():
    return kb(("⬅️ Geri", "menu"))


def kb_cancel():
    return kb(("❌ Ləğv et", "cancel"))


def kb_retry(mode: str):
    """Error-card keyboard: retry re-runs the mode's entry (refetches IG data)."""
    return kb_grid([[("🔄 Yenidən cəhd", mode)], [("🏠 Menyu", "menu")]])


def kb_writer_niche():
    rows = [
        [
            (t, f"wv:n:{k + i}")
            for i, (t, _) in enumerate(NICHES[k:k + 3])
        ]
        for k in range(0, len(NICHES), 3)
    ]
    rows.append([("❌ Ləğv et", "cancel")])
    return kb_grid(rows)


def kb_writer_length():
    rows = [
        [(f"⏱ {n} san", f"wv:l:{n}") for n in LENGTHS[k:k + 2]]
        for k in range(0, len(LENGTHS), 2)
    ]
    rows.append([("❌ Ləğv et", "cancel")])
    return kb_grid(rows)


def kb_writer_done():
    return kb_grid(
        [
            [("💾 Faylı yüklə", "file"), ("✍️ Yeni ssenari", "w")],
            [("🏠 Menyu", "menu")],
        ]
    )


def kb_quick(mode):
    chips = QUICK_QUESTIONS.get(mode, [])
    rows = [
        [(t, f"q:{k + i}") for i, (t, _) in enumerate(chips[k:k + 2])]
        for k in range(0, len(chips), 2)
    ]
    rows.append([("🔄 Yeni söhbət", "new"), ("🏠 Menyu", "menu")])
    return kb_grid(rows)


def kb_chat():
    return kb_grid([[("🔄 Yeni söhbət", "new"), ("🏠 Menyu", "menu")]])


# ---------------------------------------------------------------- sending


@contextlib.contextmanager
def typing_heartbeat(chat_id: int, every: float = 4.0):
    """Keep Telegram's 'typing…' indicator alive while a long call runs."""
    stop = threading.Event()

    def beat():
        while True:
            try:
                bot.send_chat_action(chat_id, "typing")
            except Exception:
                return
            if stop.wait(every):
                return

    threading.Thread(target=beat, daemon=True).start()
    try:
        yield
    finally:
        stop.set()


def ask(chat_id: int, html: str, markup=None, edit=None):
    """Send `html`, or edit `edit` into it when possible (returns the Message)."""
    if edit is not None:
        try:
            return bot.edit_message_text(
                html,
                chat_id=chat_id,
                message_id=edit.message_id,
                parse_mode="HTML",
                reply_markup=markup,
                disable_web_page_preview=True,
            )
        except Exception:
            pass
    return bot.send_message(
        chat_id,
        html,
        parse_mode="HTML",
        reply_markup=markup,
        disable_web_page_preview=True,
    )


def finish(status, frags: list[str], markup=None):
    """Turn the status message into the final answer (split into chunks)."""
    chunks = ui.pack(frags)
    chat_id = status.chat.id
    try:
        bot.edit_message_text(
            chunks[0],
            chat_id=chat_id,
            message_id=status.message_id,
            parse_mode="HTML",
            reply_markup=markup if len(chunks) == 1 else None,
            disable_web_page_preview=True,
        )
        remaining = chunks[1:]
    except Exception:
        try:
            bot.delete_message(chat_id, status.message_id)
        except Exception:
            pass
        remaining = chunks
    for i, chunk in enumerate(remaining):
        try:
            bot.send_message(
                chat_id,
                chunk,
                parse_mode="HTML",
                reply_markup=markup if i == len(remaining) - 1 else None,
                disable_web_page_preview=True,
            )
        except Exception:
            # One bad chunk must not drop the rest of the answer.
            traceback.print_exc()


def reset_session(sess: Session):
    sess.mode = None
    sess.writer_step = "topic"
    sess.writer_answers = {}
    sess.system_prompt = ""
    sess.history = []
    sess.username = None


# ---------------------------------------------------------------- modes


def enter_writer(sess, chat_id: int):
    reset_session(sess)
    sess.mode = "writer"
    sess.writer_step = "topic"
    ask(chat_id, ui.writer_start_text(), kb_cancel())


def load_ig(sess: Session, chat_id: int):
    """Return (status_or_None, ig_data). A fresh snapshot resolves instantly."""
    if sess.ig_data and time.monotonic() - sess.ig_fetched_at < IG_CACHE_TTL:
        return None, sess.ig_data
    status = ask(chat_id, "⏳ Instagram məlumatları yüklənir (10–15 san)…")
    with typing_heartbeat(chat_id):
        ig_data = fetch_instagram_data()
    if snapshot_ok(ig_data):  # cache only a complete snapshot, never a partial/error one
        sess.ig_data, sess.ig_fetched_at = ig_data, time.monotonic()
    return status, ig_data


def deliver(status, chat_id: int, frags: list[str], markup):
    """Edit the loading card into the result — or send it fresh when cached."""
    if status is None:
        ask(chat_id, "".join(frags), markup)
    else:
        finish(status, frags, markup)


def refuse_ig(status, chat_id: int, mode: str, ig_data: str) -> None:
    """Incomplete/failed Zernio snapshot: show an error card with a retry button.

    The session stays in menu state (mode None, no system prompt), so the agent
    never chats against an error string. The raw reason goes to the console.
    """
    print(f"[ig] fetch failed ({mode}): {ig_data[:300]}")
    card = [ui.ig_error_text()]
    markup = kb_retry(mode)
    if status is None:  # cached path can't fail (cache stores only complete snapshots)
        ask(chat_id, "".join(card), markup)
    else:
        finish(status, card, markup)


def enter_analyst(sess, chat_id: int):
    reset_session(sess)
    status, ig_data = load_ig(sess, chat_id)
    if not snapshot_ok(ig_data):
        refuse_ig(status, chat_id, "a", ig_data)
        return
    sess.system_prompt = build_analyst_prompt(ig_data)
    m = re.search(r"Username:\s*(\S+)", ig_data)
    sess.username = m.group(1) if m else None
    sess.mode = "analyst"
    deliver(status, chat_id, [ui.analyst_ready_text(sess.username)], kb_quick("analyst"))


def enter_researcher(sess, chat_id: int):
    reset_session(sess)
    status, ig_data = load_ig(sess, chat_id)
    if not snapshot_ok(ig_data):
        refuse_ig(status, chat_id, "r", ig_data)
        return
    sess.system_prompt = build_researcher_prompt(ig_data)
    m = re.search(r"Username:\s*(\S+)", ig_data)
    sess.username = m.group(1) if m else None
    sess.mode = "researcher"
    deliver(
        status,
        chat_id,
        [ui.researcher_ready_text(sess.username)],
        kb_quick("researcher"),
    )


# ---------------------------------------------------------------- writer


def writer_text(chat_id: int, sess: Session, text: str):
    answers = sess.writer_answers
    if sess.writer_step == "topic":
        answers["topic"] = text
        sess.writer_step = "niche"
        ask(chat_id, ui.writer_niche_text(), kb_writer_niche())
    elif sess.writer_step == "niche":
        answers["niche"] = text
        sess.writer_step = "length"
        ask(chat_id, ui.writer_length_text(), kb_writer_length())
    else:
        answers["length"] = text
        status = ask(chat_id, "⏳ <b>Ssenari yazılır…</b>\n<i>Adətən 10–30 san çəkir.</i>")
        writer_generate(chat_id, sess, status)


def writer_generate(chat_id: int, sess: Session, status):
    a = sess.writer_answers
    user_prompt = (
        f"Topic: {a.get('topic', '')}\n"
        f"Niche: {a.get('niche', '')}\n"
        f"Target length: {a.get('length', '')} seconds"
    )
    with typing_heartbeat(chat_id):
        script = chat(SCRIPT_SYSTEM_PROMPT, user_prompt, max_tokens=WRITER_MAX_TOKENS)
        if len(script.strip()) < WRITER_MIN_LEN:
            script = chat(SCRIPT_SYSTEM_PROMPT, user_prompt, max_tokens=WRITER_MAX_TOKENS)

    os.makedirs("outputs", exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filepath = f"outputs/script_{timestamp}.txt"
    with open(filepath, "w", encoding="utf-8") as f:
        f.write(script)
    sess.last_file = filepath

    meta = f"{a.get('topic', '')} · {a.get('niche', '')} · {a.get('length', '')} san"
    frags = ui.render_script(script, meta)
    frags.append(f"\n💾 <i>Fayl: {ui.esc(filepath)}</i>")

    sess.writer_step = "topic"
    sess.writer_answers = {}
    finish(status, frags, kb_writer_done())


# ---------------------------------------------------------------- turns


def analyst_turn(chat_id: int, sess: Session, text: str, status):
    with typing_heartbeat(chat_id):
        answer = chat(
            sess.system_prompt,
            text,
            history=sess.history,
            cache_system=True,
            max_tokens=ANALYST_MAX_TOKENS,
        )
    clean, spec = charting.parse_block(answer)
    sess.history.append({"role": "user", "content": text})
    sess.history.append({"role": "assistant", "content": clean})
    if len(sess.history) > MAX_HISTORY_MESSAGES:
        del sess.history[: len(sess.history) - MAX_HISTORY_MESSAGES]
    finish(status, ui.text_to_fragments(clean), kb_chat())
    if spec:
        send_chart(chat_id, spec)


def send_chart(chat_id: int, spec: dict) -> None:
    """Render the analyst's chart spec and send it as a photo. Never raises."""
    try:
        png = charting.render(spec)
        if not png:
            return
        bot.send_photo(chat_id, photo=png, caption=charting.caption(spec) or None)
    except Exception:
        traceback.print_exc()


def researcher_turn(chat_id: int, sess: Session, text: str, status):
    with typing_heartbeat(chat_id):
        answer = researcher_respond(sess.system_prompt, sess.history, text)
    finish(status, ui.text_to_fragments(answer), kb_chat())


def run_turn(chat_id: int, sess: Session, text: str, edit=None):
    if sess.mode == "analyst":
        status = ask(chat_id, "⏳ <b>Cavab hazırlanır…</b>", None, edit=edit)
        analyst_turn(chat_id, sess, text, status)
    elif sess.mode == "researcher":
        status = ask(chat_id, "⏳ <b>Cavab hazırlanır…</b>", None, edit=edit)
        researcher_turn(chat_id, sess, text, status)


# ---------------------------------------------------------------- dispatch


def go_home(sess, chat_id: int):
    """Navigation only ever SENDS a fresh home card — never edits content."""
    if session_calls():  # report what the last block of work cost, then start over
        print(session_summary())
        reset_session_usage()
    reset_session(sess)
    ask(chat_id, ui.home_text(), kb_home())


def dispatch_text(message, sess):
    text = (message.text or "").strip()
    if not text:
        return
    chat_id = message.chat.id
    print(f"[msg] uid={message.from_user.id}: {text[:60]!r}")

    if text.lower().lstrip("/") in ("start", "menu", "cancel", "menyu", "ləğv"):
        go_home(sess, chat_id)
        return

    if sess.mode == "writer":
        writer_text(chat_id, sess, text)
    elif sess.mode in ("analyst", "researcher"):
        run_turn(chat_id, sess, text)
    else:
        ask(chat_id, ui.home_text(), kb_home())


def dispatch_cb(call, sess):
    data = call.data or ""
    if call.message is None:
        return
    chat_id = call.message.chat.id
    edit = call.message

    if data == "menu":
        go_home(sess, chat_id)
    elif data == "info":
        ask(chat_id, ui.about_text(), kb_back())
    elif data == "cancel":
        go_home(sess, chat_id)
    elif data == "w":
        enter_writer(sess, chat_id)
    elif data == "a":
        enter_analyst(sess, chat_id)
    elif data == "r":
        enter_researcher(sess, chat_id)
    elif data.startswith("wv:n:"):
        if sess.mode != "writer" or sess.writer_step != "niche":
            return
        idx = int(data.rsplit(":", 1)[1])
        sess.writer_answers["niche"] = NICHES[idx][1]
        sess.writer_step = "length"
        ask(chat_id, ui.writer_length_text(), kb_writer_length(), edit=edit)
    elif data.startswith("wv:l:"):
        if sess.mode != "writer" or sess.writer_step != "length":
            return
        sess.writer_answers["length"] = data.rsplit(":", 1)[1]
        status = ask(
            chat_id,
            "⏳ <b>Ssenari yazılır…</b>\n<i>Adətən 10–30 san çəkir.</i>",
            None,
            edit=edit,
        )
        writer_generate(chat_id, sess, status)
    elif data.startswith("q:"):
        if sess.mode not in ("analyst", "researcher"):
            return
        idx = int(data.split(":", 1)[1])
        chips = QUICK_QUESTIONS.get(sess.mode, [])
        if idx >= len(chips):
            return
        run_turn(chat_id, sess, chips[idx][1], edit=edit)
    elif data == "new":
        if sess.mode == "analyst":
            sess.history = []
            ask(chat_id, ui.analyst_ready_text(sess.username), kb_quick("analyst"))
        elif sess.mode == "researcher":
            sess.history = []
            ask(
                chat_id,
                ui.researcher_ready_text(sess.username),
                kb_quick("researcher"),
            )
        elif sess.mode == "writer":
            enter_writer(sess, chat_id)
        else:
            go_home(sess, chat_id)
    elif data == "file":
        if sess.last_file and os.path.exists(sess.last_file):
            with open(sess.last_file, "rb") as f:
                bot.send_document(
                    chat_id,
                    f,
                    visible_file_name=os.path.basename(sess.last_file),
                    caption=f"💾 {sess.last_file}",
                )
        else:
            bot.send_message(chat_id, "⛔ Fayl tapılmadı.")


# ---------------------------------------------------------------- handlers


@bot.message_handler(commands=["start", "menu", "cancel"])
@guard
def command_handler(message, sess):
    go_home(sess, message.chat.id)


@bot.callback_query_handler(func=lambda call: True)
@guard_cb
def callback_handler(call, sess):
    dispatch_cb(call, sess)


@bot.message_handler(content_types=["text"])
@guard
def text_handler(message, sess):
    dispatch_text(message, sess)


@bot.message_handler(content_types=["sticker", "photo", "video", "document", "voice", "audio", "animation", "location", "contact"])
@guard
def media_handler(message, sess):
    bot.reply_to(message, "🔎 Yalnız mətn mesajları dəstəklənir.\nMenyudan agent seçin:", reply_markup=kb_home())


def main():
    print(f"SMM Telegram bot started (allowed user id: {ALLOWED_USER_ID or 'NONE'})")
    bot.infinity_polling(timeout=30, long_polling_timeout=30)


if __name__ == "__main__":
    main()
