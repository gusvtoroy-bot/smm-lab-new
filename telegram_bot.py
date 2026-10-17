"""Telegram interface for the SMM Content Lab — one unified chat.

Run:  python telegram_bot.py   (long-polling; the CLI in main.py still works)

There are no modes: the user just writes, and router.py classifies each
message (script / analyze / ideas / chat) which assistant.respond() answers
on Sonnet 5.5 against one shared history per user.

Only the users listed in TELEGRAM_ALLOWED_USER_ID may talk to the bot
(comma-separated numeric ids); anyone else is ignored (and their user id is
printed to the console so you can whitelist yourself).

All outgoing messages are rendered HTML (see ui.py).
"""

import contextlib
import functools
import os
import re
import threading
import time
import traceback
from dataclasses import dataclass

import telebot
from dotenv import load_dotenv

import analyst
import assistant
import ui
from anthropic_client import reset_session_usage, session_calls, session_summary

load_dotenv()

TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN")
_raw_allowed = os.getenv("TELEGRAM_ALLOWED_USER_ID") or ""
try:
    ALLOWED_USER_IDS = frozenset(
        int(p) for p in re.split(r"[,;\s]+", _raw_allowed.strip()) if p
    )
except ValueError:
    raise SystemExit(
        "TELEGRAM_ALLOWED_USER_ID must be one or more numeric Telegram ids "
        "separated by commas (e.g. 111111111,222222222), "
        f"got: {_raw_allowed!r}"
    )

if not TELEGRAM_BOT_TOKEN:
    raise SystemExit("TELEGRAM_BOT_TOKEN is missing from .env")
if not ALLOWED_USER_IDS:
    print("WARNING: TELEGRAM_ALLOWED_USER_ID not set — everyone will be denied,")
    print("         and their user id will be printed here. Paste it into .env.")

# Home quick-chips: pressing one SENDS the starter phrase as the user's message
# (it does not switch any mode — the router classifies it like any text).
CHIPS = [
    ("🎬 Script", "Mənə çəkilişə hazır bir Reel ssenari yaz."),
    ("📊 Nəticələrim", "Instagram hesabımda son nəticələri təhlil et."),
    ("💡 Fikirlər", "Bu həftə üçün hesabımı uyğun 3 Reel fikri ver."),
]


# ---------------------------------------------------------------- state


@dataclass
class Session(assistant.State):
    busy: bool = False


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
    if uid in ALLOWED_USER_IDS:
        return True
    print(f"[blocked] user id={uid} username={user.username!r}")
    if not ALLOWED_USER_IDS:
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
    rows = [[(t, f"chip:{i}")] for i, (t, _) in enumerate(CHIPS)]
    rows.append([("ℹ️ Haqqında", "info"), ("🔄 Yeni söhbət", "new")])
    return kb_grid(rows)


def kb_chat():
    return kb_grid([[("🔄 Yeni söhbət", "new"), ("🏠 Menyu", "menu")]])


def kb_script_done():
    return kb_grid(
        [
            [("💾 Faylı yüklə", "file"), ("🔄 Yeni söhbət", "new")],
            [("🏠 Menyu", "menu")],
        ]
    )


def kb_retry():
    """IG error card: retry re-runs the last message (refetches the snapshot)."""
    return kb_grid([[("🔄 Yenidən cəhd", "retry")], [("🏠 Menyu", "menu")]])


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


# ---------------------------------------------------------------- turns


# ~1 live edit per second (Telegram asks for no more than one edit/second per
# message); skips edits when nothing new arrived so the stream never spams.
STREAM_EDIT_SECONDS = 1.05


def _preview(status, partial: str) -> None:
    """Edit the status card with the answer streamed so far (first chunk only).

    Never raises — a flood-limited or unchanged edit must not break the stream.
    """
    if not partial.strip():
        return
    try:
        chunks = ui.pack(ui.text_to_fragments(partial))
        if not chunks:
            return
        bot.edit_message_text(
            chunks[0],
            chat_id=status.chat.id,
            message_id=status.message_id,
            parse_mode="HTML",
            disable_web_page_preview=True,
        )
    except Exception:
        pass


def run_turn(chat_id: int, sess: Session, text: str, edit=None):
    """Route + answer one message, streaming the reply into the status card."""
    status_text = (
        "⏳ <b>Cavab hazırlanır…</b>"
        if analyst.snapshot_fresh()
        else "⏳ <b>Instagram məlumatları yoxlanılır…</b>\n<i>İlk mesaj bir az çəkə bilər.</i>"
    )
    status = ask(chat_id, status_text, None, edit=edit)

    with typing_heartbeat(chat_id):
        stream = assistant.respond_stream(text, sess)
        partial = ""
        reply = None
        last_edit = 0.0
        shown = 0
        while True:
            try:
                delta = next(stream)
            except StopIteration as stop:
                reply = stop.value
                break
            if not delta.chunk:
                continue
            partial += delta.chunk
            now = time.monotonic()
            if now - last_edit >= STREAM_EDIT_SECONDS and len(partial) > shown:
                last_edit = now
                shown = len(partial)
                _preview(status, partial)

    if reply.ig_missing:
        finish(status, [ui.ig_error_text()], kb_retry())
        return

    frags = ui.text_to_fragments(reply.text)
    if reply.filepath:
        frags.append(f"\n💾 <i>Fayl: {ui.esc(reply.filepath)}</i>")
        finish(status, frags, kb_script_done())
    else:
        finish(status, frags, kb_chat())


def go_home(sess: Session, chat_id: int):
    """Home card; clears the shared history and reports/resets the cost meter."""
    if session_calls():  # report what the last block of work cost, then start over
        print(session_summary())
        reset_session_usage()
    sess.history = []
    sess.last_text = ""
    ask(chat_id, ui.home_text(), kb_home())


def new_chat(sess: Session, chat_id: int):
    """🔄 Yeni söhbət — clear the shared history, stay where we are."""
    sess.history = []
    sess.last_text = ""
    ask(chat_id, ui.new_chat_text(), kb_chat())


# ---------------------------------------------------------------- dispatch


def dispatch_text(message, sess):
    text = (message.text or "").strip()
    if not text:
        return
    chat_id = message.chat.id
    print(f"[msg] uid={message.from_user.id}: {text[:60]!r}")

    if text.lower().lstrip("/") in ("start", "menu", "cancel", "menyu", "ləğv"):
        go_home(sess, chat_id)
        return

    run_turn(chat_id, sess, text)


def dispatch_cb(call, sess):
    data = call.data or ""
    if call.message is None:
        return
    chat_id = call.message.chat.id
    edit = call.message

    if data == "menu":
        go_home(sess, chat_id)
    elif data == "info":
        ask(chat_id, ui.about_text(), kb(("⬅️ Geri", "menu")))
    elif data == "new":
        new_chat(sess, chat_id)
    elif data == "retry":
        if sess.last_text:
            run_turn(chat_id, sess, sess.last_text, edit=edit)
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
    elif data.startswith("chip:"):
        idx = int(data.split(":", 1)[1])
        if idx >= len(CHIPS):
            return
        # The chip sends its starter phrase as the user's own message.
        run_turn(chat_id, sess, CHIPS[idx][1], edit=edit)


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
    bot.reply_to(message, "🔎 Yalnız mətn mesajları dəstəklənir.\nAşağıdan seçin:", reply_markup=kb_home())


def main():
    ids = ", ".join(str(i) for i in sorted(ALLOWED_USER_IDS)) or "NONE"
    print(f"SMM Telegram bot started (allowed user ids: {ids})")
    analyst.start_prefetch()  # warm the IG snapshot so the first message is instant
    bot.infinity_polling(timeout=30, long_polling_timeout=30)


if __name__ == "__main__":
    main()
