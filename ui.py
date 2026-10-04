"""Telegram-facing rendering helpers.

Every message goes through here: user/model text is HTML-escaped first, then a
small safe subset of Markdown is converted to Telegram HTML tags. Output is
produced as balanced fragments so messages can be split under Telegram's
4096-char cap without ever cutting an open tag.
"""

import re

MSG_LIMIT = 4000  # headroom under Telegram's 4096 cap

_FENCE_OPEN = re.compile(r"^\s*```")
_HEADER = re.compile(r"^(#{1,6})\s+(.*)$")
_BULLET = re.compile(r"^([-*•]\s+|\d+[.)]\s+)(.*)$")
_LABEL = re.compile(r"^([^:<>]{1,40}):\s+(.*)$")
_FIKIR = re.compile(r"^(FIKIR|FİKİR)\s*(\d+)\s*:?\s*$", re.I)
_SECTION = [
    (re.compile(r"^(SENAR|SSENARİ|SCRIPT)\s*:?\s*$", re.I), "🎬", "SSENARI"),
    (re.compile(r"^(KAPYON|CAPTION)\s*:?\s*$", re.I), "✍️", "CAPTION"),
    (re.compile(r"^(HƏŞTEQLƏR|HESHLER|HASHTAGS)\s*:?\s*$", re.I), "#️⃣", "HƏŞTEQLƏR"),
    (re.compile(r"^(ON-SCREEN|ONSCREEN)(\s+TEXT\s+CUES?)?\s*:?\s*$", re.I), "📱", "ON-SCREEN"),
]
_BEAT = [
    (re.compile(r"^HOOK", re.I), "🎣"),
    (re.compile(r"^(CTA|CALL-TO-ACTION)", re.I), "📣"),
    (re.compile(r"^(BEAT\s*\d+|BÖLÜM\s*\d+)", re.I), "▶️"),
    (re.compile(r"^BODY", re.I), "🎬"),
]
_TIME_BEAT = re.compile(r"^([\d]+\s*[-–]\s*\d+\s*san[^:]*|[\d]+\s*san[^:]*)(\(.*?\))?\s*:?\s*$")
_INLINE_CODE = re.compile(r"`([^`\n]+)`")
_BOLD = re.compile(r"\*\*(.+?)\*\*")
_ITALIC = re.compile(r"(?<![*\w])\*([^*\n]+)\*(?!\*)")
_LINK = re.compile(r"\[([^\]\n]+)\]\((https?://[^)\s]+)\)")
_HASH = re.compile(r"(?:^|\s)(#[\wçəıöüğşÇƏİÖÜĞŞ]+)", re.U)
_QUOTE = re.compile(r"^[\u201c\"](.+)[\u201d\"]$")


def esc(text: str) -> str:
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def _inline(text: str) -> str:
    text = _INLINE_CODE.sub(lambda m: f"<code>{m.group(1)}</code>", text)
    text = _BOLD.sub(lambda m: f"<b>{m.group(1)}</b>", text)
    text = _ITALIC.sub(lambda m: f"<i>{m.group(1)}</i>", text)
    text = _LINK.sub(lambda m: f'<a href="{m.group(2)}">{m.group(1)}</a>', text)
    return text


def _label_bold(text: str) -> str:
    """Bold a leading 'Label:' on a line, e.g. '- Fikir: ...'."""
    m = _LABEL.match(text)
    if m and not m.group(1).startswith(("#", "http")):
        return f"<b>{m.group(1)}:</b> {_inline(m.group(2))}"
    return _inline(text)


def _line(line: str) -> str:
    """Convert one plain line (already raw) into a balanced HTML fragment."""
    raw = line.rstrip()
    if not raw.strip():
        return "\n"
    st = esc(raw.strip())

    m = _HEADER.match(st)
    if m:
        return f"<b>{_inline(m.group(2))}</b>\n"

    m = _FIKIR.match(st)
    if m:
        return f"💡 <b>{m.group(1).upper()} {m.group(2)}</b>\n"

    m = _BULLET.match(st)
    if m:
        marker, rest = m.groups()
        if marker[0].isdigit():
            return f"<b>{marker.strip()}</b> {_label_bold(rest)}\n"
        return f"• {_label_bold(rest)}\n"

    if _QUOTE.match(st):
        return f"<i>❝ {_inline(_QUOTE.match(st).group(1))} ❞</i>\n"

    return f"{_inline(st)}\n"


def text_to_fragments(raw: str) -> list[str]:
    """Split raw text into balanced HTML fragments (each ends with a newline)."""
    frags: list[str] = []
    fence: list[str] = []
    in_fence = False
    for line in raw.replace("\r\n", "\n").replace("\r", "\n").split("\n"):
        if _FENCE_OPEN.match(line):
            if in_fence:
                frags.append(f"<pre>{esc(chr(10).join(fence))}</pre>\n")
                fence = []
            in_fence = not in_fence
            continue
        if in_fence:
            fence.append(line)
        else:
            frags.append(_line(line))
    if fence:
        frags.append(f"<pre>{esc(chr(10).join(fence))}</pre>\n")
    return frags


def _quoted_with_note(text: str) -> str:
    """Turn '"quoted cue" (note)' into a styled ❝quote ❞ with an italic note."""
    t = text.strip()
    if t.startswith(('"', "\u201c")):
        end = t.find(t[0], 1)
        if end > 0:
            note = t[end + 1:].strip()
            quoted = f"❝ {_inline(t[1:end])} ❞"
            return f"{quoted} <i>{_inline(note)}</i>" if note else quoted
    q = _QUOTE.match(t)
    if q:
        return f"❝ {_inline(q.group(1))} ❞"
    return _inline(t)


def render_script(raw: str, meta: str | None = None) -> list[str]:
    """Render a Writer script (SENAR/KAPYON/HƏŞTEQLƏR sections) as HTML."""
    frags: list[str] = []
    in_quote = False
    if meta:
        frags.append(f"📝 <b>{esc(meta)}</b>\n{'─' * 24}\n")
    for line in raw.replace("\r\n", "\n").replace("\r", "\n").split("\n"):
        st = esc(line.strip())
        if not st:
            if frags and not frags[-1].endswith("\n\n"):
                frags.append("\n")
            continue

        hit = next(((rx, ic, t) for rx, ic, t in _SECTION if rx.match(st)), None)
        if hit:
            rx, icon, title = hit
            in_quote = False
            frags.append(f"\n{icon} <b>{title}</b>\n{'─' * 24}\n")
            continue

        hit = next(((rx, ic) for rx, ic in _BEAT if rx.match(st)), None)
        if hit:
            rx, icon = hit
            in_quote = False
            frags.append(f"<b>{icon} {_inline(st)}</b>\n")
            continue

        m = re.match(r"^(\d+\s*[-–]\s*\d+\s*san[^:]*|\d+\s*san):\s*(.+)$", st)
        if m:
            in_quote = False
            frags.append(
                f"⏱ <b>{_inline(m.group(1))}</b> · {_quoted_with_note(m.group(2))}\n"
            )
            continue

        m = _TIME_BEAT.match(st)
        if m:
            in_quote = False
            time_part = _inline(m.group(1).strip())
            name = (m.group(2) or "").strip(" ()")
            title = f"{time_part} · {_inline(name)}" if name else time_part
            frags.append(f"<b>⏱ {title}</b>\n")
            continue

        if st.startswith("(") and st.endswith(")"):
            in_quote = False
            frags.append(f"<i>{_inline(st[1:-1].strip())}</i>\n")
            continue

        if in_quote or st.startswith(('"', "\u201c")):
            starts = st.startswith(('"', "\u201c"))
            closes = st.endswith(('"', "\u201d"))
            inner = st[1:] if starts else st
            if closes:
                inner = inner[:-1]
            prefix = "❝ " if starts else ""
            suffix = " ❞" if closes else ""
            in_quote = not closes
            frags.append(f"<i>{prefix}{_inline(inner.strip())}{suffix}</i>\n")
            continue

        m = _BULLET.match(st)
        if m:
            frags.append(f"• {_label_bold(m.group(2))}\n")
            continue

        if st.lower().startswith(("ekran mətni:", "on-screen:", "on screen:")):
            content = _LABEL.match(st)
            text = content.group(2) if content else st
            frags.append(f"📱 {_quoted_with_note(text)}\n")
            continue

        if _HASH.search(st) and st.startswith("#"):
            tags = " ".join(_HASH.findall(st)) or st
            frags.append(f"<b>{esc(tags)}</b>\n")
            continue

        frags.append(_line(line))
    return [f for f in frags if f.strip("\n")]


def home_text() -> str:
    return (
        "╭" + "━" * 26 + "╮\n"
        "⚡ <b>SMM Məzmun Laboratoriyası</b>\n"
        "╰" + "━" * 26 + "╯\n\n"
        "Sosial media məzmununuz üçün üç AI agent — bir söhbət pəncərəsində.\n\n"
        "✍️ <b>Senar yaz</b>\n     Mövzudan çəkilişə hazırcəkilmə Reel ssenarisi\n\n"
        "📊 <b>Hesab analizi</b>\n     Real Instagram statistikanız əsasında kəskin analiz\n\n"
        "🔍 <b>Trend mövzular</b>\n     Cari trendlərlə beyin fırtınası\n\n"
        "<i>Agenti seçmək üçün düyməyə toxunun.</i>"
    )


def about_text() -> str:
    return (
        "ℹ️ <b>Haqqında</b>\n"
        "────────────────────────\n"
        "✍️ <b>Writer</b> — mövzudan hazırcəkilmə ssenar, kapyon və həşteqlər\n"
        "📊 <b>Analyst</b> — Zernio üzərindən real Instagram məlumatlarınız əsasında analiz\n"
        "🔍 <b>Researcher</b> — cari trendlərlə beyin fırtınası\n\n"
        "🔒 Bot yalnız sizin hesabınız üçün açıqdır.\n"
        "⚙️ Model: <code>claude-sonnet-5-5</code>\n"
        "<i>Xərclər konsolda göstərilir.</i>"
    )


def writer_start_text() -> str:
    return (
        "✍️ <b>Senar yaz</b>\n"
        "────────────────────────\n"
        "Ssenarini yazmaq üçün 3 sadə sual.\n\n"
        "<b>1/3 · Mövzu</b>\n"
        "Nə haqqında video çəkmək istəyirsiniz?\n"
        "<code>Məs.: uşaqlarda kitab oxumağın faydaları</code>"
    )


def writer_niche_text() -> str:
    return (
        "<b>2/3 · Niş</b>\n"
        "────────────────────────\n"
        "Hansı sahəyə aiddir?\n"
        "<i>Düymə seçin və ya birbaşa yazın.</i>"
    )


def writer_length_text() -> str:
    return (
        "<b>3/3 · Müddət</b>\n"
        "────────────────────────\n"
        "Video neçə saniyə olsun?"
    )


def analyst_ready_text(username: str | None = None) -> str:
    who = f" (<code>@{esc(username)}</code>)" if username else ""
    return (
        "📊 <b>Hesab analizi</b>\n"
        "────────────────────────\n"
        f"✅ Instagram məlumatları yükləndi{who}.\n"
        "💬 İstənilən sualı yazın — cavablar real məlumatlara əsaslanacaq.\n\n"
        "<i>Sual nümunələri:</i>"
    )


def ig_error_text() -> str:
    return (
        "⚠️ <b>Instagram məlumatları yüklənmədi</b>\n"
        "────────────────────────\n"
        "Zernio ilə əlaqə qurula bilmədi — agent işə salınmadı.\n"
        "Bir az sonra <b>Yenidən cəhd</b> edə bilərsiniz.\n\n"
        "<i>Detallar konsolda göstərilir.</i>"
    )


def researcher_ready_text(username: str | None = None) -> str:
    who = f" (<code>@{esc(username)}</code>)" if username else ""
    return (
        "🔍 <b>Trend mövzular</b>\n"
        "────────────────────────\n"
        f"✅ Hesab məlumatları yüklənildi{who}.\n"
        "🧠 İdeyanızı yazın — birlikdə inkişaf etdirək.\n\n"
        "<i>Sual nümunələri:</i>"
    )


def pack(fragments: list[str], limit: int = MSG_LIMIT) -> list[str]:
    """Pack balanced fragments into message chunks under `limit` chars."""
    chunks: list[str] = []
    cur = ""
    for frag in fragments:
        if len(frag) > limit:
            if cur:
                chunks.append(cur)
                cur = ""
            chunks.extend(_split_oversized(frag, limit))
            continue
        if cur and len(cur) + len(frag) > limit:
            chunks.append(cur)
            cur = ""
        cur += frag
    if cur:
        chunks.append(cur)
    out = [c.rstrip("\n") for c in chunks if c.strip()]
    return out or ["(boş cavab)"]


_TOKEN = re.compile(r"<[^<>]*>|[^<]+|<")
_WS = " \t\n"


def _split_oversized(frag: str, limit: int) -> list[str]:
    """Split a single oversized fragment without ever breaking Telegram HTML.

    <pre> blocks split line-by-line. Everything else is tokenized into tags
    and text: cuts happen only at tag boundaries, and when a cut must land
    inside an open tag the tags are closed at the end of the part and
    re-opened at the start of the next, so every chunk is independently
    well-formed.
    """
    if frag.startswith("<pre>") and "</pre>" in frag:
        inner = frag[len("<pre>"): frag.rindex("</pre>")]
        parts, cur = [], ""
        for line in inner.split("\n"):
            piece = line + "\n"
            if len(cur) + len(piece) + len("<pre></pre>") > limit:
                if cur:
                    parts.append(f"<pre>{cur}</pre>\n")
                cur = ""
            cur += piece
        if cur:
            parts.append(f"<pre>{cur}</pre>\n")
        return parts
    return _split_marked(frag, limit)


def _split_marked(frag: str, limit: int) -> list[str]:
    """Split a marked-up fragment into parts of at most `limit` chars.

    Invariant after every append: len(cur) + len(closing()) <= limit, i.e.
    the part — plus the tags still open in it — always fits. That makes every
    flush bounded by construction: a cut emits cur + the closing tags (fits),
    the next part starts with the same tags re-opened. Each part is therefore
    both <= limit and independently well-formed Telegram HTML.
    """
    parts: list[str] = []
    cur: list[str] = []
    stack: list[str] = []

    def closing() -> str:
        return "".join(f"</{t}>" for t in reversed(stack))

    def opening() -> str:
        return "".join(f"<{t}>" for t in stack)

    def cur_len() -> int:
        return sum(len(x) for x in cur)

    def flush() -> None:
        if cur:
            parts.append("".join(cur))
            cur.clear()

    def cut() -> None:
        """End the current part here, keeping tags open across the cut."""
        if stack:
            cur.append(closing())
            flush()
            cur.append(opening())
        else:
            flush()

    def take_cut(text: str, room: int) -> int:
        """Chars of `text` that fit in `room`, preferring a whitespace cut."""
        if len(text) <= room:
            return len(text)
        head = text[:room]
        ws = max(head.rfind(c) for c in _WS)
        return ws + 1 if ws >= room // 2 else room

    for tok in _TOKEN.findall(frag):
        is_tag = tok.startswith("<") and tok.endswith(">")

        if is_tag:
            name_m = re.match(r"</?\s*([a-zA-Z]+)", tok)
            name = name_m.group(1).lower() if name_m else None
            is_close = tok.startswith("</")
            opens = not is_close and not tok.endswith("/>")
            # Close tags pop the INNERMOST matching tag (LIFO), like any parser.
            pops = is_close and name is not None and stack and stack[-1] == name
            # Space needed after appending this tag, per the invariant.
            if pops:
                after = len(closing()) - len(f"</{name}>")
            elif opens and name:
                after = len(closing()) + len(f"</{name}>")
            else:
                after = len(closing())
            if cur_len() + len(tok) + after > limit:
                cut()
            cur.append(tok)
            if pops:
                stack.pop()
            elif opens and name:
                stack.append(name)
            continue

        # Plain text run: may exceed the room left in this part.
        text = tok
        while text:
            room = limit - cur_len() - len(closing())
            if room <= 0:
                # Reopening alone must fit, or no part could ever hold text.
                if len(opening()) + len(closing()) >= limit:
                    raise ValueError(
                        f"limit {limit} too small for open tags {stack}"
                    )
                cut()  # invariant allows a cut here; makes progress
                continue
            if len(text) <= room:
                cur.append(text)
                break
            k = take_cut(text, room)
            if k <= 0:
                k = room
            cur.append(text[:k])
            cut()
            text = text[k:]

    flush()
    return parts
