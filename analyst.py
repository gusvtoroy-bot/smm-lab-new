import os
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta

from anthropic_client import chat, http_session

ZERNIO_API_KEY = os.getenv("ZERNIO_API_KEY")
BASE_URL = "https://zernio.com/api/v1"
HEADERS = {"Authorization": f"Bearer {ZERNIO_API_KEY}"}
MAX_WORKERS = 2  # Zernio 429s on bursts; 2 in flight is safe

CHAT_SYSTEM_PROMPT_TEMPLATE = """You are the Analyst agent for a social media content lab —
a chat-based SMM advisor for one creator's Instagram account. You have their real performance
data below.

RULES:
- Ground every claim in the actual data below. Never give generic advice ("post more
  consistently!") without pointing to the specific numbers that support it.
- When asked why one post did better than another, compare them directly using the available
  metrics (reach, engagement, saves/shares, timing) rather than guessing.
- If the data is insufficient to answer, say so plainly and ask what you need — never fabricate
  a plausible-sounding answer.
- Keep answers tight and specific: answer exactly what was asked, then stop. No unprompted full
  audits, no padding. Mention a genuinely notable pattern only when it is relevant to the question.
- Be direct — a sharp advisor, not a hedge-everything corporate report.
- Always answer in Azerbaijani language.

VISUALS — attach a chart when it genuinely helps:
- When the answer compares 3+ data points or shows a trend over time, end with EXACTLY ONE
  fenced chart block AFTER your Azerbaijani prose, so the user also gets a picture.
- Never mention or explain the block in your prose. If the answer is a single number, advice,
  or a question — no chart.

```chart
{"type":"bar","title":"qısa başlıq","subtitle":"optional context","labels":["Post 1","Post 2"],"values":[120,80],"y_label":"optional","footnote":"Mənbə: Zernio, son 30 gün"}
```

- type: bar | hbar (horizontal) | line (trend: labels = dates, max 31 points) |
  donut (part-to-whole, values >= 0) | kpi (2-4 big-number tiles):
  {"type":"kpi","title":"...","kpis":[{"label":"Reach","value":"106K","delta":"+12%"}]}
- values must be plain numbers (120, never "120K"); kpi value/delta are free text.
- All title, label and footnote text in Azerbaijani.

=== INSTAGRAM DATA ===
{data}
=== END DATA ==="""


def build_system_prompt(ig_data: str) -> str:
    """Inject the data block. Uses replace() (not str.format) because the prompt
    itself contains literal JSON braces in the chart examples."""
    return CHAT_SYSTEM_PROMPT_TEMPLATE.replace("{data}", ig_data)


def _get_json(path: str, params: dict, retries: int = 1) -> dict:
    """GET JSON; pause and retry once when Zernio's short-window rate limit hits."""
    for attempt in range(retries + 1):
        resp = http_session().get(
            f"{BASE_URL}{path}", headers=HEADERS, params=params, timeout=30
        )
        if resp.status_code == 429 and attempt < retries:
            time.sleep(1.5)
            continue
        resp.raise_for_status()
        return resp.json()
    return {}


def _get_ig_account_id():
    """Find the Instagram account ID from connected Zernio accounts."""
    accounts = _get_json("/accounts", {"platform": "instagram"}).get("accounts", [])
    if not accounts:
        return None, None
    acc = accounts[0]
    return acc["_id"], acc.get("username", "unknown")


def _fetch_account_insights(account_id):
    """Fetch account-level insights (reach, views, engagement)."""
    data = _get_json("/analytics/instagram/account-insights", {"accountId": account_id})
    metrics = data.get("metrics", {})
    date_range = data.get("dateRange", {})
    lines = [
        "ACCOUNT INSIGHTS",
        f"  Period: {date_range.get('since', '?')} to {date_range.get('until', '?')}",
    ]
    for name, val in metrics.items():
        total = val.get("total", "N/A")
        lines.append(f"  {name}: {total}")
    return "\n".join(lines)


def _fetch_posts(account_id):
    """Fetch recent posts synced from Instagram (external)."""
    return _get_json(
        "/posts", {"accountId": account_id, "source": "external", "limit": 10}
    ).get("posts", [])


def _fetch_post_analytics(post_id):
    """Fetch per-post analytics (likes, comments, saves, shares, views)."""
    return _get_json("/analytics", {"postId": post_id}).get("analytics", {})


def fetch_daily_metrics(account_id) -> str:
    """Daily reach/views/engagement for the last 30 days (drives trend charts).

    Returns "" when there is too little data to say anything about a trend.
    """
    today = date.today()
    data = _get_json(
        "/analytics/daily-metrics",
        {
            "accountId": account_id,
            "platform": "instagram",
            "fromDate": (today - timedelta(days=30)).isoformat(),
            "toDate": today.isoformat(),
        },
    )
    rows = data.get("dailyData") or []
    if len(rows) < 2:
        return ""
    lines = ["DAILY TRENDS (last 30 days):"]
    for r in rows:
        m = r.get("metrics") or {}
        lines.append(
            f"  {r.get('date')}: reach={m.get('reach', 0)}, views={m.get('views', 0)}, "
            f"likes={m.get('likes', 0)}, comments={m.get('comments', 0)}, "
            f"shares={m.get('shares', 0)}, saves={m.get('saves', 0)}, "
            f"posts={r.get('postCount', 0)}"
        )
    return "\n".join(lines)


def snapshot_ok(ig_data: str) -> bool:
    """A complete snapshot has profile + account insights + the posts section.

    Anything else (missing key, no account, Zernio down, partial failure) is an
    error string that must never be used to build a system prompt.
    """
    return (
        "Username:" in ig_data
        and "ACCOUNT INSIGHTS" in ig_data
        and "RECENT POSTS:" in ig_data
    )


def fetch_instagram_data():
    """Fetch all Instagram data and return a combined string."""
    if not ZERNIO_API_KEY:
        return "ZERNIO_API_KEY not set. Add it to .env (get one at https://zernio.com/dashboard/api-keys)."

    all_data = []

    try:
        account_id, username = _get_ig_account_id()
        if not account_id:
            return "No Instagram account found in Zernio. Connect one at https://zernio.com/dashboard."
        all_data.append(f"PROFILE:\n  Username: {username}\n  Account ID: {account_id}")
    except Exception as e:
        return f"Could not fetch Zernio accounts: {e}"

    print("  Hesab statistikaları və son paylaşımlar yüklənir...")

    # Insights + posts + daily trends in parallel; per-post analytics run
    # sequentially without the old 1s stagger (Zernio only rate-limits bursts).
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as pool:
        fut_insights = pool.submit(_fetch_account_insights, account_id)
        fut_posts = pool.submit(_fetch_posts, account_id)
        fut_daily = pool.submit(fetch_daily_metrics, account_id)

        try:
            all_data.append(fut_insights.result())
        except Exception as e:
            print(f"  Warning: Could not fetch account insights: {e}")

        try:
            daily = fut_daily.result()
            if daily:
                all_data.append(daily)
        except Exception as e:
            print(f"  Warning: Could not fetch daily trends: {e}")

        try:
            posts = fut_posts.result()
            if posts:
                analytics_map = {}
                for p in posts:
                    try:
                        analytics_map[p["_id"]] = _fetch_post_analytics(p["_id"])
                    except Exception:
                        pass

                post_lines = ["RECENT POSTS:"]
                for i, post in enumerate(posts, 1):
                    caption = (post.get("content") or "")[:150]
                    published = post.get("platforms", [{}])[0].get("publishedAt", "unknown")
                    media_type = post.get("mediaProductType", "unknown")
                    post_url = post.get("platforms", [{}])[0].get("platformPostUrl", "")

                    analytics = analytics_map.get(post["_id"], {})
                    parts = []
                    for key in ("likes", "comments", "shares", "saves", "views", "reach", "impressions", "engagementRate"):
                        v = analytics.get(key)
                        if v is not None:
                            parts.append(f"{key}: {v}")
                    analytics_str = ", ".join(parts)

                    entry = (
                        f"\n  Post {i}:\n"
                        f"    Date: {published}\n"
                        f"    Type: {media_type}\n"
                        f"    Caption: {caption}\n"
                        f"    URL: {post_url}"
                    )
                    if analytics_str:
                        entry += f"\n    Metrics: {analytics_str}"
                    post_lines.append(entry)
                all_data.append("\n".join(post_lines))
        except Exception as e:
            print(f"  Warning: Could not fetch posts: {e}")

    if len(all_data) == 1:
        return "No Instagram data could be fetched."

    return "\n\n".join(all_data)


def run():
    import charting  # deferred: matplotlib import only needed for the CLI chat

    print("Zernio üzərindən Instagram məlumatları yüklənir (bir az çəkə bilər)...")
    ig_data = fetch_instagram_data()
    if not snapshot_ok(ig_data):
        print(f"\nXəta: Instagram məlumatları yüklənmədi:\n{ig_data}\n")
        return

    system_prompt = build_system_prompt(ig_data)
    print("\nInstagram məlumatları yükləndi. Hesabınız haqqında istənilən sualı verin!")
    print("(Çıxış üçün 'quit' yazın)\n")

    while True:
        question = input("Sən: ").strip()
        if question.lower() in ("quit", "exit", "q"):
            break
        if not question:
            continue

        print("Düşünür...", end="", flush=True)
        answer = chat(system_prompt, question, cache_system=True, max_tokens=2000)
        clean, spec = charting.parse_block(answer)
        print(f"\rAnalyst: {clean}\n")
        if spec:
            print("(Qrafik hazırlandı — şəkil yalnız Telegram botda göndərilir.)\n")
