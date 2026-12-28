from collections import Counter
from datetime import datetime, timezone
import hashlib
import http.client
import json
import os
from pathlib import Path
import random
import re
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET

ARCHIVE_PATH = Path("archive.json")
ROOT_README_PATH = Path("README.md")
ARXIV_API_URL = "https://export.arxiv.org/api/query"
GEMINI_API_URL = "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions"
DEFAULT_MODELS = ("gemini-2.5-flash", "gemini-2.5-flash-lite")

ARXIV_SEARCH_QUERY = os.getenv("ARXIV_QUERY", "cat:cs.AI OR cat:cs.CL OR cat:cs.LG")
ARXIV_MAX_RESULTS = int(os.getenv("ARXIV_MAX_RESULTS", "25"))

MAX_ATTEMPTS = 3
API_MAX_RETRIES = 3
RETRYABLE_STATUS_CODES = {429, 500, 502, 503, 504}
FALLBACK_STATUS_CODES = {404, 429, 500, 502, 503, 504}

DAILY_MIN_DIGESTS = int(os.getenv("DAILY_MIN_DIGESTS", "2"))
DAILY_MAX_DIGESTS = int(os.getenv("DAILY_MAX_DIGESTS", "4"))
WINDOW_END_HOUR_UTC = int(os.getenv("WINDOW_END_HOUR_UTC", "20"))
JITTER_MAX_SECONDS = int(os.getenv("JITTER_MAX_SECONDS", "120"))

PRIORITY_KEYWORDS = (
    "llm",
    "language model",
    "agent",
    "rag",
    "retrieval",
    "reasoning",
    "inference",
    "quantization",
    "attention",
    "transformer",
    "alignment",
    "benchmark",
    "multimodal",
    "evaluation",
    "fine-tuning",
    "context",
)

REQUIRED_SECTION_KEYWORDS = (
    ("ozet", "Tek Paragrafta Özet"),
    ("problem", "Çözülen Problem ve Temel Yenilik"),
    ("yontem", "Teknik Yöntem ve Mimari"),
    ("bulgu", "Bulgular ve Kısıtlar"),
    ("uretim", "Üretimde ve Mülakatta Ne İşe Yarar"),
)


class QuotaExhaustedError(RuntimeError):
    """Tum modellerde Gemini API kotasi (429) doldugunda firlatilir."""


def normalize_tr(text: str) -> str:
    table = str.maketrans("çğıİöşüÇĞÖŞÜ", "cgiiosucgosu")
    return text.translate(table).lower()


def set_github_output(key: str, value: str) -> None:
    output_file = os.getenv("GITHUB_OUTPUT")
    if output_file:
        clean_value = str(value).replace("\r", " ").replace("\n", " ").strip()
        with open(output_file, "a", encoding="utf-8") as f:
            f.write(f"{key}={clean_value}\n")


def get_model_chain() -> list[str]:
    raw_models = os.getenv("LLM_MODELS", "").strip()
    if raw_models:
        models = [m.strip() for m in raw_models.split(",") if m.strip()]
        if models:
            return models
    single = os.getenv("LLM_MODEL", "").strip()
    if single:
        return [single]
    return list(DEFAULT_MODELS)


def get_daily_target(
    date_str: str,
    min_count: int = DAILY_MIN_DIGESTS,
    max_count: int = DAILY_MAX_DIGESTS,
) -> int:
    if max_count <= min_count:
        return min_count
    digest = hashlib.sha256(f"digest-target:{date_str}".encode("utf-8")).digest()
    span = max_count - min_count + 1
    return min_count + (int.from_bytes(digest[:4], "big") % span)


def should_run_in_slot(
    date_str: str,
    utc_hour: int,
    done_today: int,
    daily_target: int,
    window_end_hour: int = WINDOW_END_HOUR_UTC,
) -> bool:
    remaining = daily_target - done_today
    if remaining <= 0:
        return False

    slots_left = max(1, window_end_hour - utc_hour + 1)
    if remaining >= slots_left:
        return True

    digest = hashlib.sha256(f"digest-slot:{date_str}:{utc_hour}:{done_today}".encode("utf-8")).digest()
    roll = int.from_bytes(digest[:4], "big") / 0xFFFFFFFF
    return roll < (remaining / slots_left)


def normalize_arxiv_id(raw_id_url: str) -> str:
    """'http://arxiv.org/abs/2612.12345v2' -> '2612.12345'"""
    tail = raw_id_url.strip().rstrip("/").split("/")[-1]
    return re.sub(r"v\d+$", "", tail)


def clean_whitespace(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "")).strip()


def parse_arxiv_feed(xml_text: str) -> list[dict]:
    """ArXiv Atom XML ciktisini temiz makale listesine donusturur."""
    ns = {"atom": "http://www.w3.org/2005/Atom"}
    root = ET.fromstring(xml_text)
    papers: list[dict] = []

    for entry in root.findall("atom:entry", ns):
        raw_id = entry.findtext("atom:id", default="", namespaces=ns)
        title = clean_whitespace(entry.findtext("atom:title", default="", namespaces=ns))
        summary = clean_whitespace(entry.findtext("atom:summary", default="", namespaces=ns))
        published = clean_whitespace(entry.findtext("atom:published", default="", namespaces=ns))[:10]
        if not raw_id or not title or not summary:
            continue

        arxiv_id = normalize_arxiv_id(raw_id)
        authors = [
            clean_whitespace(a.findtext("atom:name", default="", namespaces=ns))
            for a in entry.findall("atom:author", ns)
        ]
        authors = [a for a in authors if a]

        categories = [
            c.attrib.get("term", "").strip()
            for c in entry.findall("atom:category", ns)
            if c.attrib.get("term")
        ]

        abs_url = f"https://arxiv.org/abs/{arxiv_id}"
        pdf_url = f"https://arxiv.org/pdf/{arxiv_id}.pdf"

        papers.append(
            {
                "arxiv_id": arxiv_id,
                "title": title,
                "authors": authors[:6],
                "published": published,
                "categories": categories[:4],
                "summary": summary,
                "abs_url": abs_url,
                "pdf_url": pdf_url,
            }
        )

    return papers


def fetch_recent_arxiv_papers(
    query: str = ARXIV_SEARCH_QUERY,
    max_results: int = ARXIV_MAX_RESULTS,
) -> list[dict]:
    params = urllib.parse.urlencode(
        {
            "search_query": query,
            "start": 0,
            "max_results": max_results,
            "sortBy": "submittedDate",
            "sortOrder": "descending",
        }
    )
    url = f"{ARXIV_API_URL}?{params}"
    req = urllib.request.Request(
        url,
        headers={"User-Agent": "ai-paper-digest/1.0 (https://github.com/kayrabese/ai-paper-digest)"},
    )

    for retry in range(1, API_MAX_RETRIES + 1):
        try:
            with urllib.request.urlopen(req, timeout=45) as resp:
                xml_text = resp.read().decode("utf-8", errors="replace")
            return parse_arxiv_feed(xml_text)
        except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError, OSError, http.client.HTTPException) as exc:
            if retry < API_MAX_RETRIES:
                wait_seconds = 5 * (2 ** (retry - 1))
                print(f"ArXiv API gecici hata ({exc}), {wait_seconds} sn bekleniyor...", flush=True)
                time.sleep(wait_seconds)
                continue
            raise RuntimeError(f"ArXiv API erisim hatasi: {exc}") from exc

    return []


def score_paper(paper: dict) -> int:
    haystack = f"{paper['title']} {paper['summary']}".lower()
    return sum(1 for kw in PRIORITY_KEYWORDS if kw in haystack)


def select_next_paper(papers: list[dict], archived_ids: set[str]) -> dict | None:
    """Daha once ozetlenmemis makaleler arasindan en yuksek etkili olani secer."""
    fresh = [p for p in papers if p["arxiv_id"] not in archived_ids]
    if not fresh:
        return None
    fresh.sort(key=lambda p: (score_paper(p), p.get("published", "")), reverse=True)
    return fresh[0]


def call_gemini_text(messages: list[dict], temperature: float = 0.25) -> str:
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY ortam degiskeni tanimli degil!")

    models = get_model_chain()
    last_error: Exception | None = None
    all_quota_exhausted = True

    for model_idx, model_name in enumerate(models):
        has_fallback = model_idx < len(models) - 1
        payload = {
            "model": model_name,
            "messages": messages,
            "temperature": temperature,
        }
        req = urllib.request.Request(
            GEMINI_API_URL,
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {api_key}",
            },
            method="POST",
        )

        body = None
        for retry in range(1, API_MAX_RETRIES + 1):
            try:
                with urllib.request.urlopen(req, timeout=60) as resp:
                    body = json.loads(resp.read().decode("utf-8"))
                break
            except urllib.error.HTTPError as exc:
                err_body = exc.read().decode("utf-8", errors="ignore")
                if exc.code in RETRYABLE_STATUS_CODES and retry < API_MAX_RETRIES:
                    wait_seconds = 5 * (2 ** (retry - 1))
                    print(
                        f"[{model_name}] gecici hata ({exc.code}), "
                        f"{wait_seconds} sn beklenip tekrar denenecek ({retry}/{API_MAX_RETRIES})...",
                        flush=True,
                    )
                    time.sleep(wait_seconds)
                    continue

                if exc.code != 429:
                    all_quota_exhausted = False

                if has_fallback and exc.code in FALLBACK_STATUS_CODES:
                    next_model = models[model_idx + 1]
                    print(
                        f"[{model_name}] basarisiz ({exc.code}), yedek modele geciliyor: [{next_model}]",
                        flush=True,
                    )
                    last_error = exc
                    break

                if exc.code == 429:
                    raise QuotaExhaustedError(f"Gemini API kotasi doldu (429): {err_body}") from exc
                raise RuntimeError(f"Gemini API hatasi ({exc.code}): {err_body}") from exc
            except (urllib.error.URLError, TimeoutError, OSError, http.client.HTTPException) as exc:
                all_quota_exhausted = False
                if retry < API_MAX_RETRIES:
                    wait_seconds = 5 * (2 ** (retry - 1))
                    print(
                        f"[{model_name}] baglanti hatasi ({exc}), "
                        f"{wait_seconds} sn beklenip tekrar denenecek ({retry}/{API_MAX_RETRIES})...",
                        flush=True,
                    )
                    time.sleep(wait_seconds)
                    continue

                if has_fallback:
                    next_model = models[model_idx + 1]
                    print(
                        f"[{model_name}] baglanti hatasi ({exc}), yedek modele geciliyor: [{next_model}]",
                        flush=True,
                    )
                    last_error = exc
                    break

                raise RuntimeError(f"Gemini API baglanti hatasi: {exc}") from exc

        if body is not None:
            choices = body.get("choices") if isinstance(body, dict) else None
            if not choices or not isinstance(choices, list):
                raise ValueError(f"Beklenmeyen API yanit yapisi: {body}")
            message = choices[0].get("message") if isinstance(choices[0], dict) else None
            content = message.get("content") if isinstance(message, dict) else None
            if not isinstance(content, str) or not content.strip():
                raise ValueError("Model bos metin dondurdu.")
            return content.strip()

    if all_quota_exhausted:
        raise QuotaExhaustedError("Tum modellerde Gemini API kotasi doldu (429).") from last_error
    raise RuntimeError(f"Tum modeller basarisiz oldu ({', '.join(models)}): {last_error}") from last_error


def clean_markdown_output(raw_md: str) -> str:
    text = raw_md.strip()
    if re.match(r"^```(?:markdown|md)\s*\n", text, flags=re.IGNORECASE) and text.endswith("```"):
        text = re.sub(r"^```(?:markdown|md)\s*\n", "", text, count=1, flags=re.IGNORECASE)
        text = text[:-3].rstrip()
    return text + "\n"


def validate_digest_markdown(md_text: str) -> list[str]:
    errors: list[str] = []
    if len(md_text.strip()) < 600:
        errors.append("Ozet dokumani cok kisa (en az 600 karakter olmali).")

    headings_norm = normalize_tr("\n".join(re.findall(r"^#{1,3}\s+(.+)$", md_text, flags=re.MULTILINE)))
    for keyword, label in REQUIRED_SECTION_KEYWORDS:
        if keyword not in headings_norm:
            errors.append(f"Gerekli bolum basligi eksik: {label} ('{keyword}')")

    return errors


def build_final_markdown(paper: dict, body_md: str, digested_date: str) -> str:
    authors_str = ", ".join(paper["authors"]) if paper["authors"] else "Bilinmiyor"
    cats_str = " · ".join(f"`{c}`" for c in paper["categories"]) if paper["categories"] else "`cs.AI`"
    header = (
        f"# {paper['title']}\n\n"
        f"> **ArXiv ID:** `{paper['arxiv_id']}` · **Yayın Tarihi:** {paper['published']} · **Özet Tarihi:** {digested_date}  \n"
        f"> **Yazarlar:** {authors_str}  \n"
        f"> **Kategoriler:** {cats_str}  \n"
        f"> **Bağlantılar:** [ArXiv Sayfası]({paper['abs_url']}) · [PDF]({paper['pdf_url']})\n\n"
        "---\n\n"
    )
    # Model cevabinin basinda ayni H1 basligi varsa ciftlenmesini onle
    cleaned_body = re.sub(r"^#\s+.+\n+", "", body_md.lstrip(), count=1)
    return header + cleaned_body.strip() + "\n"


def build_stats_summary(archive: list[dict]) -> str:
    """archive.json verisinden toplam makale ve kategori dagilimi ozeti uretir."""
    total = len(archive)
    if total == 0:
        return "> **Arşiv İstatistikleri:** Henüz özetlenen makale yok."

    cat_counts: Counter[str] = Counter()
    for item in archive:
        for cat in item.get("categories", [])[:2]:
            cat_counts[cat] += 1

    top_cats = ", ".join(f"`{cat}` ({cnt})" for cat, cnt in cat_counts.most_common(4))
    suffix = f" · **Öne Çıkan Kategoriler:** {top_cats}" if top_cats else ""
    return f"> **Arşiv İstatistikleri:** Toplam **{total}** makale özetlendi{suffix}"


def update_root_readme(entry: dict, archive: list[dict] | None = None) -> None:
    if not ROOT_README_PATH.exists():
        return

    content = ROOT_README_PATH.read_text(encoding="utf-8")
    marker = "<!-- DIGEST_LIST -->"
    placeholder = "*İlk otomatik ArXiv makale özeti bekleniyor...*"
    cats = " ".join(f"`{c}`" for c in entry.get("categories", [])[:2])
    new_line = (
        f"- **[{entry['title']}](./{entry['file_path']})** "
        f"({entry['digested_at']}) {cats} — [ArXiv]({entry['abs_url']})"
    )

    if new_line not in content:
        content = content.replace(f"{placeholder}\n", "")
        content = content.replace(placeholder, "")
        if marker in content:
            content = content.replace(marker, f"{marker}\n{new_line}", 1)
        else:
            content = content.rstrip() + f"\n\n{new_line}\n"

    if archive is not None:
        stats_line = build_stats_summary(archive)
        stats_block = f"<!-- STATS_START -->\n{stats_line}\n<!-- STATS_END -->"
        if "<!-- STATS_START -->" in content and "<!-- STATS_END -->" in content:
            content = re.sub(
                r"<!-- STATS_START -->.*?<!-- STATS_END -->",
                stats_block,
                content,
                flags=re.DOTALL,
            )
        elif "## Özetlenen Makaleler" in content:
            content = content.replace(
                "## Özetlenen Makaleler",
                f"## Özetlenen Makaleler\n\n{stats_block}",
                1,
            )

    ROOT_README_PATH.write_text(content, encoding="utf-8")


def main(now_utc: datetime | None = None) -> None:
    now = now_utc or datetime.now(timezone.utc)
    today_str = now.strftime("%Y-%m-%d")
    month_str = now.strftime("%Y-%m")
    force_run = os.getenv("FORCE_RUN", "").strip().lower() in {"1", "true", "yes"}

    archive: list[dict] = (
        json.loads(ARCHIVE_PATH.read_text(encoding="utf-8")) if ARCHIVE_PATH.exists() else []
    )
    daily_target = get_daily_target(today_str)
    done_today = sum(1 for item in archive if item.get("digested_at") == today_str)

    if not force_run:
        if done_today >= daily_target:
            print(f"Bugunku hedef ({done_today}/{daily_target}) zaten tamamlandi. Atlaniyor.", flush=True)
            set_github_output("has_new_digest", "false")
            return

        if not should_run_in_slot(today_str, now.hour, done_today, daily_target):
            print(
                f"Dogal dagilim geregi bu saat ({now.hour:02d}:00 UTC) atlandi "
                f"(bugun {done_today}/{daily_target}).",
                flush=True,
            )
            set_github_output("has_new_digest", "false")
            return

        jitter_max = int(os.getenv("JITTER_MAX_SECONDS", str(JITTER_MAX_SECONDS)))
        if jitter_max > 0:
            delay = random.randint(0, jitter_max)
            print(f"Dogal zamanlama icin {delay} sn bekleniyor...", flush=True)
            time.sleep(delay)

    print(
        f"Gunluk ilerleme: {done_today}/{daily_target} (Tarih: {today_str}, Modeller: {' -> '.join(get_model_chain())})",
        flush=True,
    )

    papers = fetch_recent_arxiv_papers()
    archived_ids = {item["arxiv_id"] for item in archive if "arxiv_id" in item}
    paper = select_next_paper(papers, archived_ids)
    if not paper:
        print("ArXiv sorgusunda yeni (ozetlenmemis) makale bulunamadi.", flush=True)
        set_github_output("has_new_digest", "false")
        return

    print(f"Secilen makale: [{paper['arxiv_id']}] {paper['title']}", flush=True)

    system_prompt = (
        "Sen kidemli bir Yapay Zeka Arastirma Muhendisisin (AI Research Engineer). "
        "Verilen ArXiv makalesinin basligini ve ozetini analiz edip Turkce, somut, "
        "pazarlama jargonu olmadan teknik derinligi yuksek bir Markdown ozet yaz.\n"
        "KESIN KURALLAR:\n"
        "1. Yaniti SADECE saf Markdown olarak ver (JSON kullanma, cevabi ```markdown bloguna sarma).\n"
        "2. Sadece verilen abstract ve basliktaki bilgilere dayan; uydurma metrik/yuzde yazma.\n"
        "3. Asagidaki 5 basligi mutlaka icer:\n"
        "   - ## 1. Tek Paragrafta Ozet (TL;DR)\n"
        "   - ## 2. Cozulen Problem ve Temel Yenilik\n"
        "   - ## 3. Teknik Yontem ve Mimari\n"
        "   - ## 4. Bulgular ve Kisitlar\n"
        "   - ## 5. Uretimde (Production) ve Mulakatta Ne Ise Yarar?\n"
    )

    user_prompt = (
        f"ArXiv ID: {paper['arxiv_id']}\n"
        f"Baslik: {paper['title']}\n"
        f"Kategoriler: {', '.join(paper['categories'])}\n"
        f"Yayin Tarihi: {paper['published']}\n\n"
        f"Abstract:\n{paper['summary']}\n\n"
        "Bu makale icin 5 bolumlu Turkce teknik ozetini yaz."
    )

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]

    valid_body = None
    last_errors: list[str] = []

    for attempt in range(1, MAX_ATTEMPTS + 1):
        print(f"--- Deneme {attempt}/{MAX_ATTEMPTS} ---", flush=True)
        try:
            raw_md = call_gemini_text(messages, temperature=0.25)
        except QuotaExhaustedError as exc:
            print(f"Kota sinirina ulasildi, temiz cikiliyor: {exc}", flush=True)
            set_github_output("has_new_digest", "false")
            return

        cleaned = clean_markdown_output(raw_md)
        errors = validate_digest_markdown(cleaned)
        if not errors:
            valid_body = cleaned
            print(f"Basarili! Makale ozeti {attempt}. denemede kalite kapisindan gecti.", flush=True)
            break

        last_errors = errors
        print(f"Deneme {attempt} dogrulama hatalari: {errors}", flush=True)
        messages.append({"role": "assistant", "content": cleaned})
        messages.append(
            {
                "role": "user",
                "content": (
                    "Ozet asagidaki eksikler nedeniyle kalite kapisindan gecemedi:\n- "
                    + "\n- ".join(errors)
                    + "\n\nLutfen bu eksikleri gidererek 5 bolumlu tam Markdown ozetini tekrar ver."
                ),
            }
        )

    if not valid_body:
        raise RuntimeError(f"{MAX_ATTEMPTS} denemede gecerli ozet uretilemedi: {last_errors}")

    safe_id = re.sub(r"[^a-zA-Z0-9._-]+", "_", paper["arxiv_id"])
    rel_path = f"digests/{month_str}/{today_str}_{safe_id}.md"
    out_file = Path(rel_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(build_final_markdown(paper, valid_body, today_str), encoding="utf-8")

    entry = {
        "arxiv_id": paper["arxiv_id"],
        "title": paper["title"],
        "published": paper["published"],
        "digested_at": today_str,
        "categories": paper["categories"],
        "abs_url": paper["abs_url"],
        "file_path": rel_path,
    }
    archive.append(entry)
    ARCHIVE_PATH.write_text(json.dumps(archive, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    update_root_readme(entry, archive)

    set_github_output("has_new_digest", "true")
    set_github_output("arxiv_id", paper["arxiv_id"])
    set_github_output("paper_title", paper["title"])

    print(f"Makale ozeti hazir ({done_today + 1}/{daily_target}): {rel_path}", flush=True)


if __name__ == "__main__":
    main()
