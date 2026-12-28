from datetime import datetime, timezone
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import MagicMock, patch
import urllib.error

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

import generate_digest as gd

SAMPLE_ARXIV_XML = """<?xml version="1.0" encoding="UTF-8"?>
<feed xmlns="http://www.w3.org/2005/Atom">
  <entry>
    <id>http://arxiv.org/abs/2612.00101v1</id>
    <published>2026-12-26T18:00:00Z</published>
    <title>Generic Matrix Bounds on Abstract Graphs</title>
    <summary>We study combinatorial graph matrices without neural networks.</summary>
    <author><name>Alice Researcher</name></author>
    <category term="cs.AI" />
  </entry>
  <entry>
    <id>http://arxiv.org/abs/2612.00202v2</id>
    <published>2026-12-27T09:00:00Z</published>
    <title>Hybrid RAG Agents with Adaptive Inference Quantization</title>
    <summary>We present an LLM agent framework combining hybrid retrieval and quantization for low-latency reasoning and evaluation.</summary>
    <author><name>Bob Engineer</name></author>
    <author><name>Carol Scientist</name></author>
    <category term="cs.CL" />
    <category term="cs.AI" />
  </entry>
</feed>
"""

VALID_DIGEST_MD = """## 1. Tek Paragrafta Özet (TL;DR)
Bu çalışma, hibrit arama (retrieval) ve uyarlanabilir niceleme (quantization) tekniklerini tek bir LLM ajan hattında birleştirerek düşük gecikmeli muhakeme (reasoning) sunmayı hedefler.

## 2. Çözülen Problem ve Temel Yenilik
Klasik RAG ajanlarında yüksek bellek tüketimi ve çok adımlı çıkarım gecikmesi üretim ortamında darboğaz oluşturur. Yazarlar, görev karmaşıklığına göre dinamik kuantizasyon uygulayan uyarlanabilir bir çıkarım katmanı önerir.

## 3. Teknik Yöntem ve Mimari
Mimari üç bileşenden oluşur: hibrit erişim motoru, sorgu karmaşıklık yönlendiricisi ve uyarlanabilir quantization ile çalışan LLM inference katmanı. Her adımda bağlam penceresi sıkıştırılarak gereksiz token yükü azaltılır.

## 4. Bulgular ve Kısıtlar
Özetlenen çerçeve özellikle çok adımlı değerlendirme (evaluation) görevlerinde gecikmeyi düşürmeyi hedefler; ancak özet düzeyinde sunulan bulgular farklı alanlardaki genelleme sınırlarının ayrıca test edilmesini gerektirir.

## 5. Üretimde (Production) ve Mülakatta Ne İşe Yarar?
Üretim RAG sistemlerinde p99 gecikmesini ve GPU maliyetini düşürmek için sorgu bazlı dinamik model/kuantizasyon yönlendirmesi güçlü bir mimari desendir. Mülakatlarda "LLM inference optimizasyonu + RAG ölçekleme" soruları için doğrudan örnek verilebilir.
"""


def make_http_response(body_str: str) -> MagicMock:
    resp = MagicMock()
    resp.read.return_value = body_str.encode("utf-8")
    resp.__enter__.return_value = resp
    resp.__exit__.return_value = False
    return resp


def make_gemini_response(content: str) -> MagicMock:
    return make_http_response(json.dumps({"choices": [{"message": {"content": content}}]}))


def make_http_error(code: int, message: str = "err") -> urllib.error.HTTPError:
    return urllib.error.HTTPError(
        url=gd.GEMINI_API_URL,
        code=code,
        msg=message,
        hdrs={},
        fp=io.BytesIO(message.encode("utf-8")),
    )


class TestAiPaperDigest(unittest.TestCase):
    def setUp(self) -> None:
        self._orig_cwd = os.getcwd()
        self.tmp = tempfile.TemporaryDirectory()
        self.tmp_path = Path(self.tmp.name)
        os.chdir(self.tmp_path)

        (self.tmp_path / "README.md").write_text(
            "# AI Paper Digest\n\n<!-- DIGEST_LIST -->\n*İlk otomatik ArXiv makale özeti bekleniyor...*\n",
            encoding="utf-8",
        )
        (self.tmp_path / "archive.json").write_text("[]\n", encoding="utf-8")

    def tearDown(self) -> None:
        os.chdir(self._orig_cwd)
        self.tmp.cleanup()

    def test_parse_arxiv_feed_and_prioritize_high_impact_paper(self) -> None:
        papers = gd.parse_arxiv_feed(SAMPLE_ARXIV_XML)
        self.assertEqual(len(papers), 2)
        self.assertEqual(papers[1]["arxiv_id"], "2612.00202")  # v2 suffix temizlenmis olmali

        chosen = gd.select_next_paper(papers, archived_ids=set())
        self.assertEqual(chosen["arxiv_id"], "2612.00202")

        # Ilk secilen arsivdeyse siradaki makaleyi secmeli
        second = gd.select_next_paper(papers, archived_ids={"2612.00202"})
        self.assertEqual(second["arxiv_id"], "2612.00101")

        # Hepsi arsivdeyse None donmeli
        self.assertIsNone(gd.select_next_paper(papers, archived_ids={"2612.00202", "2612.00101"}))

    def test_validate_digest_markdown_handles_turkish_and_ascii(self) -> None:
        self.assertEqual(gd.validate_digest_markdown(VALID_DIGEST_MD), [])
        ascii_md = (
            VALID_DIGEST_MD.replace("Özet", "Ozet")
            .replace("Yöntem", "Yontem")
            .replace("Üretimde", "Uretimde")
        )
        self.assertEqual(gd.validate_digest_markdown(ascii_md), [])
        self.assertGreater(len(gd.validate_digest_markdown("Cok kisa")), 0)

    def test_daily_pacing_always_hits_target_between_2_and_4(self) -> None:
        targets = [gd.get_daily_target(f"2026-12-{day:02d}", 2, 4) for day in range(1, 31)]
        self.assertTrue(all(2 <= t <= 4 for t in targets))
        self.assertEqual(set(targets), {2, 3, 4})

        for day in range(1, 15):
            date_str = f"2026-12-{day:02d}"
            target = gd.get_daily_target(date_str, 2, 4)
            done = 0
            for hour in range(7, 21):
                if gd.should_run_in_slot(date_str, hour, done, target, window_end_hour=20):
                    done += 1
            self.assertEqual(done, target)

    def test_end_to_end_with_self_healing_and_deduplication(self) -> None:
        gh_out = self.tmp_path / "github_output.txt"

        with (
            patch.dict(
                os.environ,
                {
                    "GEMINI_API_KEY": "test-key",
                    "GITHUB_OUTPUT": str(gh_out),
                    "FORCE_RUN": "true",
                    "JITTER_MAX_SECONDS": "0",
                },
            ),
            patch("urllib.request.urlopen") as mock_open,
        ):
            mock_open.side_effect = [
                make_http_response(SAMPLE_ARXIV_XML),         # ArXiv fetch
                make_gemini_response("## Eksik Ozet\nKisa."), # Deneme 1 -> reddedilir
                make_gemini_response(VALID_DIGEST_MD),        # Deneme 2 -> gecer
            ]
            gd.main(now_utc=datetime(2026, 12, 27, 14, 0, tzinfo=timezone.utc))

        archive = json.loads((self.tmp_path / "archive.json").read_text(encoding="utf-8"))
        self.assertEqual(len(archive), 1)
        self.assertEqual(archive[0]["arxiv_id"], "2612.00202")
        self.assertEqual(archive[0]["digested_at"], "2026-12-27")

        digest_file = self.tmp_path / archive[0]["file_path"]
        self.assertTrue(digest_file.exists())
        digest_text = digest_file.read_text(encoding="utf-8")
        self.assertIn("https://arxiv.org/abs/2612.00202", digest_text)
        self.assertIn("https://arxiv.org/pdf/2612.00202.pdf", digest_text)

        readme = (self.tmp_path / "README.md").read_text(encoding="utf-8")
        self.assertNotIn("İlk otomatik ArXiv makale özeti bekleniyor", readme)
        self.assertIn("Hybrid RAG Agents", readme)
        self.assertIn("has_new_digest=true", gh_out.read_text(encoding="utf-8"))

    def test_build_stats_summary_and_readme_update(self) -> None:
        archive = [
            {"arxiv_id": "1", "categories": ["cs.AI", "cs.CL"]},
            {"arxiv_id": "2", "categories": ["cs.AI", "cs.LG"]},
        ]
        summary = gd.build_stats_summary(archive)
        self.assertIn("Toplam **2** makale", summary)
        self.assertIn("`cs.AI` (2)", summary)

        (self.tmp_path / "README.md").write_text(
            "# AI Paper Digest\n\n## Özetlenen Makaleler\n\n<!-- DIGEST_LIST -->\n",
            encoding="utf-8",
        )
        entry = {
            "title": "Test Paper",
            "file_path": "digests/2026-12/test.md",
            "digested_at": "2026-12-28",
            "categories": ["cs.AI"],
            "abs_url": "https://arxiv.org/abs/1",
        }
        gd.update_root_readme(entry, archive)
        updated = (self.tmp_path / "README.md").read_text(encoding="utf-8")
        self.assertIn("<!-- STATS_START -->", updated)
        self.assertIn("Toplam **2** makale", updated)

    def test_quota_exhausted_exits_cleanly(self) -> None:
        gh_out = self.tmp_path / "github_output.txt"
        with (
            patch.dict(
                os.environ,
                {
                    "GEMINI_API_KEY": "test-key",
                    "GITHUB_OUTPUT": str(gh_out),
                    "FORCE_RUN": "true",
                    "JITTER_MAX_SECONDS": "0",
                },
            ),
            patch("urllib.request.urlopen") as mock_open,
            patch("time.sleep"),
        ):
            mock_open.side_effect = [
                make_http_response(SAMPLE_ARXIV_XML),
                make_http_error(429, "QUOTA"),
                make_http_error(429, "QUOTA"),
                make_http_error(429, "QUOTA"),
                make_http_error(429, "QUOTA"),
                make_http_error(429, "QUOTA"),
                make_http_error(429, "QUOTA"),
            ]
            gd.main(now_utc=datetime(2026, 12, 27, 14, 0, tzinfo=timezone.utc))

        self.assertIn("has_new_digest=false", gh_out.read_text(encoding="utf-8"))
        self.assertEqual(json.loads((self.tmp_path / "archive.json").read_text(encoding="utf-8")), [])

    def test_project_files_and_existing_digests_valid(self) -> None:
        workflow = (PROJECT_ROOT / ".github" / "workflows" / "daily_digest.yml").read_text(encoding="utf-8")
        self.assertIn('cron: "0 7-20 * * *"', workflow)
        self.assertIn("has_new_digest == 'true'", workflow)

        digests_root = PROJECT_ROOT / "digests"
        if digests_root.exists():
            for md_file in digests_root.rglob("*.md"):
                errors = gd.validate_digest_markdown(md_file.read_text(encoding="utf-8"))
                self.assertEqual(errors, [], f"{md_file} dogrulama hatasi: {errors}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
