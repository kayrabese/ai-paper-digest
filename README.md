# AI Paper Digest (ArXiv → Türkçe Mühendislik Özeti)

Her gün ücretsiz **ArXiv API** üzerinden `cs.AI`, `cs.CL` ve `cs.LG` kategorilerindeki en güncel yapay zeka / LLM makalelerini tarayan, daha önce özetlenmemiş yüksek etkili makaleleri seçip **Türkçe mühendislik ve üretim odaklı teknik özetlere** dönüştüren otonom arşiv.

## Nasıl Çalışır?

1. **GitHub Actions** TR saatiyle `10:00–23:00` arasında saatlik kontrol yapar; script her gün **2–4 arasında değişken bir hedef** seçerek özetleri gün içine doğal olarak yayar.
2. `scripts/generate_digest.py`, **ArXiv Atom API**'den güncel AI/LLM makalelerini çeker, `archive.json` ile karşılaştırarak daha önce işlenmemiş ve yüksek etkili (LLM, Agent, RAG, Reasoning, Inference vb.) bir makale seçer.
3. Gemini API üzerinden 5 bölümlü Türkçe mühendislik özeti üretir:
   - Tek Paragrafta Özet (TL;DR)
   - Çözülen Problem ve Temel Yenilik
   - Teknik Yöntem ve Mimari
   - Bulgular ve Kısıtlar
   - Üretimde (Production) ve Mülakatta Ne İşe Yarar?
4. Üretilen doküman otomatik kalite kapısından (`validate_digest_markdown`) ve `pytest` testlerinden geçer; `digests/YYYY-MM/` altına kaydedilip `README.md` güncellenir ve `main` dalına pushlanır.

## Kurulum (GitHub Secrets)

Repo ayarlarından **Settings → Secrets and variables → Actions** altına ekle:

| Secret Adı | Zorunlu mu? | Açıklama |
| --- | --- | --- |
| `GEMINI_API_KEY` | Evet | Google AI Studio Gemini API anahtarı |
| `COMMIT_EMAIL` | Önerilen | GitHub hesabına bağlı e-posta (contribution grafiğinde görünmesi için) |
| `COMMIT_NAME` | Opsiyonel | Commit yazarı adı (varsayılan: GitHub kullanıcı adın) |

## Özetlenen Makaleler

<!-- STATS_START -->
> **Arşiv İstatistikleri:** Toplam **9** makale özetlendi · **Öne Çıkan Kategoriler:** `cs.AI` (6), `cs.CL` (4), `cs.LG` (4), `cs.CV` (1)
<!-- STATS_END -->

<!-- DIGEST_LIST -->
- **[Sapience: A Hybrid Architecture for Long-Context Reasoning and Continual Learning](./digests/2027-01/2027-01-02_2612.51130.md)** (2027-01-02) `cs.LG` `cs.AI` — [ArXiv](https://arxiv.org/abs/2612.51130)
- **[Silent Influence: How Minimal Inter-Agent Context Shapes LLM Behavior](./digests/2027-01/2027-01-01_2612.51184.md)** (2027-01-01) `cs.AI` `cs.CL` — [ArXiv](https://arxiv.org/abs/2612.51184)
- **[In-context calibration enables universal motor decoding across individuals, tasks and species](./digests/2026-12/2026-12-31_2612.49156.md)** (2026-12-31) `q-bio.NC` `cs.LG` — [ArXiv](https://arxiv.org/abs/2612.49156)
- **[Meta-Rubrics: Learning to Discover Rubrics at Deployment for Efficient Task Adaptation](./digests/2026-12/2026-12-31_2612.49083.md)** (2026-12-31) `cs.LG` `cs.AI` — [ArXiv](https://arxiv.org/abs/2612.49083)
- **[Grounding Video Understanding in 4D Motion Evidence](./digests/2026-12/2026-12-30_2612.47136.md)** (2026-12-30) `cs.CV` `cs.AI` — [ArXiv](https://arxiv.org/abs/2612.47136)
- **[Bifocal: Decoupled Near-Private and Far-Shared KV Drafting for Long-Context Speculative Decoding](./digests/2026-12/2026-12-30_2612.47059.md)** (2026-12-30) `cs.CL` — [ArXiv](https://arxiv.org/abs/2612.47059)
- **[Memory Is Not Enough: Multi-Axis Utilization of Long-Term Memory in LLMs](./digests/2026-12/2026-12-29_2612.45291.md)** (2026-12-29) `cs.CL` — [ArXiv](https://arxiv.org/abs/2612.45291)
- **[Looped Weight-Space Programming: LLM-Written Transformers for Long Algorithmic Reasoning](./digests/2026-12/2026-12-28_2612.41432.md)** (2026-12-28) `cs.LG` `cs.AI` — [ArXiv](https://arxiv.org/abs/2612.41432)
- **[CADFlow: Evaluating Multimodal Agents on Productivity Tasks via Professional CAD Workflows](./digests/2026-12/2026-12-27_2612.41332.md)** (2026-12-27) `cs.CL` `cs.AI` — [ArXiv](https://arxiv.org/abs/2612.41332)
