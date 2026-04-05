# ALT Playbook 5SRS Mobile Web App v11

Bu sürümde yeni katmanlar:
- AI Brain: rule engine üstüne tarihsel maç hafızası + post-mortem patternleri ekler
- Automatic learning loop: her analiz otomatik kaydedilir; her post-mortem sonraki analizlerde hafıza olarak kullanılır
- Learning Center: hit rate, failure reason ve dağılım ekranı
- OpenAI Responses API entegrasyonu: `OPENAI_API_KEY` varsa AI karar motoru ChatGPT/OpenAI modeliyle çalışır; yoksa güvenli local fallback kullanılır

## Çalıştırma

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Secrets

`.streamlit/secrets.toml` örneği:

```toml
SUPABASE_URL = "https://YOUR_PROJECT.supabase.co"
SUPABASE_KEY = "YOUR_SUPABASE_KEY"
OPENAI_API_KEY = "YOUR_OPENAI_API_KEY"
OPENAI_MODEL = "gpt-5.4"
```

## Notlar
- Analiz butonuna bastığınız anda analiz otomatik kaydedilir.
- Post-mortem kaydı girildiğinde bu veri learning havuzuna düşer.
- Sonraki canlı analizlerde benzer geçmiş maçlar ve failure patternleri otomatik okunur.
