
# Deploy guide

## GitHub
Push the whole project to a GitHub repository.

## Supabase
Create a project, open SQL Editor, and run `supabase_schema.sql`.

## Streamlit Community Cloud
Create an app from your repository and use `app.py` as the entrypoint.
Paste your secrets from `.streamlit/secrets.example.toml` into the app secrets page.

## Notes
- If Supabase secrets are missing, the app still runs with SQLite fallback.
- If no vision API key is configured, the app still runs with deterministic OCR fallback.
