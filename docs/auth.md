# Authentication and Security

## X-API-Key Authentication
Protected endpoints (`POST /query` and `POST /ingest`) require an `X-API-Key` HTTP header verified in constant time using `secrets.compare_digest`.
The server fails closed with HTTP `401` if `DEV_DOCS_API_KEY` (or `API_KEY`) is unset, missing from the request, or does not match the configured secret.

## Prompt Injection Defense
Untrusted user queries are sanitized with `wrap_user_input` before being inserted into the LLM prompt.
HTML and XML angle brackets are escaped (`html.escape(..., quote=False)`) and enclosed in `<user_input>...</user_input>` tags to mitigate OWASP LLM01 prompt injection.

## Error Sanitization
Upstream Gemini SDK errors (invalid credentials, rate limits, or network timeouts) are caught and mapped to sanitized HTTP `502`, `429`, or `503` JSON responses so internal stack traces and secrets are never exposed.
