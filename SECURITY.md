# Security Policy

## Reporting a vulnerability

Please report security issues **privately**, not in a public issue.

- Use GitHub's **private vulnerability reporting**: open the repository's
  **Security** tab and choose **Report a vulnerability** (GitHub Security
  Advisories). This keeps the report confidential until a fix is available.
- Include steps to reproduce, the impact, and any relevant configuration
  (`PROVIDER`, model, OS). A minimal proof of concept helps.

Please do **not** attach real, sensitive documents to a report. If a document is
needed to reproduce, use a redacted or synthetic sample.

There is no formal SLA (this is an open-source side project), but reports are
taken seriously and addressed as quickly as is reasonable.

## Scope and notes

This is a **local-first, bring-your-own-key** tool. A few things are the
operator's responsibility rather than bugs:

- **API keys** live only in `.env` (git-ignored). Never commit a real key. If a
  key is ever exposed, rotate it with your provider.
- **Cloud provider data flow.** With `PROVIDER=cloud`, questions and retrieved
  document chunks are sent to the configured provider (e.g. OpenAI). Use the
  local provider (planned) if data must not leave the machine.
- **Untrusted documents.** Retrieved document content is treated as untrusted and
  isolated from the system instructions (prompt-injection defense). Report any
  case where document content can override the grounding rules.
