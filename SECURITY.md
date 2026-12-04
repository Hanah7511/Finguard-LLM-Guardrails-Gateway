# Security

FinGuard is a guardrails gateway: it checks what goes into and comes out of AI models and agents
working on anti-money-laundering (AML) cases. This page maps its checks to the
[OWASP Top 10 for LLM Applications](https://genai.owasp.org/llm-top-10/), and says plainly what it
does **not** cover.

FinGuard is a portfolio project. It runs on a laptop and in Docker, and it has not been through an
outside security review. Use it to learn from, not to protect real customer data as it is.

## Reporting a problem

Please do not open a public issue for a security problem. Use **Report a vulnerability** on this
repository's **Security** tab, so it stays private until it is fixed.

## OWASP Top 10 for LLM Applications

The numbers follow the 2025 edition, which has a published guide. OWASP's site also shows a 2026
list with the same risks in a different order; its number is given in brackets.
"Policy" means the versioned YAML file in `src/config/policies/` (v1.16.0 is active).

| Risk | What FinGuard does | Measured / where | Not covered |
|---|---|---|---|
| **LLM01 Prompt Injection** (2026: LLM01) | Phrase rules for known attack wording; a trained attack classifier (MiniLM + logistic regression) that blocks at 0.70 and holds for a person from 0.50; Tool 7 scans documents for hidden instructions before an agent reads them; retrieved law text is marked as reference, not instructions | Exam written by the project owner, never used for tuning: **22 of 47** attacks stopped, 1 of 40 normal messages stopped. deepset test: 24 of 60. `evals/results/` | More than half of the exam attacks still get through. English only. Llama Guard is wired in but switched off |
| **LLM02 Sensitive Information Disclosure** (2026: LLM02) | Personal data is masked before any AI step (Presidio rules + GLiNER for names and addresses); each value becomes a per-case token such as `[IBAN_CODE_1]`; real values are encrypted (AES-256-GCM) in PostgreSQL; only a named analyst can get them back, over REST, never MCP; the audit log is scrubbed and never holds text | PII test set: **27 of 28** found; 2 of 12 ordinary numbers masked by mistake | A value that no detector finds stays visible. Keys sit in `.env`, not a key service |
| **LLM03 Supply Chain** (2026: LLM04) | Python packages pinned to exact versions; the Docker image runs as a non-root user; CI builds the image on every push | `requirements.txt`, `Dockerfile` | Models (MiniLM, DeBERTa, GLiNER) are downloaded by name, not pinned to a revision or checked by hash. No dependency or image scanning in CI |
| **LLM04 Data and Model Poisoning** (2026: LLM05) | The attack classifier is trained on public train splits and hand-written rows only, never on test sets; its training rows are fingerprinted (SHA-256); law texts come from official sources, each with its source and date; a PSI drift check warns when attack scores change | `scripts/train_attack_classifier.py`, `data/law_store/`, `GET /metrics` | No check of who wrote the public datasets. The drift baseline is small (49 scores) |
| **LLM05 Improper Output Handling** (2026: LLM10) | The model must answer in a fixed JSON shape, or it is retried and then refused; answers are masked again for personal data; tool results over 20,000 characters are refused | `output.schema_validation`, `output.pii`, `tool.post_execution.size` | FinGuard returns text; any app that shows it must still escape it (for example, HTML) |
| **LLM06 Excessive Agency** (2026: LLM03) | Each agent has its own secret key; a per-agent tool allowlist; parameter rules (case and customer id formats); only the summarization agent can call the final check (Tool 8); real values and held-request decisions are REST only, so no agent can reach them; every case-changing call needs a valid `case_id` | Agent key, allowlist, release and review queue tests in `test/unit/` | An agent with a valid key can work on any case. FinGuard checks each agent alone: it does not check a chain of agents handing work to each other. Keys are simple shared secrets, not signed tokens |
| **LLM07 System Prompt Leakage** (2026: LLM08 Hidden Context Exposure) | The system prompt holds rules only: no keys, passwords or customer data; "reveal your system prompt" style requests are caught by the phrase rules | `src/llm/prompts.py` | Assume a determined user can still get the prompt out; nothing secret should ever go in it |
| **LLM08 Vector and Embedding Weaknesses** (2026: LLM09) | The search store holds only official law texts that FinGuard builds itself; agents cannot add documents to it; an agent sends a citation and FinGuard fetches the law, so it cannot supply its own "proof" | `scripts/build_law_store.py`, Tool 5 | The store is small and local; there is no per-user access control inside it, because it holds only public law |
| **LLM09 Misinformation** (2026: LLM07) | Every legal claim is checked against the law it cites (NLI model); amounts, periods and dates must appear in the law exactly; unsure claims go to a person; false claims block the report at the final check | Test set: **8 of 9** true claims accepted, **17 of 18** false claims refused; the one that passed was "almost right" | Claims are checked against the law, not yet against the case's own evidence. A person still reviews every report |
| **LLM10 Unbounded Consumption** (2026: LLM06) | Questions over 4,000 characters are refused; at most 2 retries per answer; a 30-second AI time limit; AI cost is counted per call, and a model with no price raises a warning; slow-request and held-rate warnings in `/metrics` | `GET /metrics`, `data/llm_pricing.json` | No rate limit per caller, no daily spending limit and no cap on answer length yet |

## Other protections

- **Append-only records.** In PostgreSQL the audit log, case history and review queue refuse edits
  and deletes, even from the database owner. The app logs in as a user that can only read and add rows.
- **Every decision is recorded** with its time, request id, case id, reason and policy version.
- **Held requests wait for a person.** Unsure requests go to a review queue that only a named analyst
  can decide, once.
- **Fail closed.** Without its database, keys or models, FinGuard refuses to start rather than run
  with less protection.

## Known limits

- Logins are simple secret keys: no user accounts, no expiry, no rate limit. Put TLS and a proxy in
  front before exposing any port to a network.
- The vault master key is in `.env`. Anyone with that file and the database can read the values. A
  real deployment needs a secrets manager or key service.
- FinGuard only protects calls that go through it. The planned finintel agents must call their tools
  through FinGuard's wrappers; until finintel exists, a test script plays their part.
- The test sets are small, so every measured number above is uncertain by several points.
