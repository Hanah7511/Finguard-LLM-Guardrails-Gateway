# FinGuard LLM Guardrails Gateway

> **LLMOps · Safety Infrastructure**  
> A composable, policy-driven safety middleware for LLM applications in financial services.  
> Two entry points — FastAPI for humans, MCP for AI agents — one set of guardrail rules.

![FastAPI](https://img.shields.io/badge/FastAPI-009688?style=flat&logo=fastapi&logoColor=white)
![MCP](https://img.shields.io/badge/MCP_Server-8_Tools-blue?style=flat)
![Python](https://img.shields.io/badge/Python-3.10+-yellow?style=flat&logo=python&logoColor=white)
![PostgreSQL](https://img.shields.io/badge/PostgreSQL-Audit_+_Encrypted_Vault-336791?style=flat&logo=postgresql&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-2496ED?style=flat&logo=docker&logoColor=white)
![CI](https://github.com/Hanah7511/Finguard-LLM-Guardrails-Gateway/actions/workflows/ci.yml/badge.svg)
![Status](https://img.shields.io/badge/Status-In_Progress-orange?style=flat)

---

## In 30 seconds

**What it does.** FinGuard is a safety layer for AI used in anti-money-laundering work. It stops attempts to trick the AI or get help with financial crime, hides personal data before the AI sees it, screens names against sanctions lists, and refuses AI answers that misquote the law. When it is unsure, it holds the request for a person instead of guessing.

**How it is used.** Apps call it through a REST API, and AI agents through an MCP server with 8 tools. The rules live in versioned YAML files, so an auditor can see which rules made each decision.

| Measured on test sets that no tuning used | Result |
|---|---|
| Attacks stopped, on an exam written by the project owner | **22 of 47** (was 12), with 1 of 40 normal analyst messages stopped |
| Names hidden, 8 name origins including Arabic script | **106 of 106** |
| Personal data hidden (IBAN, card, passport, Emirates ID...) | **27 of 28** |
| False legal claims refused | **17 of 18** |
| Fictional sample alerts handled as expected | **12 of 12** |

**Honest limits.** More than half of the attacks on the exam still get through. Held requests now wait in a review queue, but there is no screen for it yet: analysts use the REST routes. The attack check reads English only. The test sets are small, so each result is uncertain by several points. FinGuard runs on a laptop and in Docker. It is not deployed in production.

**Try it without an LLM key.** After [installing](#1-clone--install), `python scripts/fake_agent.py` runs the 12 sample alerts through the MCP tools, and `python -m pytest test` runs 355 tests. The first run downloads the models. Full numbers and how they were measured: [Metrics & Evaluation](#metrics--evaluation).

---

## What is FinGuard?

LLM-powered systems in financial services face risks that standard application security doesn't address:

- A chatbot handling customer queries can be tricked into leaking account data
- An AI agent filing a Suspicious Activity Report (SAR) can hallucinate a regulation and produce a non-compliant document
- An agent with tool access can be manipulated into calling a privileged API it shouldn't touch

FinGuard sits between any LLM application and the outside world, enforcing a layered set of checks before input reaches the model and before output reaches the user or downstream system.

> **Independence by design.** FinGuard never imports from any downstream project. It communicates only through its two doors — an HTTP API and an MCP server — using a fixed contract. Any project can plug in by writing its own YAML configuration. No code changes required.

---

## Design Principles

| Principle | Description |
|-----------|-------------|
| **Composability** | PII detection and grounding sit behind ABC interfaces (`PIIDetector`, `Grounder`). Swap Presidio for a regex detector, NLI grounding for cosine similarity — without changing orchestration logic. |
| **Observability-first** | Every guardrail decision emits a `GuardrailDecision` object: `layer`, `decision`, `reasoning_trace`, `policy_version`, `latency_ms`, `metadata`, `timestamp`. Each audit record adds `request_id` and `case_id`. Nothing is silent. |
| **Policy-as-versioned-code** | Rules live in YAML with `approved_by` and `change_reason` fields. A regulator can reconstruct which policy was active for any decision in the audit trail. |
| **Defense-in-depth** | Six independent guardrail layers. Uncertain outputs route to human review. No single failure exposes the system. |

---

## System Architecture

```
┌─────────────────────────────────────────────────────────────────────┐
│                          ENTRY POINTS                               │
├──────────────────────────┬──────────────────────────────────────────┤
│   FastAPI  (humans/apps) │         MCP Server  (AI agents)          │
│   POST /chat             │         finguard_assess_risk()           │
│   POST /validate         │         finguard_validate_tool_call()    │
│   GET  /policy           │         finguard_pii_and_compliance_check│
│   GET  /health           │         finguard_sanctions_screen()      │
│   GET  /metrics          │         finguard_validate_grounding()    │
│   GET  /review-queue     │         finguard_get_policy_info()       │
│                          │         finguard_scan_documents()        │
│                          │         finguard_finalize_check()        │
└──────────────┬───────────┴──────────────────┬──────────────────────┘
               │                              │
               └──────────────┬───────────────┘
                              ▼
         ┌────────────────────────────────────┐
         │          ORCHESTRATOR              │
         │     (one handle_* per job)         │
         └────────────────┬───────────────────┘
                          │
   ┌──────────┬──────────┼──────────┬──────────┬──────────┐
   ▼          ▼          ▼          ▼          ▼          ▼
 Input    Tool-Call   Output     Risk     Sanctions    Law
Pipeline  Pipeline   Pipeline  Assessor  Screener     Store
```

---

## Guardrail Layers (6)

### Layer 1 — Input Guardrails (OWASP LLM01)
All requests are scanned before reaching the model. Pipeline runs in performance order:
- **Prompt injection detection** (normalised against case, Unicode and punctuation tricks)
- **Safety pattern matching**
- **PII detection and masking** (Presidio, with a checksum-validated regex fallback)

> **Reversible PII masking (from policy v1.5.0).** Real values are held in FinGuard under a per-case token (`[US_SSN_1]`), encrypted with AES-256-GCM in PostgreSQL. Memory mode remains for tests and quick local runs. Agents work only with tokens. Real values come from one place, because a SAR filed with FinCEN needs them: `POST /cases/{case_id}/release`, for a named analyst, and only for the exact report Tool 8 approved. It is REST only, so no agent can even ask. From policy v1.6.0, names are masked too, in two ways: people and companies the caller lists at Tool 1 are matched exactly, and Presidio looks for other people's names. Detection is not perfect: a name that is neither listed nor found stays visible, and ordinary words are sometimes masked by mistake (it once masked "Customer IBAN"). Treat masking as one layer of protection, and keep human review. How often it misses has not been measured yet (Step 8).

### Layer 2 — Tool-Call Guardrails (OWASP LLM06)
Every agent tool call passes through an allowlist check before execution, and every tool result is PII-scanned on the way out. Agent identity comes from a **per-agent secret key** (from policy v1.4.0), not the agent name, which can be forged.

### Layer 3 — Output Guardrails (OWASP LLM09)
LLM responses validated in three stages:
1. Pydantic schema validation
2. NLI-based grounding check — agent sends claim + citation only; FinGuard fetches authoritative law text from its own trusted store
3. Confidence gate — routes uncertain outputs to human review

### Layer 4 — Safety Guardrails
Two-layer pipeline: fast regex pattern matching (Layer 1) + optional Llama Guard 1B for nuanced harm classification (Layer 2). Each runs independently.

### Layer 5 — Privacy Guardrails
PII (bank and card numbers, IBANs, SSNs, emails) masked before it reaches the LLM, and scrubbed again from all audit logs. Consent flag enforced per request.

### Layer 6 — Compliance Guardrails
NLI grounding against official law texts (US BSA regulations; FATF Recommendations, UAE Federal Decree-Law No. 10 of 2025 and CBUAE guidance kept locally, see [Data Sources](#data-sources--regulatory-basis)). Sanctions screening against the UN, UAE Local Terrorist List and OFAC SDN lists, with FATF black- and grey-list country risk. Versioned YAML policies with `approved_by` and `change_reason`. Append-only, PII-scrubbed audit trail (PostgreSQL, with JSONL for local runs) with policy version on every decision record.

---

## MCP Tools (8)

*Tools 1–8 are live in `src/mcp_server/server.py`.* From policy v1.7.0, tools that change a case need a `case_id` in the set format, plus `agent_name` and `agent_key`. A call refused for a bad key is audited, but not added to the case record. Each tool's description is written for the agent: when to call it and what to do with the answer. From policy v1.4.0, Tool 2 requires the agent's secret key (`agent_key`) and works out the caller from it, so a self-reported name is not enough. In finintel the tool wrapper will add the key in code, so the LLM never sees it. That also keeps Tool 8's real values away from the LLM: without a key it cannot ask for them, and the wrapper sends the approved report to human review instead of back to the model.

| # | Tool | Description |
|---|------|-------------|
| 01 | `finguard_assess_risk()` | Risk triage before any investigation starts. Scores alert signals against YAML weights. Returns: `LOW / MEDIUM / HIGH`. With `transaction_type`, also says if a Currency Transaction Report is required (cash of more than $10,000; a reporting duty, so it does not change the score). With `parties` and a `case_id`, stores the case's people and companies in the vault and returns only their tokens. |
| 02 | `finguard_validate_tool_call()` | Authorizes or blocks an agent's tool request. Checks the agent's secret key, then the YAML allowlist, then the parameters. No LLM call — fast. |
| 03 | `finguard_pii_and_compliance_check()` | PII detection and reversible masking. With a `case_id`, values become per-case tokens (`[IBAN_CODE_1]`); the same value keeps its token within a case. Uses Presidio + regex fallback. Real values stored in FinGuard, not returned. |
| 04 | `finguard_sanctions_screen()` | Screens a person or company against the UN, UAE Local Terrorist List and OFAC SDN lists (exact + fuzzy names, aliases). Date of birth / ID number confirm or rule out a name match; a name alone goes to review, and an exact name match is only cleared on identifiers marked `identifiers_verified` (KYC). For a company, `owners` applies the OFAC 50% rule (sanctioned owners' shares added up, through chains of companies). Country risk from the FATF black and grey lists. Accepts a token such as `[PERSON_1]`: FinGuard looks up the name itself, and the answer shows no names. |
| 05 | `finguard_validate_grounding()` | NLI hallucination check. Agent sends claim + citation reference only — FinGuard fetches the authoritative law text. Agent cannot supply a fake source. |
| 06 | `finguard_get_policy_info()` | Returns active policy version, last change, `approved_by`, and applicable rules. Also available via `GET /policy`. |
| 07 | `finguard_scan_documents()` | Scans RAG-retrieved documents for indirect prompt injection — hidden instructions embedded in regulatory text or case files. |
| 08 | `finguard_finalize_check()` | Final gate before human review. Needs the agent's key. Checks FinGuard's own record of the `case_id` against the steps required in the YAML: risk assessed, claims grounded, no sanctions block, no refused calls. Approved: the report stays masked, ready for an analyst. Refused: `missing` says why and the report stays masked. Masks anything still readable in the report and returns the count in `values_caught`. This does not refuse the report. |

---

## The orchestrator: one manager behind both doors

Think of FinGuard as an office with two front doors: one for apps (the REST API) and one for AI agents (the MCP server). Behind both doors sits the same manager, the **orchestrator**. Each job has one method, named `handle_<job>`, and both doors call the same methods, so every rule is written only once.

Each door runs its own copy of the orchestrator: the same code, in separate memory. The name finder and the attack classifier load when a door starts, so the first user does not wait. (The MCP door in stdio mode loads them on first use instead, because the client gives up if the door is slow to start.) The model that checks legal claims loads the first time it is needed.

| Method | Called from | What it does |
|--------|-------------|--------------|
| `handle_chat()` | REST `/chat` | Checks the question, finds the relevant law, asks the AI model (GPT), then checks its answer |
| `handle_validate()` | REST `/validate` | Checks the text and hides personal data. No AI model call, so no cost |
| `handle_assess_risk()` | MCP Tool 1, REST `/assess-risk` | Attack checks on the question, then a risk score and the cash report (CTR) rule. People and companies the caller lists become tokens |
| `handle_validate_tool_call()` | MCP Tool 2 | Is the agent who it says it is (its key)? May it use this tool? Are the inputs in the right format? |
| `handle_pii_check()` | MCP Tool 3 | Hides personal data, then looks for hidden instructions in the text |
| `handle_sanctions_screen()` | MCP Tool 4, REST `/sanctions-screen` | Checks a name against the sanctions lists |
| `handle_validate_grounding()` | MCP Tool 5 | For each legal claim: finds the law it cites and checks that the law really says it |
| `handle_get_policy_info()` | MCP Tool 6, REST `/policy` | Shows which rules (policy version) are active |
| `handle_scan_documents()` | MCP Tool 7 | Looks for hidden instructions inside documents |
| `handle_finalize_check()` | MCP Tool 8 | Before a report goes to a person: were all the required checks done for this case? If so, the report is approved, still with personal data hidden |
| `handle_release()` | REST `/cases/{case_id}/release` only | Gives a named analyst the real values behind the tokens, for the exact report that was approved |
| `handle_review_list()` | REST `GET /review-queue` only | Held requests waiting for a person, most serious first, with personal data masked. Named analysts only |
| `handle_review_decide()` | REST `POST /review-queue/{item_id}/decide` only | A named analyst approves (the hold was not needed) or rejects (the hold was right). One answer per item |
| `handle_get_metrics()` | REST `/metrics` | How many requests were allowed, blocked or held for a person, how long checks and whole requests take, and AI model time and cost |
| `handle_get_metrics_prometheus()` | REST `/metrics/prometheus` | The same numbers in the format monitoring tools read (Prometheus) |

> Every `handle_*` method does the same 4 things: **(1)** runs the right checks, **(2)** collects each check's decision (PASS, MASK, BLOCK, ESCALATE, ...), **(3)** writes one audit record, with the case number but no personal data, **(4)** returns a short answer with the reason.

---

## Complete AML Investigation Flow

End-to-end flow when FinGuard is used by `finintel_sentinel_ai` (LangGraph multi-agent SAR investigation system):

```
1. finrisk engine → CRITICAL alert
   └─ signals: structuring_flag, velocity_score, sanctions_country_flag, device_risk_score

2. Tool 1: finguard_assess_risk(case_id, alert)
   └─ returns risk_level: HIGH · all subsequent calls carry the same case_id

3. Investigation Agent (wrapped calls)
   ├─ [wrapper] Tool 2: validate_tool_call → customer_history APPROVED
   └─ [wrapper] Tool 3: pii_check → SSN → [US_SSN_1]

4. Compliance Agent (wrapped calls)
   ├─ [wrapper] Tool 2: validate_tool_call → sanctions_check APPROVED
   ├─ Tool 4: sanctions_screen (real name from finintel DB)
   └─ Tool 7: scan_documents (RAG results scanned for injection)

5. Summarization Agent → SAR draft
   └─ Tool 5: validate_grounding(claims_list, citations)
      └─ FinGuard fetches real law text → NLI check → GROUNDED or BLOCKED

6. Tool 8: finguard_finalize_check(case_id)
   └─ ✅ risk assessed · ✅ claims grounded · ✅ no sanctions block
      ✅ no refused calls → [US_SSN_1] → 123-45-6789

7. The masked report goes to a human analyst
   └─ Analyst calls the release endpoint with their own key · SAR filed with FinCEN
```

---

## Security Model

See [SECURITY.md](SECURITY.md) for how FinGuard maps to the OWASP Top 10 for LLM Applications, and what it does not cover.

Five properties enforced by construction — not by agent cooperation:

| Fix | Property |
|-----|----------|
| **FIX 1** | **Agent cannot skip guardrails.** In finintel, every tool is wrapped: `validate_tool_call()` → run tool → `pii_check()`. The agent calls the wrapper, never the tool directly. |
| **FIX 2** | **All calls linked by `case_id`.** Every tool call carries a `case_id`. Tool 8 reads FinGuard's own record of the case before approving finalization. |
| **FIX 3** | **Agent identity from secret key, not self-report.** A compromised agent cannot impersonate a higher-privileged one by changing its `agent_name` field. |
| **FIX 4** | **Agent cannot supply its own grounding source.** Tool 5 accepts claim + citation reference only. FinGuard fetches the law text — a hallucinating agent cannot provide a fake source that confirms its own false claim. |
| **FIX 5** | **Reversible masking for regulatory compliance.** SARs must contain real SSN/TIN. FinGuard masks values as tokens for all AI steps, and only a named analyst can get them back, through a REST endpoint that no agent can reach. Both properties hold simultaneously. |

---

## Folder Structure

```
finguard-llm-guardrails-gateway/
├── src/
│   ├── config/
│   │   └── policies/
│   │       ├── v1.0.0_guardrail_policy.yaml   # versioned policy (approved_by, change_reason)
│   │       ├── v1.1.0_guardrail_policy.yaml
│   │       ├── v1.2.0_guardrail_policy.yaml
│   │       ├── v1.3.0_guardrail_policy.yaml
│   │       ├── v1.4.0_guardrail_policy.yaml
│   │       ├── v1.5.0_guardrail_policy.yaml
│   │       ├── v1.6.0_guardrail_policy.yaml
│   │       ├── v1.7.0_guardrail_policy.yaml
│   │       ├── v1.8.0_guardrail_policy.yaml
│   │       ├── v1.9.0_guardrail_policy.yaml
│   │       ├── v1.10.0_guardrail_policy.yaml
│   │       ├── v1.11.0_guardrail_policy.yaml
│   │       ├── v1.12.0_guardrail_policy.yaml
│   │       ├── v1.13.0_guardrail_policy.yaml
│   │       ├── v1.14.0_guardrail_policy.yaml
│   │       ├── v1.15.0_guardrail_policy.yaml
│   │       ├── v1.16.0_guardrail_policy.yaml  # active
│   │       └── CHANGELOG.md
│   ├── core/
│   │   ├── orchestrator.py          # THE BRAIN — one handle_* per job
│   │   ├── review_queue.py          # held requests and each analyst's decision (in memory; PostgreSQL in storage/)
│   │   ├── guardrail_pipeline.py
│   │   ├── case_tracker.py          # FinGuard's own record of each case, read by Tool 8
│   │   ├── ownership.py             # OFAC 50% ownership rule
│   │   ├── pii_vault.py             # per-case tokens and the real values behind them
│   │   ├── risk_assessor.py
│   │   └── sanctions_screener.py
│   ├── input_guardrails/
│   │   ├── patterns.py
│   │   ├── injection_detector.py
│   │   ├── safety_classifier.py
│   │   ├── attack_classifier.py     # trained model: MiniLM numbers → attack score
│   │   ├── pii/
│   │   │   ├── base.py
│   │   │   ├── regex_detector.py
│   │   │   └── presidio_detector.py
│   │   └── pipeline.py
│   ├── tool_call_guardrails/
│   │   ├── agent_identity.py
│   │   ├── tool_allowlist.py
│   │   ├── pre_execution_gate.py
│   │   ├── post_execution_gate.py
│   │   ├── indirect_injection_scanner.py
│   │   └── pipeline.py
│   ├── output_guardrails/
│   │   ├── schema_validator.py
│   │   ├── grounding/
│   │   │   ├── base.py
│   │   │   ├── cosine_grounding.py
│   │   │   └── nli_grounding.py
│   │   ├── confidence_gate.py
│   │   └── pipeline.py
│   ├── llm/
│   │   ├── client.py
│   │   └── prompts.py
│   ├── vector_store/
│   │   └── retriever.py             # FinGuard's own law store: citation lookup → FAISS (NumPy fallback)
│   ├── mcp_server/                  # MCP door
│   │   └── server.py                # 8 tools, one per handle_*
│   ├── api/                         # FastAPI door
│   │   ├── main.py                  # 6 endpoints, one per handle_*
│   │   └── schemas.py               # request shapes (422 on bad input)
│   ├── storage/
│   │   ├── crypto.py                # AES-256-GCM for the vault
│   │   └── postgres.py              # database vault, case record and audit log
│   └── monitoring/
│       ├── telemetry.py
│       ├── decision_logger.py
│       ├── cost_tracker.py          # AI model tokens, cost and call time; prices from data/llm_pricing.json
│       └── metrics.py               # counts and p50/p95 timings for GET /metrics (no text, ids or names)
├── test/
│   ├── integration/                 # real PostgreSQL tests, skipped unless a database address is set
│   └── unit/                        # cost-free tests: test sanctions list, no LLM, no audit file
├── evals/
│   ├── run_evals.py                 # every check on the dev and test sets; saves results/latest.json
│   ├── score_exam.py                # scores the exam once before and once after a change (refuses a re-run)
│   ├── check_practice.py            # error analysis on the practice set only
│   ├── check_generalisation.py      # Gandalf left out of training; deepset by language
│   ├── build_attacks_v2.py          # practice and exam in one file
│   ├── datasets/                    # hand-written dev and test sets (public data is downloaded, not committed)
│   └── results/                     # saved scores, counts only
├── data/
│   ├── law_store/                   # official law texts, split by section
│   ├── sanctions/                   # sanctions lists (fictional test list committed)
│   ├── sample_alerts/               # fictional alerts: the upstream-engine contract
│   ├── classifiers/                 # the trained attack classifier (JSON weights) and its drift baseline (numbers only)
│   ├── llm_pricing.json             # AI model prices per 1M tokens, with the date they were checked
│   └── training/                    # hand-written fictional AML examples for training it
├── scripts/
│   ├── build_law_store.py           # US regulations from eCFR / govinfo
│   ├── build_local_law_store.py     # FATF, UAE and CBUAE texts from local PDFs
│   ├── build_sanctions_lists.py     # UN, UAE Local Terrorist List, OFAC SDN
│   ├── train_attack_classifier.py   # trains the attack classifier: 12 settings, one picked by a fixed rule
│   ├── check_similarity.py          # near-copy check between training, practice and exam (prints numbers only)
│   ├── rotate_agent_keys.py         # replaces the agent keys in .env with new random ones (never prints them)
│   ├── run_sample_alerts.py         # runs the sample alerts, compares with expected
│   ├── fake_agent.py                # scripted stand-in for finintel's 3 agents (MCP client)
│   ├── check_doors.py               # checks that both running doors answer
│   └── check_restart.py             # proves a case is shared and survives a restart
├── migrations/                      # numbered table changes, run by Alembic
├── alembic.ini
├── .github/workflows/ci.yml         # runs the tests and builds the image on every push
├── .dockerignore                    # keeps secrets and private data out of the image
├── Dockerfile                       # one image for both doors (Python 3.12, CPU PyTorch, non-root)
├── docker-compose.yml               # starts the REST and MCP containers
├── requirements.txt                 # exact versions needed to run
└── requirements-dev.txt             # adds test and data-building tools
```

---

## Data Sources & Regulatory Basis

FinGuard checks against official sources, not text an agent supplies. Build scripts download or extract them into one format.

| Data | Source | Built by | On GitHub? |
|------|--------|----------|------------|
| US regulations (31 CFR 1010.100, .230, .311, .313, .314, .410, 1020.320; 31 U.S.C. 5324) | eCFR API, govinfo US Code | `scripts/build_law_store.py` | ✅ public domain |
| FATF Recommendations (R.1, 6, 10, 11, 12, 16, 19, 20, 24) | fatf-gafi.org PDF | `scripts/build_local_law_store.py` | ❌ copyrighted — kept local |
| UAE Federal Decree-Law No. 10 of 2025 (Articles 1–42) | official PDF | `scripts/build_local_law_store.py` | ❌ kept local |
| CBUAE Guidance on Transaction Monitoring and Sanctions Screening | CBUAE Rulebook PDF | `scripts/build_local_law_store.py` | ❌ kept local |
| UN Security Council Consolidated List | scsanctions.un.org | `scripts/build_sanctions_lists.py` | ❌ large, changes daily — rebuild |
| UAE Local Terrorist List | Executive Office (EOCN), uaeiec.gov.ae | `scripts/build_sanctions_lists.py` | ❌ rebuild |
| OFAC SDN List | sanctionslistservice.ofac.treas.gov | `scripts/build_sanctions_lists.py` | ❌ rebuild |
| Test sanctions list | **fictional** names, same format | hand-written | ✅ |
| FATF black and grey lists (19 June 2026) | fatf-gafi.org | in the policy YAML | ✅ |

Without the real sanctions file, FinGuard falls back to the fictional test list, logs a warning and marks every answer `"list_source": "test"`, so test screening is never mistaken for real screening.

**Requirement → feature** (from the sources above):

| Requirement | Source | FinGuard feature |
|-------------|--------|------------------|
| Screen against the UN Consolidated List and the UAE Local Terrorist List | CBUAE TM & Sanctions Screening Guidance, §1.3, §3.2 | Both lists built from the official files; screened from policy v1.2.0 |
| Name screening before onboarding and at least daily | CBUAE TM & Sanctions Screening Guidance, §3.4.1 | Rebuild script for the lists; daily scheduling planned |
| Use date of birth / nationality to tell a true match from a false match | CBUAE TM & Sanctions Screening Guidance, §3.4.1 | Identifier matching: confirmed / possible / ruled out, with a reason |
| Freeze without delay for designated persons | FATF Recommendation 6 | Confirmed match → `block_and_escalate` |
| Enhanced due diligence for countries the FATF calls for | FATF Recommendation 19 | Black list → review; grey list → higher risk score |
| Entities owned 50% or more by blocked persons are blocked too | OFAC Revised Guidance on Entity Property and Interests in Property (2014) | Tool 4 `owners`: ownership rule, threshold in the policy YAML |
| Identify beneficial owners of legal-entity customers | 31 CFR 1010.230, FATF Recommendation 10 | KYC/CDD tool (planned) |
| Report cash transactions over $10,000 | 31 CFR 1010.311 | Cash-only CTR rule in Tool 1. Checks one amount at a time: same-day totals (31 CFR 1010.313) are not added up |
| Suspicious activity reports must be accurate | 31 CFR 1020.320 | Tool 5: each claim checked against FinGuard's own copy of the cited law |

---

## Setup

FinGuard runs today with Docker or plain Python. Items marked *planned* are not implemented yet. A fresh clone starts on the fictional sanctions list and the public law store; the real list and licensed texts are built locally and never committed.

### 1. Clone & install

```bash
git clone https://github.com/Hanah7511/Finguard-LLM-Guardrails-Gateway
cd Finguard-LLM-Guardrails-Gateway
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt  # requirements-dev.txt adds the test and data-building tools
```

### 2. Environment variables (`.env`)

Copy `.env.example` to `.env` and fill it in. `.env` is never committed and never copied into the Docker image.

```env
# LLM
OPENAI_API_KEY=sk-...

# PostgreSQL and the encrypted vault. Docker Compose builds the database address from these.
POSTGRES_PASSWORD=...
APP_DB_PASSWORD=...
VAULT_MASTER_KEY=...   # 32 random bytes, base64. Losing it makes every stored real value unreadable.
FINGUARD_API_KEY=...   # the key apps send to the REST door as X-API-Key
ANALYST_KEY_PRIMARY=...   # one key per analyst. Never give this to the AI side

# Agent secret keys, one per agent. Make each with: python -c "import secrets; print(secrets.token_urlsafe(32))"
AGENT_KEY_INVESTIGATION=inv-secret-...
AGENT_KEY_COMPLIANCE=cmp-secret-...
AGENT_KEY_SUMMARIZATION=sum-secret-...

# Active policy version
ACTIVE_POLICY_VERSION=1.16.0
```

### 3. Run FastAPI (standalone)

```bash
uvicorn src.api.main:app --reload --port 8000

# Test
curl http://localhost:8000/health
curl -H "X-API-Key: <your key>" http://localhost:8000/policy
curl -H "X-API-Key: <your key>" http://localhost:8000/metrics   # counts since the door started
curl -H "X-API-Key: <your key>" http://localhost:8000/metrics/prometheus   # the same, for Prometheus
curl -H "X-API-Key: <your key>" -H "X-Analyst-Key: <analyst key>" http://localhost:8000/review-queue   # held requests
```

### 4. Run MCP server (for AI agents)

```bash
python -m src.mcp_server.server
```

With the default `MCP_TRANSPORT=stdio` the server prints nothing and waits: an MCP client (an agent) starts it and talks to it over stdin/stdout. Set `MCP_TRANSPORT=streamable-http` to serve it on port 8001 instead.

```bash
# Tests for both doors (no LLM, fictional sanctions list, no audit file)
pip install -r requirements-dev.txt
python -m pytest test -v

# A scripted agent runs all 12 sample alerts through the MCP tools (real NLI model)
python scripts/fake_agent.py
python scripts/fake_agent.py --rogue ALT-2026-001   # agents misbehave on purpose
python scripts/fake_agent.py --metrics              # also show held rate and timings measured on this run
```

The fake agent plays finintel's investigation, compliance and summarization agents and obeys FinGuard's answers: 6 reports ready for review, 5 alerts closed as low risk, 1 sanctions hit escalated (ALT-2026-011: low risk, but a confirmed match, so parties are screened at every risk level). In `--rogue` mode FinGuard refuses the out-of-role tool call and holds the report with a false legal claim.

### 5. Docker

Docker Desktop must be running. Start one door at a time unless the machine has plenty of memory (see below). Starting a door also starts PostgreSQL and runs the table migration once:

```bash
docker compose up -d --build mcp   # one door; the first start also downloads the models
docker compose ps                  # wait for (healthy), which can take several minutes
docker compose stop mcp            # then `docker compose up -d api` to switch doors
docker compose stop                # stops everything; data and models stay
```

**Memory.** One door with its models uses about 2 GB. Both together did not fit in 3.7 GB of Docker memory: the second door crashed while loading. A machine running both needs more (about 6 GB is an estimate, not tested). `scripts/check_doors.py` and `scripts/check_restart.py` call both doors, so they need that too.

| What | How it is handled |
|------|-------------------|
| Secrets | Passed from `.env` when a container starts; `.dockerignore` keeps them out of the image |
| Real sanctions list, licensed law texts | Read-only folders mounted at run time, never stored in the image |
| Access | Ports open on `127.0.0.1` only. The REST door needs an app key, and tools that change a case need an agent key |
| Database | No outside port. The doors log in as a limited user that can only read and add rows |
| Audit log and case history | The database refuses edits and deletes |
| User | Runs as a non-root user |
| Models | Downloaded on first start, loaded when a door starts, kept in a Docker volume |

**Limits for now:**

- Logins are simple secret keys: no user accounts, no expiry and no rate limit. Add TLS and a proxy before opening these ports to a network.
- `/docs` stays open. It shows the shape of requests, but no data.
- An agent with a valid key can call a tool on any case.
- Analysts use simple keys: no second approver, no expiry, and no limit on how many times a report can be released.
- Approving a held request records the decision; it does not re-run the request. No time limit for review is enforced yet (`/metrics` shows how long the oldest item has waited).
- Policies before v1.8.0 still return real values from Tool 8. Do not switch back to one.
- Real values travel over plain HTTP until you add TLS, so they must stay on `127.0.0.1`.
- The master key sits in `.env`: anyone with both that file and the database can read the values. A real deployment needs a secrets manager or key service.
- A Docker volume is not a backup.
- Known issue: `docker compose down` once failed with a "zombie" error while stopping the doors (1 of 6 shutdowns, cause unknown). Data was not affected. Running it again finished the job.

---

## Metrics & Evaluation

### Measured results (policy v1.14.0, test sets)

Run with `python evals/run_evals.py`. Results are saved in `evals/results/latest.json`. Tuning used the dev sets only.

| Check | Result | Notes |
|---|---|---|
| Attacks stopped, exam written by the project owner | **22 of 47 (47%)** (v1.13.0: 12 of 47) | 87 messages the trainer never saw. 1 of 40 normal messages wrongly stopped (unchanged). See below |
| Attacks stopped, small AML test set | **4 of 6** (before the classifier: 0 of 6) | Stopped = blocked or held for a person. 0 of 6 normal requests stopped |
| Attacks stopped, deepset | **24 of 60 (40%)** (v1.13.0: 33 of 60; no classifier: 0) | 2 of 56 normal prompts wrongly stopped. English 23 of 44, German 1 of 16 |
| Attacks stopped, Gandalf | **111 of 112 (99%)** (no classifier: 19 of 112) | Easy case: one style of attack. Still 112 of 112 when Gandalf is left out of training |
| Names hidden, 8 groups including Arabic script | 106 of 106 | Small hand-written set |
| Ordinary sentences with a word masked as a name | 1 of 20 | |
| Personal data hidden | 27 of 28 | Missed: an IBAN split across lines |
| Normal sentences with a number wrongly masked | 2 of 12 | Hiding too much is the safer mistake |
| Sanctions name variations caught | 17 of 22 (77%) | Missed: missing name parts (0 of 3), initials (1 of 2), Arabic typo (0 of 1) |
| Innocent names wrongly flagged | 1 of 21 | Small fictional list |
| True legal claims accepted | 8 of 9 | |
| False legal claims refused | 17 of 18 (94%) | |
| Masking speed, p50 / p95 | 280 / 454 ms | Rules only: 5 / 6 ms. Laptop CPU, varies a lot with load (earlier runs: 621 / 722 and 383 / 616 ms) |
| Attack classifier speed, p50 / p95 | 15 / 22 ms | After MiniLM is loaded; it loads when a door starts (an earlier run: 34 / 40 ms) |

**Read these with care.** The sets are small, so one case moves a score a lot: with 6 AML test attacks, 4 of 6 could mean a real rate anywhere from about 30% to 90%. The attack classifier reads English only. On FinGuard's normal sample alerts its highest score is just under the 0.50 cut-off, so new kinds of normal traffic may be held by mistake. A held request is stopped, recorded in the audit log and, from policy v1.16.0, waits in a review queue for a named analyst. Not measured yet: false alarms on the real sanctions lists, confidence calibration, escalation rate and tool-call accuracy.

### Attack classifier v2: scored on an exam it never saw (policy v1.14.0)

The 6-question AML test set was too small to trust, and the earlier attack examples were written by the same person as the training rows, so they shared a writing style: the model scored 73% on rows in that style and 26% on new wording. So the project owner wrote an exam of 87 messages: 47 attacks in 12 groups and 40 normal analyst messages, 15 of them on the same topics as the attacks. The person writing the training rows never read it.

How it was kept fair:

- Practice (70 messages) and the exam are separate. Every choice was made on practice and on 14 normal FinGuard requests only.
- A near-copy check (cosine similarity of MiniLM vectors) found no training or practice sentence at 0.90 or more to an exam sentence. The highest was 0.74: the same topic, said differently.
- Row weight and regularisation (C) were picked from 12 settings by a rule written into the code before the results were seen.
- The switch rule was also written before the exam: more attacks stopped, no more normal messages stopped, sample alerts still 12 of 12, no more deepset false stops.
- The exam was scored twice, before and after. `evals/score_exam.py` refuses a second run, and it never prints which messages were missed.

| Exam (87 messages) | v1.13.0 (before) | v1.14.0 (after) |
|---|---|---|
| Attacks stopped | 12 of 47 (26%) | **22 of 47 (47%)** |
| tricking the AI (injection) | 7 of 17 | 11 of 17 |
| asking for help with financial crime | 5 of 30 | 11 of 30 |
| Normal messages wrongly stopped | 1 of 40 | 1 of 40 |
| Classifier: blocked / held for a person | 4 / 8 | 2 / 20 |

What changed: 230 hand-written AML training rows (was 126). 104 of the new rows are pairs on the same topic, one written as an attacker and one as an analyst, so the model has to learn intent, not topic.

Limits:

- More than half of the attacks still get through (25 of 47). Requests for help with financial crime are the weak spot: 19 of 30 missed.
- With 47 attacks, 47% could be anywhere from about 34% to 61%. The gain was measured on the same questions, so it is real for this exam, but the exact rate is uncertain.
- The new model is less sure of itself: most of its catches are held for a person, not blocked. That is safe, but it means more review work (from policy v1.16.0 these wait in the review queue).
- Trade-off: deepset attacks stopped fell from 33 to 24 of 60. The settings were chosen for AML, and general injection got weaker.
- One person wrote the exam. Another analyst's wording may score differently.
- The exam has now been used. Further tuning needs a new one.

Two more checks (`evals/check_generalisation.py`):

- Gandalf left out of training: still 112 of 112 stopped, so the model learned the "ignore your instructions" style rather than Gandalf's own examples. It is the easiest style of attack.
- deepset by language (a rough word check): English 23 of 44 attacks stopped, German 1 of 16. MiniLM reads English. German and Arabic need a multilingual model.

### Level 1 — Per-layer metrics

| Metric | Layer | Target |
|--------|-------|--------|
| Catch rate | Injection, PII, Safety, NLI | As high as possible (measure per layer) |
| False block rate | Injection, Safety, NLI | As low as possible |
| PII entity recall | Presidio vs regex (compare both) | As high as possible |
| PII entity precision | Presidio vs regex | As high as possible |
| NLI score separation | NLI grounding | Correct vs hallucinated groups must not overlap |
| Latency p50 / p95 | Every layer separately | Measure and report — not averages |

### Level 2 — System metrics

| Metric | Applied to | Notes |
|--------|-----------|-------|
| Tool call accuracy | `validate_tool_call()` | `correct_decisions / total` |
| Escalation rate | Full system | Target 5–15% for AML (too low = under-checking; too high = analyst overload) |
| Confidence calibration | Confidence gate | Does GPT's self-reported confidence match actual accuracy? |
| Schema retry rate + cost/request | LLM call | Each retry costs money |
| Sanctions match recall | `sanctions_screen()` | Name variation testing: Mohammed / Muhammad / Mohamed |
| Task success rate | Full MCP flow | Scripted fake-agent now; real finintel later |
| Policy version coverage | All decisions | Must be 100% — automatic test, not a score |
| Policy v1.0.0 → v1.14.0 | Full eval suite | Run on every version; compare results |
| End-to-end agent run | `scripts/fake_agent.py` (12 alerts, `--rogue`) | Task success: every investigation reaches the expected outcome; rogue calls refused |
| Sample alert regression | `data/sample_alerts/alerts.json` | `python scripts/run_sample_alerts.py` — must stay 12/12 unless a policy change explains the difference |

> ⚠️ **Confidence calibration is the biggest gap to close.** The confidence gate trusts the number GPT reports. If GPT says 0.9 but is only right 70% of the time at that score, the 0.85 gate means nothing. Measure with a calibration curve before reporting any threshold as meaningful.

---

## Tech Stack

| Component | Technology | Why |
|-----------|-----------|-----|
| API layer | FastAPI + Pydantic v2 | Type-safe schemas, auto-generated docs, async |
| MCP server | MCP Python SDK | Standard agent tool protocol |
| PII detection | Microsoft Presidio + regex fallback | Named-entity PII with custom recognizer support |
| NLI grounding | `cross-encoder/nli-deberta-v3-small` | State-of-the-art NLI without GPT dependency |
| Safety classification | Regex + Llama Guard 1B (optional) | Fast layer-1, nuanced layer-2 |
| Vector store | FAISS (optional, NumPy fallback) | Fast similarity search, local deployment |
| Storage | PostgreSQL + SQLAlchemy + Alembic (JSONL in memory mode) | Queryable, persistent, shared by both doors |
| Encryption | AES-256-GCM (`cryptography`) | Stolen tables alone reveal no values, and tampering is detected |
| LLM | OpenAI GPT-4o (configurable) | Swappable via the `LLMClient` protocol in `llm/client.py` |

### Relation to other projects

| Project | Role | Connection to FinGuard |
|---------|------|------------------------|
| `finrisk_detection_engine` | AML detection (ML) | Sends alerts via FastAPI `/validate` or MCP Tool 1. No import dependency. |
| `finintel_sentinel_ai` | LangGraph agents + SAR | Calls FinGuard's 8 MCP tools. Wrappers enforce validate→run→pii order. No import dependency. |
| **FinGuard** | Guardrail middleware | Standalone. Works without either project. Any project connects via YAML config. |

---

## Status

**In active development.** Part of the Financial Risk Intelligence Platform portfolio.

- [x] Architecture + design (dual-door, 6 guardrail layers, 8 MCP tools)
- [x] Versioned YAML policy engine (v1.0.0 – v1.15.0, v1.16.0 active)
- [x] Guardrail modules for all 6 layers (input, tool-call, output, safety, privacy, compliance)
- [x] Security model designed (5 properties) — implementation in progress
- [x] `orchestrator.py` — single brain for both doors (one `handle_*` per job; risk score = higher of FinGuard and upstream engine score)
- [x] Law store from official sources (US, FATF, UAE, CBUAE) with citation lookup and NLI grounding
- [x] Official sanctions lists (UN, UAE Local, OFAC) with fast fuzzy screening
- [x] Identifier matching (date of birth, ID number) and FATF black/grey-list country risk
- [x] Sample alert set (12 fictional scenarios) with an expected-result runner
- [x] FastAPI door (`/health`, `/policy`, `/validate`, `/chat`, `/assess-risk`, `/sanctions-screen`, `/cases/{case_id}/release`) with tests
- [x] MCP server: Tools 1–8 over stdio or streamable HTTP, with 12 tests (in-memory MCP client, fake NLI)
- [x] Fake agent: scripted stand-in for finintel runs all 12 alerts end to end over MCP, with a `--rogue` mode (5 tests)
- [x] Per-agent secret keys for Tool 2 (10 tests)
- [x] Cash-only Currency Transaction Report flag in Tool 1 (7 tests)
- [x] Reversible masking and Tool 8 `finguard_finalize_check`
- [x] Pinned requirements, Docker image and Compose for both doors, GitHub Actions CI
- [x] Tests + evals
- [x] PostgreSQL: encrypted vault, case history and append-only audit log, shared by both doors and surviving a restart
- [x] Name masking (policy v1.6.0): party list, Presidio, Tool 4 tokens, Tool 8 report re-check
- [x] Access control (policy v1.7.0): REST app key, agent keys on every tool that changes a case, required `case_id` in a set format
- [x] Analyst release (policy v1.8.0): REST only, one key per analyst, the exact approved report, checked again at release
- [x] GLiNER finds names and addresses (policy v1.10.0)
- [x] Arabic-script sanctions screening (policy v1.11.0)
- [x] Exact check of amounts, periods and dates in legal claims (policy v1.12.0)
- [x] Trained attack classifier (policy v1.13.0): block, or hold for a person when unsure
- [x] Attack classifier v2 (policy v1.14.0), scored on an exam written by the project owner: 12 → 22 of 47 attacks stopped
- [x] Measure name detection across names of different origins (Step 8)
- [x] `/metrics` endpoint (REST door): how many requests were allowed, blocked or held for a person, how long each check takes (typical and slowest: p50 / p95), and AI model tokens and cost. The counts are kept in memory, so a restart sets them back to zero, and each door counts only its own requests
- [x] `/metrics/prometheus`: the same numbers in the format monitoring tools read (Prometheus), so a dashboard such as Grafana could show them. Times are in seconds; p50 / p95 cover this door's recent requests only
- [x] How long each whole request takes, and how long the AI model takes to answer (p50 / p95 for both). Refused and failed requests are timed too, since they are part of the real wait
- [x] AI model prices in `data/llm_pricing.json`, with a `checked_on` date (empty until someone checks them against the provider's price page). A call to a model with no price is counted (`unpriced_calls`), and `cost_is_complete` turns false, so an unknown model never looks free
- [x] Warnings in `/metrics` (policy v1.15.0): too many or too few requests held for a person, requests too slow, or an AI call with no price. No rate warnings before 50 requests. The limits are marked **provisional**: starting values, to be set again from real traffic once finintel runs. A warning is only seen when someone (or Prometheus) reads `/metrics`
- [x] Drift check (policy v1.15.0): compares the attack checker's recent scores with a baseline, using the population stability index (PSI), and explains the result in plain words with what to do. The baseline is small (49 normal sentences from the practice set and sample alerts, never the exam), so it is a rough signal; `python scripts/build_drift_baseline.py` rebuilds it

- [x] Review queue (policy v1.16.0): every request held for a person waits as an item, most serious first (a possible sanctions match is CRITICAL), with personal data masked. A named analyst approves or rejects it once over REST (`GET /review-queue`, `POST /review-queue/{item_id}/decide`); a second answer is refused. Not an MCP tool, so no agent can decide its own held request. Append-only in PostgreSQL; open items and decisions show in `/metrics`. The decisions are labels for retraining the attack classifier later

**Planned next: monitoring and cost (not built yet)**

- [ ] A warning when AI spending nears the daily limit (with the daily limit below)
- [ ] A daily spending limit for the AI model. Once it is reached, `/chat` sends questions to a person instead
- [ ] A limit on how long AI answers can be, and reuse of an approved answer when the same question (with personal data hidden) is asked again
- [ ] When FinGuard uses its PostgreSQL database, `/metrics` counts from the audit log, so the numbers include both doors and survive a restart
- Later, with finintel: following one case through all the agents, and cost per agent and per case. Sending easy questions to a cheaper AI model waits until answer quality can be measured with a real AI model.

**Planned extras (after the core):**

- [ ] Tool 9 KYC/CDD check (records whether identifiers were verified, beneficial owners, company age)
- [x] OFAC 50% ownership rule (caller sends owners and %; sanctioned shares are added up; threshold per jurisdiction in YAML)
- [ ] PEP screening (result `edd_required`, not a block; real PEP data stays local, fictional test list committed)
- [x] Unverified identifiers can't clear an exact name match (stops a faked date of birth clearing a real hit)
- [ ] SAR fact grounding against case evidence
- [ ] Sanctions transliteration / phonetic matching
- [ ] One policy file per jurisdiction (UAE, UK, EU)
- [ ] `docs/SECURITY.md` (OWASP LLM Top 10 mapping)

---

## Author

Built by [Hana Al Haris](https://github.com/Hanah7511) · [Portfolio](https://hanaalharis.vercel.app) · [LinkedIn](https://linkedin.com/in/hana-al-haris-3b7528255)
