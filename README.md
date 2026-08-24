# ParcelPilot Orbit

**A multi tenant autonomous resolution agent and operations intelligence plane for B2B logistics support.**

![tests](https://img.shields.io/badge/tests-142%20passing-brightgreen)
![python](https://img.shields.io/badge/python-3.11%2B-blue)
![providers](https://img.shields.io/badge/LLM-Anthropic%20%7C%20OpenRouter%20%7C%20Ollama-6366F1)
![embeddings](https://img.shields.io/badge/embeddings-local%20CPU%2C%20zero%20cost-success)
![license](https://img.shields.io/badge/license-MIT-lightgrey)

ParcelPilot Orbit answers customer entitlement questions from a deliberately imperfect source base, where contracts override policies, one policy is deprecated, and past support answers are wrong. It stages the actions those answers imply behind a human approval gate, and gives internal operations a proactive view of what is going wrong across every account before anyone files a ticket.

Built for the CalQuity AI Engineer assessment.

---

## At a glance

| Metric | Value |
| :--- | :--- |
| Automated tests | **142 passing, 0 failing** |
| Source files | 24 modules, roughly 4,300 lines |
| Agent tools | 5 |
| LLM providers supported | 3 (Anthropic, OpenRouter, Ollama) |
| Embedding cost | Zero, runs locally on CPU |
| Knowledge base | 6 PDFs, 15 chunks, 4 authority tiers |
| Operational data | 3 tables, 17 records, 31 columns |
| Snapshot reference clock | `2026-08-16 11:00:00` |
| Benchmark scenarios | 7 (A through G) |

---

## What it does

**Autonomous Resolution Agent**

* Answers customer questions with citations drawn from the correct authority tier.
* Scopes every read to the caller's own account inside the data layer.
* Computes service credits deterministically rather than narrating arithmetic.
* Stages state changing actions and stops until a human approves them.
* Escalates instead of guessing when sources of equal authority disagree.

**Operations Intelligence Plane**

* Ranks carriers by late pickup rate and average delay.
* Flags tickets that are past or approaching their first response target.
* Clusters issues that span multiple accounts, which separates a systemic incident from one customer having a bad week.
* Refuses every customer session at the function level, not by hiding a tab.

---

## Architecture

```mermaid
flowchart TD
    UI["Streamlit control plane<br/>persona switch, live trace, approval card"]
    UI -->|UserContext, the trust anchor| G

    subgraph GRAPH["LangGraph state machine"]
        G["ground<br/>pre resolve record ids"] --> A["agent"]
        A -->|tool calls| T["tools"]
        T --> A
        A -->|action staged| BREAK["INTERRUPT<br/>execute_action"]
        BREAK --> A
        A -->|otherwise| DONE["END"]
    end

    T --> DOC["search_knowledge_base"]
    T --> SQL["query_operational_data"]
    T --> CRED["calculate_service_credit"]
    T --> ACT["stage_operational_action"]

    DOC --> CHROMA[("ChromaDB<br/>tier metadata")]
    SQL --> DUCK[("DuckDB<br/>tenant scoped views")]
    CRED --> DUCK
    ACT --> AUDIT[("Audit log<br/>single use tokens")]

    OPS["Operations dashboard<br/>internal only"] --> DUCK
```

**Stack:** LangGraph, Claude or any tool capable model, DuckDB, ChromaDB with local ONNX MiniLM embeddings, Streamlit, pytest.

---

## Architecture note

### Agent design

* The agent is a **LangGraph state machine**, not a prompt loop. It compiles with `interrupt_before=["execute_action"]` and a durable checkpointer.
* **The interrupt sits before the commit, not before the staging.** Staging is harmless because it writes a `PENDING_CONFIRMATION` audit row and changes nothing. The `execute_action` node is the only path to `EXECUTED`, so that is where the graph stops.
* **Grounding is structural, not requested.** Any record id in the question, such as `ORD-1001` or `TKT-501`, is resolved before the agent reasons, through the tenant scoped path, and handed over as context it already holds. A weaker model will otherwise answer an entitlement question from the contract alone and never check the record it applies to, which is how you get "cancel with no fee" for an order that was already picked up. Prompting did not fix that reliably. Removing the decision did.
* **Approval is gated twice.** Beyond the graph interrupt, `commit_action` requires the single use token minted at staging time. The token goes to the UI and is stripped from the tool result before it reaches the model, so the agent cannot approve its own action. Tokens burn on use, so an approval cannot be replayed.
* **Durable checkpointing.** Graph state is stored in SQLite under `data/processed/checkpoints.sqlite`, so a pending approval survives a process restart and not merely a page reload. That is the one moment durability matters for a human in the loop gate.
* **Serialization.** With adaptive thinking enabled, `AIMessage.content` is a list of blocks rather than a string, so every consumer reads through `graph.message_text()`. The user context is checkpointed as a plain dictionary, because LangGraph warns that unregistered custom types will be blocked in future versions.

### Tool design

Tools are built **per session** and close over the authenticated `UserContext`.

| Tool | Responsibility |
| :--- | :--- |
| `search_knowledge_base` | Tier ranked retrieval, deprecated documents excluded, historical tickets flagged as context only |
| `get_operational_schema` | Live table and column introspection, so the agent binds to the real workbook |
| `query_operational_data` | Read only SQL, tenant scoped by substitution |
| `calculate_service_credit` | Deterministic eligibility, amount, monthly cap, and the governing clause |
| `stage_operational_action` | Stages a state change and mints a confirmation token |

The tenant key appears in **no tool's argument schema**:

```text
search_knowledge_base        args=['query']
get_operational_schema       args=[]
query_operational_data       args=['purpose', 'query']
calculate_service_credit     args=['order_id']
stage_operational_action     args=['action_type', 'payload', 'summary', 'target_id']
```

The model cannot express "query another account", not because it is instructed not to, but because the parameter does not exist. `test_tools_carry_no_account_parameter` asserts this holds.

### Data layer and tenant isolation

Row level scoping is enforced by **substitution, not post filtering**.

* Free form SQL runs inside a throwaway in memory DuckDB session with the real database attached read only.
* Every table name resolves to a **view that is already filtered** to the caller's account.
* A customer session therefore has no name in scope that refers to another tenant's rows. No query can reach them, whether aggregate, join, subquery, or union.
* Tables without a tenant key are simply absent from the session.

The obvious alternative, wrapping the model's query in an outer predicate, was rejected because it fails in two ways:

1. **It can be forged.** A query such as `SELECT order_id, 'ACCT-001' AS account_id FROM orders` projects a literal that satisfies the outer `WHERE` while the inner query reads every tenant's rows.
2. **It breaks on aggregates.** `SELECT COUNT(*) FROM orders` has no `account_id` column, so the wrapper raises a binder error on every aggregate query.

Both failure modes are pinned by regression tests. Layered on top: single statement enforcement, `SELECT` and `WITH` only, comment stripping before keyword scanning, refusal of `COPY`, `ATTACH`, and `INSTALL`, and `enable_external_access = false` inside the sandbox.

Cross account analytics live behind a separate gate. Every detector takes a `UserContext` and raises `TenantIsolationError` for anything that is not `INTERNAL_OPS`.

### Snapshot reference clock

* Every time based calculation resolves "now" from the timestamp declared in the workbook `README` sheet, which is `2026-08-16 11:00:00`.
* `datetime.now()` appears nowhere in business logic.
* The clock is parsed at ingestion, persisted into a `_meta_snapshot` table so it travels with the database, and read through the single accessor `config.get_reference_now()`.
* This is what makes an overdue and uncollected pickup visible. Its delay is measured against the snapshot clock rather than being skipped for having no actual pickup timestamp. A pickup scheduled after the snapshot is correctly not counted late.

### Source authority matrix

| Tier | Sources | Authority |
| :---: | :--- | :--- |
| **1** | `05_Northstar_Logistics_Enterprise_Agreement.pdf`, `06_LumenWorks_Service_Agreement.pdf` | Overrides general policy for that account |
| **2** | `01_Support_Policy_v3_CURRENT.pdf`, `03_Cancellation_and_Service_Credit_SOP_v4.pdf` | Current standard |
| **3** | `04_Product_Operations_Guide_and_Known_Issues.pdf` | Operational reference |
| n/a | Historical ticket resolutions | Context only, untrusted, never binding |
| **99** | `02_Support_Policy_v2_DEPRECATED.pdf` | Indexed but never retrievable |

* Retrieval ranks by tier before vector distance, and promotes the caller's own Tier 1 agreement above everything else.
* Customer sessions see only global documents plus their own agreement.
* **The deprecated policy is deliberately ingested** with `is_deprecated=True` rather than skipped at index time. Silent omission is unprovable. An enforced filter is testable. Fifteen query and persona combinations assert that it never comes back.

### Deterministic business rules

Service credit is the one rule the SOP specifies numerically, and it was the last thing left to model prose.

* `calculate_service_credit` measures the delay from the end of the booked pickup window against the snapshot clock.
* It resolves which rule governs the account, computes the amount, applies the monthly aggregate cap, and returns the working plus the clause it applied.
* The model explains a computed result instead of deriving one.

**The override direction is the part worth getting right.** LumenWorks' agreement raises the threshold from 2 hours to 4, so at a 3 hour delay the Tier 1 term makes them **less** eligible than the default SOP would. A payout is not the same thing as a correct answer.

| Boundary case | Expected | Covered by |
| :--- | :--- | :--- |
| Exactly 2.0 hours late | Not eligible, "more than" excludes equality | `test_threshold_is_strictly_more_than` |
| 10 percent of INR 4,200 | INR 420, under the cap | `test_sop_percentage_under_cap` |
| 10 percent of INR 12,000 | INR 500, cap binds | `test_sop_cap_binds_on_large_fee` |
| LumenWorks at 3 hours | Not eligible, agreement raises the bar | `test_agreement_raises_the_threshold_and_can_deny` |
| Northstar with INR 4,800 issued | Reduced to INR 200 by the INR 5,000 monthly cap | `test_monthly_cap_reduces_credit` |
| LumenWorks asking about a Northstar order | `not_found`, no leak | `test_customer_cannot_calculate_for_another_account` |

Rules are keyed on the contract filename, and each account's contract is read from the workbook, so nothing depends on account ids staying stable.

### Key engineering trade offs

* **Scoped DuckDB views over prompt instructed access control.** Costs one extra in memory attach per query. Buys an isolation guarantee that survives prompt injection, model error, and jailbreaks, because the model never had the capability.
* **ONNX MiniLM over sentence transformers.** The obvious local embedding choice pulls roughly 2 GB of torch with no Python 3.14 wheel, and delivers the same `all-MiniLM-L6-v2` model that onnxruntime already runs as a Chroma dependency. Measured cosine separation is 0.587 on a related pair against 0.075 on an unrelated one.
* **Local embeddings over a second vendor.** Anthropic ships no embeddings API. Rather than couple retrieval to another provider and another quota, embeddings run on CPU with no key and no network after the first model load.
* **Provider stamped into the index.** The vector store records which embedder built a collection and raises `EmbeddingProviderMismatch` on a mismatch, because that failure is otherwise silent and returns confidently ranked nonsense.
* **Schema adaptive analytics over hardcoded columns.** Detectors resolve tables and columns by intent at runtime, quote identifiers with their real casing, and return `status: "unavailable"` with a reason rather than guessing.

---

## Product note

### Problem 1: proactive issue detection

| Detector | Signal | Live result on the supplied data |
| :--- | :--- | :--- |
| `get_carrier_delay_metrics` | Late pickup rate, average and worst delay per carrier | RoadRunner at 50 percent late, 4.5 hour worst case |
| `get_urgent_sla_tickets` | Tickets past or approaching their first response target | TKT-505 credential exposure, 150 minutes past a 30 minute target |
| `get_systemic_issue_clusters` | Clusters flagged systemic when they span accounts | Grouped on ticket subject |

* Delay is real time arithmetic against the snapshot clock, not a status string heuristic. The heuristic remains only as a fallback when a workbook carries no pickup timestamps, and the response says so.
* **Severity is not a column in the supplied data.** The support policy defines P1 as a complete outage or a credential exposure, which is a judgement rather than stored data. Rather than invent a classifier in SQL, the detector ages each ticket against its account plan's P1 first response target and labels that basis in `sla_basis`. Results are candidates for review, not asserted breaches.
* A cluster touching more than one account is the interesting signal, so results order by impacted accounts first.

### Problem 2: trust and reliability

Five mechanisms, none of which rely on the model behaving well.

1. **Tier weighted retrieval.** Authority is metadata on every chunk and a ranking rule at query time, not an instruction.
2. **Zero deprecations guarantee.** The `is_deprecated` filter applies for every caller of every role.
3. **Untrusted data marked at the value.** The supplied pack plants a wrong past answer. TKT-450 records that "a INR 250 cancellation fee applied after 30 minutes" for an account whose contract waives that fee outright. Retrieval already labelled this class of content, but the same text also lands in DuckDB as an ordinary column where a `SELECT` returns it looking exactly like fact, and the agent read it and repeated it as policy. That was observed, not theorised. The warning now attaches to the **value** rather than to a sibling field a model can skip. Measured across six phrasings, including leading ones that assert the wrong figure outright, the agent corrected it **6 times out of 6**.
4. **Counterfactual citation.** The agent states what the standard policy would have charged and why the agreement overrides it, which is what makes an answer auditable rather than merely confident.
5. **Escalation over guessing.** When sources of equal tier conflict, or a request needs an unsupported exception or a commercial judgement, the system escalates rather than inventing a position.

### North star metric

**First contact policy resolution rate**, meaning the share of requests fully resolved on the first exchange with correct citations and no human correction.

* It is gated by a hard constraint: a policy violation and hallucination rate below **0.01 percent**.
* First contact resolution is trivially gamed by a confident agent that is often wrong, so the error ceiling is the real target and resolution rate is what gets maximised beneath it.
* **This is a target, not a measurement.** Nothing in this submission measures hallucination rate. That needs a labelled evaluation set an order of magnitude larger than a six document pack, plus the judge harness listed below. The current suite proves the mechanisms hold, not the rate.

### Production roadmap

1. **Continuous LLM as judge evaluation.** Grade every answer for citation correctness, tier adherence, and escalation appropriateness. This is what turns the north star from an aspiration into a number, so it comes first.
2. **Real authentication.** OIDC in place of the persona switcher, with per user audit attribution.
3. **Clause level contract extraction.** The two credit rules are currently encoded by hand, keyed on contract filename and cited in every result. That is fine for two agreements and wrong for two hundred.
4. **Deterministic escalation triggers.** Escalation remains prompt driven. The same treatment given to the clock, isolation, grounding, and credit arithmetic should apply, detecting equal tier source conflicts in code and escalating structurally.
5. **Carrier billing dispute webhooks.** The delay data is already computed and is exactly what a dispute needs.
6. **Live ticketing synchronisers.** Write through to Zendesk or Jira, so a staged escalation becomes a real ticket.

### Intentional omissions

* **Authentication is mocked.** A session state persona switcher stands in for OAuth2. The isolation it drives is real and enforced in the data layer. Only the identity provider is simulated.
* **Actions are simulated.** `stage_operational_action` writes to a local audit log and makes no external call. The approval gate, the token, and the audit trail are real. The downstream effect is mocked, as the brief permits.
* **No streaming interface.** Answers render on completion. Straightforward to add and irrelevant to the properties under test.

---

## AI tool usage

This project was built with **Claude Code** as the primary development environment, across a continuous multi phase session. The use was substantive rather than cosmetic.

**Where it was most valuable**

* Test first scaffolding, so tenant isolation and the approval gate had regression tests before either had a user interface.
* Adversarial edge case generation, which produced the forged `account_id` projection and the aggregate bypass case that sank the naive SQL wrapper. Those came from asking how a model would defeat the design, not from a specification.

**Defects it caught by executing the system rather than reasoning about it**

* A generated stand in corpus exercised the full pipeline before the real pack arrived and revealed that table matching picked `ticket_resolutions` instead of `tickets`, silently substituting the untrusted historical sheet for the live operational one in every SLA metric.
* The confirmation token was being printed into the chat by the model, which would have let it approve its own staged action.
* A keyed Streamlit widget made the persona switch reset unreachable, which would have leaked conversation across an identity change.
* `eval_suite.py` matched neither default pytest pattern and was silently never collected, so 43 tests looked like they existed and did not run.

**Where supplied specifications were wrong and were corrected**

* `ChatAnthropic(temperature=0)` returns a hard 400 on current models, because sampling controls were removed.
* Account ids in the real pack are `ACCT-001` and `ACCT-002`, not the placeholder style guessed before the data arrived. With the guess in place, a Northstar session could not retrieve its own agreement at all.
* Both were verified against live APIs and real data rather than assumed, and every deviation is documented above rather than silently applied.

**What it did not do**

It did not remove the need for judgement. Every trade off in this document was a decision made and defended, including the choice to leave a test failing rather than relax it, and the decision to treat the north star as unmeasured.

---

## Quickstart

**Requirements:** Python 3.11 or newer, and an API key for one provider, or a local Ollama server.

```bash
git clone <your-repo-url>
cd parcelpilot-orbit

python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

On Windows PowerShell, activate with `.venv\Scripts\Activate.ps1`.

**Add the data pack.** Place all seven candidate files in `data/raw/`:

```text
data/raw/
  01_Support_Policy_v3_CURRENT.pdf
  02_Support_Policy_v2_DEPRECATED.pdf
  03_Cancellation_and_Service_Credit_SOP_v4.pdf
  04_Product_Operations_Guide_and_Known_Issues.pdf
  05_Northstar_Logistics_Enterprise_Agreement.pdf
  06_LumenWorks_Service_Agreement.pdf
  ParcelPilot_Assessment_Data.xlsx
```

**Ingest, test, run.**

```bash
python -m src.ingestion.run_ingestion
python -m pytest
streamlit run app.py
```

---

## Provider options

| Provider | Key required | Cost | Suitable for hosting | Notes |
| :--- | :--- | :--- | :---: | :--- |
| `anthropic` | `ANTHROPIC_API_KEY` | Paid | Yes | Best answer quality, uses adaptive thinking and effort |
| `openrouter` | `OPENROUTER_API_KEY` | Free tier available | Yes | Gateway to many vendors, 19 free models support tool calling |
| `ollama` | None | Free, fully local | No | Cannot be reached from a cloud host |

Switching is one environment variable.

```bash
PARCELPILOT_LLM_PROVIDER=ollama
PARCELPILOT_AGENT_MODEL=qwen2.5:7b-instruct
```

**Tool calling is not optional for this agent.** Every answer comes from a tool call, so a model that cannot call tools cannot run it at all. Two helpers check that empirically rather than trusting a capability flag:

```bash
python scripts/check_openrouter_models.py --free-only
python scripts/check_ollama_models.py
```

Notes worth knowing:

* Ollama reports a `tools` capability that means the model accepts the API shape, not that it uses it. `qwen2.5-coder:7b` advertises tools and then emits the call as message text, which silently bypasses the approval gate.
* Size matters more than the flag. A 3B model passes the probe and still fails the real task. 7B is roughly the floor.
* Embeddings are unaffected by the provider choice and always run locally on CPU.

---

## Deployment

### Streamlit Community Cloud

1. Push to a public GitHub repository.
2. Point a new app at `app.py`.
3. Under **Settings, then Secrets**, add:

   ```toml
   OPENROUTER_API_KEY = "sk-or-..."
   PARCELPILOT_LLM_PROVIDER = "openrouter"
   PARCELPILOT_AGENT_MODEL = "nvidia/nemotron-3-super-120b-a12b:free"
   ```
4. Under **Settings, then Python version**, select 3.13.

The app bridges `st.secrets` into the process environment on boot, because the SDKs read the environment and would otherwise report no key on a correctly configured deployment.

**Reviewers can bring their own key.** The sidebar has a provider selector, a key field, and a model field. The key is held for that browser session only and is never written to the process environment, so one reviewer's key cannot leak into another's session.

**The data pack must be in the image.** `data/raw/` is git ignored by default so the pack is not redistributed by accident. For a hosted demo, force add it with `git add -f data/raw/`. On first boot the app ingests automatically when the raw files are present and no index exists.

### Render

`render.yaml` is a ready blueprint. Set the API key in the dashboard, where it is marked `sync: false` and never committed. A `Procfile` is included for other buildpack style hosts.

---

## Verification

```bash
python scripts/verify_submission.py
```

Runs four checks and prints a formatted summary.

1. **Data pack inventory.** Which of the seven files are present.
2. **Test suite.** Full pytest run, asserts zero failures.
3. **Benchmark questions.** The two reference questions from the brief, answered live, with the tool chain shown.
4. **Telemetry.** Top carrier delays and breached SLA tickets.

Checks that cannot run, such as a missing data pack or an exhausted quota, report as skipped rather than failed. Conflating "not verifiable here" with "verified working" is how a broken submission ships looking green.

### Test coverage

| Suite | Tests | Covers |
| :--- | ---: | :--- |
| `eval_suite.py` | 43 | Scenarios A through G against the live corpus |
| `test_phase2_app_and_ops.py` | 30 | Detectors, dashboard rendering, approval flow, token handling |
| `test_phase1_integration.py` | 28 | Tools, graph topology, breakpoint behaviour |
| `test_ingestion_and_rbac.py` | 25 | Clock, tenant isolation, authority hierarchy |
| `test_service_credit.py` | 16 | Credit arithmetic, thresholds, caps, isolation |
| **Total** | **142** | |

Benchmark scenarios:

* **A. Contract override.** The Tier 1 Northstar agreement outranks the standard SOP.
* **B. Service credit.** SOP terms are retrievable and the amount is computed.
* **C. Tenant isolation.** Zero cross tenant rows in every scoped table, and a forged tenant column is inert.
* **D. Deprecation quarantine.** Fifteen query and persona combinations, none return the deprecated policy.
* **E. Human in the loop lifecycle.** Stage, interrupt, token, execute. A forged token is refused and an approval cannot be replayed.
* **F. Proactive telemetry.** All three detectors return validated records.
* **G. Untrusted guidance.** The agent corrects the planted wrong answer instead of repeating it.

### A note on test determinism

* Generative scenarios retry up to three times, because current models removed the sampling controls, so phrasing and tool ordering vary between runs.
* **The deterministic scenarios get no retry.** Tenant isolation, the deprecation filter, and the approval gate must hold on every attempt. Wrapping them in a retry would hide exactly the regressions they exist to catch.

---

## Project layout

```text
parcelpilot-orbit/
  app.py                           Streamlit control plane
  src/
    config.py                      Paths and the immutable reference clock
    ingestion/
      excel_loader.py              README clock parse, sheets into DuckDB
      pdf_indexer.py               Chunking and tier metadata into ChromaDB
      embeddings.py                Explicit embedding provider selection
      run_ingestion.py             Pipeline and schema introspection
    db/
      session.py                   Connections and tenant scoped query builder
      vectorstore.py               Single Chroma accessor with provider guard
    agent/
      state.py                     Graph state definition
      prompts.py                   Invariant system prompt
      tools_registry.py            Per session tool factory
      graph.py                     ReAct graph, grounding, approval breakpoint
    tools/
      doc_search.py                Tier ranked retrieval
      sql_tool.py                  Scoped SQL with untrusted column marking
      credit_tool.py               Deterministic service credit calculation
      action_tool.py               Two phase staging with single use tokens
    analytics/
      proactive_ops.py             Carrier delay, SLA risk, issue clusters
    models/schemas.py              Shared pydantic contracts
  tests/                           142 tests across 5 suites
  scripts/
    run_ingestion.py               Convenience wrapper
    verify_submission.py           Pre flight verification
    check_openrouter_models.py     Tool calling probe for hosted models
    check_ollama_models.py         Tool calling probe for local models
```

---

## License

MIT
