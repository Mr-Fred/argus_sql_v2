# Argus-SQL: From Systems of Intelligence to Systems of Action — Longitudinal Evolution, Controlled Operator Attribution, and Deterministic Verification Middleware for the Agentic Data Cloud

**Independent Research Manuscript**  
Clean-Room Open Research Framework (`argus-sql`)  
*Personal scholarly work; unaffiliated with and unendorsed by any employer.*  
November 2026

---

## Abstract

Enterprise data platforms are undergoing a structural transition from human-speed dashboards (*Systems of Intelligence*) to autonomous, always-on analytical agents (*Systems of Action*). In this regime, Natural Language to SQL (NL2SQL) faces an acute reliability barrier: the *Silent Failure Trap*, in which generated queries are syntactically valid and return non-empty, plausible rows that are semantically wrong or trigger runaway cloud compute scans. While commercial cloud platforms invest in macro-level metadata catalogs, semantic layers, and conversational APIs, academic Text-to-SQL research concentrates on micro-level schema linking, value grounding, and candidate verification—rarely unifying the two under controlled attribution.

We report a four-generation longitudinal study and clean-room synthesis of **Argus-SQL**, enforcing an explicit three-tier epistemic discipline separating `[Formal Proof]`, `[Statistical Proof]`, and `[Architectural Analysis]`. First, a Phase I exploratory autopsy ($N=77$) documents why our initial five-layer agentic design collapsed ($45.45\%$ Strict Execution Accuracy [EX], $171.3\text{ s}$ average latency) under table-level semantic dilution, upfront JSON planning traps, and reactive compiler-error retries, and how synthesizing content-aware profiling with deterministic execution guardrails lifted Gen 2 Strict EX to $66.23\%$ ($+20.78$ points) while exposing severe latency ($155.5\text{ s}$) and majority-voting limits. Second, on a controlled, backbone-matched seven-system operator ladder over the full public Clean `BIRD Mini-Dev` benchmark ($N=498$, `gemini-3.7-flash`), Gen 3 **Argus-SQL** attains $73.1\%$ EX ($364/498$, $95\%$ Wilson CI $[69.0, 76.8]$, $72.3$ R-VES, $30.5\text{ s}$ p50), delivering a significant gain over Raw DDL ($68.5\%$, exact McNemar $p = 1.17 \times 10^{-4}$, Holm–Bonferroni $p = 7.01 \times 10^{-4}$) and nominal gains over Lexical-Pruning CoT ($71.1\%$, $p = 0.041$) and Execution-Guided Refiner ($71.3\%$, $p = 0.035$), while remaining statistically indistinguishable from Metadata-Enriched DDL ($71.3\%$, $p = 0.064$), Execution-Preview LLM Judge ($71.5\%$, $p = 0.057$), and Value-Grounded Majority Vote ($72.1\%$, $p = 0.227$). Crucially, forensic triage exposes two foundational facts: (i) $89.8\%$–$99.3\%$ of all live failures across the ladder are *silent* non-empty errors, and (ii) $121/134$ ($90.3\%$) of **Argus-SQL**'s residual Clean errors are unflagged business-logic or aggregation drift rather than syntax or dialect bugs. Third, we prove two formal guarantees—**Theorem 1** (Lexicographic Invariant-Weighted Consensus Dominance) and **Theorem 2** (Deterministic Read-Only Mutation Interception and BigQuery `dry_run` Scan-Cost Ceiling via invariant `I13_UNPARTITIONED_FULL_SCAN`)—validated on a $48$-task deterministic mechanism oracle ($100.0\%$ unit verification in $< 10\text{ ms}$). Finally, we specify clean-room protocols for pending live closure runs covering reasoning-budget isolation (Phase A), zero-leakage cloud-context emulation (Phase B), and live Google Cloud BigQuery, Conversational Analytics API, and `Argus-MCP` middleware validation on migrated `BIRD Mini-Dev` and `Spider 2.0-Lite` (Phase C), with a preliminary $N=110$ spoken `Voice-BIRD` extensibility slice preserved in [Appendix A](#appendix-a-preliminary-conversational--voice-bird-extensibility-note-n110).

---

## 1. Introduction: From Systems of Intelligence to Systems of Action

**Epistemic Status:** `[Architectural Analysis]` (industry framing) and `[Statistical Proof]` (headline Clean $N=498$ findings summarized from [Section 5](#5-phase-ii-controlled-operator-experiments-on-clean-bird-mini-dev-n498)).

For three decades, enterprise analytics operated primarily as *Systems of Intelligence*: human analysts inspected dashboards, validated suspicious aggregates visually, and iterated interactively on SQL queries. As modern cloud data platforms evolve toward an *Agentic Data Cloud* [10], organizations are deploying autonomous 24/7 data agents designed to act directly on structured warehouses—rebalancing inventory, flagging fraud, adjusting pricing, or escalating clinical alerts—transforming data infrastructure into *Systems of Action*.

This operational shift fundamentally alters the failure tolerance of Natural Language to SQL (NL2SQL). When a human analyst views an anomalous bar chart, a subtle SQLite integer-division truncation (`SUM(a) / SUM(b)` returning `0`), an unfiltered ascending `NULL` extremum, or a 1-to-many join fanout is often caught by domain intuition. When an autonomous agent executes SQL programmatically inside a multi-step action workflow, however, **silent semantic failures**—queries that parse cleanly, execute without error, and return plausible non-empty rows containing wrong numbers—propagate undetected into downstream decisions. On our full live Clean `BIRD Mini-Dev` evaluation ($N=498$, [Section 5](#5-phase-ii-controlled-operator-experiments-on-clean-bird-mini-dev-n498)), between **89.8% and 99.3%** of every system's errors are silent non-empty mismatches, not syntax exceptions. Simultaneously, in consumption-billed cloud warehouses such as Google BigQuery, an unguarded analytical query missing a partition predicate can silently scan terabytes of storage without increasing wall-clock latency proportionally [6].

Early cross-domain benchmarks such as Spider [32] stimulated foundational neural schema-linking architectures [11, 26, 19, 17], while **BIRD-SQL** [18] and **Spider 2.0** [15] shifted attention toward dirty cell literals, multi-hop foreign-key graphs, external business formulas, and enterprise cloud dialects. Yet an unhelpful divide persists between two worlds: commercial cloud platforms [24, 5, 9] focus on the *macro context and governance plane* (catalogs, metric definitions, verified queries, access control), whereas academic leaderboards [22, 8, 27, 25, 14, 21] optimize *micro linking and verification operators*, often confounding $20\times$ candidate budgets and differing LLM backbones.

### Overarching Research Objective

Through longitudinal failure analysis (Gen 1 → Gen 4) and strictly controlled, clean-room operator experiments, we seek to determine which deterministic grounding, relational grain-linking, semantic invariant verification, and pre-execution cost-governance operators provably reduce silent semantic errors and compute waste in Natural Language to SQL—and to evaluate how composing these operators as an open middleware layer (**Argus-SQL**) complements a production Agentic Data Cloud (empirically scoped to Clean `BIRD Mini-Dev` and live Google Cloud BigQuery + Conversational Analytics) to transition enterprise NL2SQL from a passive *System of Intelligence* into a verifiable *System of Action*.

### Three-Tier Epistemic Discipline

To ensure reviewers never conflate mathematical guarantees, empirical statistics, and architectural synthesis, every section and headline claim in this manuscript carries one of three explicit evidentiary labels:

- **`[Formal Proof]`** — Mathematically proven theorems, algorithmic properties, or deterministic safety/unit-oracle invariants.
- **`[Statistical Proof]`** — Live LLM evaluations on public benchmarks with exact two-sided paired McNemar tests [20], Holm–Bonferroni family-wise error correction [12], and 95% Wilson confidence intervals [30], explicitly reporting non-significance whenever $p \ge 0.05$.
- **`[Architectural Analysis]`** — Informed synthesis of public vendor specifications and design trade-offs not tested head-to-head across every commercial cloud platform.

**Table 1:** *Summary of the five falsifiable Research Questions (RQ1–RQ5), their assigned epistemic tier, and exact mathematical or statistical proof criteria governing this study.*

| RQ | Research Question Focus | Epistemic Tier | Exact Mathematical / Statistical Proof Criterion |
| :---: | :--- | :--- | :--- |
| **RQ1** | Evolutionary Refutation & Controlled Operator Attribution | `[Statistical Proof]` + `[Historical Autopsy]` | Clean `BIRD Mini-Dev` ($N=498$) 9-arm controlled ladder + Gen 1–2 autopsy ($N=77$, separated); McNemar, Holm–Bonferroni, 95% Wilson CIs, uncached latency. |
| **RQ2** | Defeating Silent Semantic Failures & Majority-Voting Tyranny | `[Formal Proof]` + `[Statistical Proof]` | **Theorem 1** (Lexicographic Dominance) + 48-task unit oracle + live $N=498$ Silent Failure Rate (SFR), repair yield, and Oracle-Escape rate. |
| **RQ3** | The 90.3% Semantic Ceiling & Cloud Context Emulation | `[Statistical Proof]` + `[Architectural Analysis]` | Zero-leakage LOQO/LODO emulations of Snowflake, Databricks, and Google Cloud context paradigms on Clean `BIRD Mini-Dev` + public-spec taxonomy. |
| **RQ4** | Live Agentic Data Cloud Complementarity (Google Cloud) | `[Statistical Proof]` (GCP-scoped) | 4-arm live BigQuery evaluation (`BQ-Raw`, `GCP-CA-Base`, `GCP-CA-Catalog`, `GCP-CA+Argus-MCP`) on migrated `BIRD` + `Spider 2.0-Lite`. |
| **RQ5** | The 4D System-of-Action Pareto Frontier & Cloud Cost Safety | `[Formal Proof]` + `[Statistical Proof]` | **Theorem 2** (0% mutation rate + `I13` byte ceiling) + 4D Pareto frontier (EX, uncached latency, USD/1k queries, GB scanned) + Spearman $\rho$ & Wilcoxon tests. |

### Scope Decision: Clean-Dev First

Focusing the main manuscript on Clean enterprise NL2SQL (`BIRD Mini-Dev` $N=498$ plus live BigQuery / `Spider 2.0-Lite`) sharpens the scientific arc around silent semantic errors and cloud cost governance. The modular spoken `Voice-BIRD` canonicalizer remains intact, and our completed $N=110$ stratified spoken perturbation slice is documented transparently as an extensibility note in [Appendix A](#appendix-a-preliminary-conversational--voice-bird-extensibility-note-n110). Table 1 summarizes the five falsifiable Research Questions (RQ1–RQ5) that structure the remainder of the paper.

---

## 2. Industry vs. Research Landscape: Why Two Worlds Must Converge

**Epistemic Status:** `[Architectural Analysis]` (synthesized exclusively from peer-reviewed literature, public preprints, and public vendor documentation).

### 2.1 Academic Lab Evolution (2020–2026)

Academic Text-to-SQL has progressed through three distinct waves, summarized structurally in Table 2:

1. **Schema Linking & Relational Grammars:** Early Spider-era neural models established value-to-schema alignment and graph encoding, including intermediate representations (`IRNet` [11]), relation-aware foreign-key self-attention (`RAT-SQL` [26]), cell-value anchor tagging (`BRIDGE` [19]), decoupled skeleton parsing (`RESDSQL` [17]), and classical Steiner-tree keyword join discovery (`BANKS` [1], `DISCOVER` [13]).
2. **Multi-Agent Prompting & Large-Sample Ensembles:** On `BIRD-SQL` [18], LLM pipelines leveraged Chain-of-Thought decomposition [29] and self-consistency [28] across `C3-SQL` [7], `DIN-SQL` [22], `DAIL-SQL` [8], `SuperSQL` [16], syntax-driven self-debugging [4, 27], guided multi-agent error correction (`SQL-of-Thought` [2]), locality-sensitive cell retrieval with unit-test judges (`CHESS` [25]), and large $K=20\text{–}21$ candidate ensembles with multiple-choice or preference-tuned pairwise judges (`MCS-SQL` [14], `CHASE-SQL` [21]).
3. **Automated Profiling, Grain Semantics & Cloud Cost Awareness:** Recent work tackles the realities of undocumented enterprise warehouses. Shkapenyuk et al. [23] (`AskData`, `arXiv:2505.19988`) demonstrated that automated database profiling—extracting value shapes, MinHash join resemblance, LSH literal indices, and statistical distributions—drives top-tier BIRD accuracy without hand-written oracle hints. `GrainSQL` [3] highlighted functional column grain roles (*grain keys, bridges, dimensions, measures*) to prevent aggregation fanout, while open semantic layers such as `Wren AI` [31] formalize Modeling Definition Language (MDL) business graphs. Crucially, `Spider 2.0` [15] exposed a sharp accuracy drop on real cloud dialects (BigQuery, Snowflake), and Deochake and Mukhopadhyay [6] demonstrated across 180 live BigQuery queries over a 230 GB StackOverflow dataset that execution latency correlates only weakly with bytes scanned ($r = 0.16$), proving that time-based efficiency metrics such as R-VES [18] do not protect against consumption-based cloud cost blowouts.

**Table 2:** *Architectural decomposition of published academic Text-to-SQL frameworks (`[Architectural Analysis]`). Public leaderboard results vary simultaneously in LLM backbone, prompt demonstrations, and 10–25-call candidate budgets; [Section 5](#5-phase-ii-controlled-operator-experiments-on-clean-bird-mini-dev-n498) isolates core linking, refinement, voting, and judging operators under a single controlled backbone ($K \in \{1,3\}$).*

| Published System (Public Literature) | Auto Profiling / Semantic Layer | Cell Value Index | FK / Grain Linking | Candidate Budget $K$ | Verification / Selection | Cloud Cost Dry-Run Gate | Primary Benchmark |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| C3-SQL [7] | ✗ | ✗ | Lexical | $K=10\text{–}20$ | Naive Exec. Vote | ✗ | Spider / BIRD |
| DIN-SQL [22] | ✗ | ✗ | LLM Linker | $K=1$ (4-Mod) | Generic Self-Corr. | ✗ | Spider / BIRD |
| DAIL-SQL [8] | ✗ | ✗ | Full DDL | $K=1\text{–}5$ | Masked $k$-Shot + Vote | ✗ | Spider / BIRD |
| MAC-SQL [27] | ✗ | ✗ | LLM Selector | $K=1 + \text{Ref.}$ | Syntax/Empty Refiner | ✗ | BIRD |
| MCS-SQL [14] | ✗ | Prompted | Multi-Prompt | $K=20$ | LLM Multiple-Choice | ✗ | BIRD |
| CHESS [25] | Catalog Summary | LSH / MinHash | 3-Step LLM | Multi-Unit | LLM Unit-Test Judge | ✗ | BIRD |
| CHASE-SQL [21] | ✗ | LSH + Query | Multi-Path | $K=21$ | Pairwise Judge SFT | ✗ | BIRD |
| SQL-of-Thought [2] | ✗ | ✗ | Subproblem Plan | Multi-Agent | Guided Error Taxon. | ✗ | Spider / BIRD |
| AskData [23] | Dual Prof. + Shape | MinHashLSH | 5-Var. Explore | $K=3\text{–}5$ | AST Check + Vote | ✗ | BIRD |
| GrainSQL [3] | Grain Roles | Cell Grounding | 4-Tier Grain | Multi-Path | Grain Verification | ✗ | BIRD |
| **Argus-SQL (Ours)** | **Catalog + Bounds** | **3-Gram Hier.** | **Hybrid Grain + FK** | **Adaptive $1 / 3$** | **13-Inv. + Alg. Repair** | **`I13` Dry-Run** | **BIRD + BigQuery** |

### 2.2 Commercial Cloud Data Platforms (Public Specifications)

In parallel with academic benchmarks, the three major cloud analytics platforms have converged on managed conversational NL2SQL products backed by declarative semantic governance (Table 3):

- **Snowflake Cortex Analyst [24]:** Grounds SQL synthesis in schema-level *Semantic Views* (YAML specifications declaring logical tables, dimensions, time dimensions, measures, synonyms, and explicit join relationships) augmented by a curated *Verified Query Repository* and role-based access control (RBAC).
- **Databricks AI/BI Genie [5]:** Combines *Unity Catalog Metric Views* (`CREATE VIEW ... WITH METRICS LANGUAGE YAML`, queried via dynamic `MEASURE()` semantics) with tightly scoped Genie spaces (documented best practice recommending narrow, curated table sets) and catalog lineage/column masks.
- **Google Cloud Agentic Data Cloud [10, 9]:** Unifies BigQuery, *Knowledge Catalog* context graphs, the Looker semantic layer, the managed *Conversational Analytics API* (`geminidataanalytics.googleapis.com`), the open-source *MCP Toolbox for Databases* (exposing `bigquery-conversational-analytics` with `allowedDatasets` allow-lists), and *Vertex AI Context Caching* to amortize repeated schema prompt tokens.

**Table 3:** *Side-by-side architectural synthesis of commercial cloud NL2SQL platforms from public documentation (`[Architectural Analysis]`). Live cloud evaluation in [Section 6](#6-live-google-cloud-agentic-data-cloud-protocol-rq4--rq5) is scoped empirically to Google Cloud BigQuery as an open reference testbed; this table is an architectural comparison, not an empirical cross-vendor superiority claim.*

| Platform (Public Spec.) | Semantic Layer Object | Join / Scope Mechanism | Example Grounding | Governance / Cost Plane | Open Middleware Gap |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Snowflake Cortex Analyst [24] | Semantic Views (`.sv.yaml`) | Explicit logical relationships | Verified Query Repository | Snowflake RBAC / Warehouse sizing | No open algebraic multi-engine verifier |
| Databricks AI/BI Genie [5] | Unity Catalog Metric Views | Scoped Genie spaces ($\le 5$ tables) | Curated SQL instructions | Unity Catalog lineage & masks | Manual curation per domain space |
| Google Cloud Agentic Data Cloud [10, 9] | Knowledge Catalog + Looker | Context graphs + `allowedDatasets` | CA API context + MCP Toolbox | IAM/RLS + `maximumBytesBilled` | Deterministic invariant repair & consensus |
| **Argus-SQL / Argus-MCP** | **Catalog Bounds + 3-Gram** | **Hybrid Grain + Steiner FK** | **LOQO/LODO Zero-Leak Pool** | **C-Auth / AST + `I13` Dry-Run** | **Composable MCP Verification Layer** |

#### Epistemic Boundary

Table 3 represents an `[Architectural Analysis]` grounded strictly in public vendor specifications. We make no untested empirical superiority claims over Snowflake Cortex Analyst or Databricks AI/BI Genie; instead, [Section 5](#5-phase-ii-controlled-operator-experiments-on-clean-bird-mini-dev-n498) emulates their core context abstractions under zero-leakage controls on a shared backbone (RQ3), while [Section 6](#6-live-google-cloud-agentic-data-cloud-protocol-rq4--rq5) executes live cloud complementarity tests on Google Cloud BigQuery as our open reference testbed (RQ4–RQ5).

### 2.3 The Structural Gap

Comparing Tables 2 and 3 reveals why neither world suffices in isolation. Cloud platforms own the *macro semantic and governance plane* (organizational metric definitions, verified business queries, enterprise permissions) that academic lab prompts lack; academic systems own *micro deterministic operators* (sub-millisecond value grounding, foreign-key/grain graph closure, silent-bug invariant auditing, zero-token algebraic repair, and consensus arbitration) that commercial conversational endpoints rarely expose as verifiable, formal guarantees. Bridging both requires understanding exactly how naive agentic designs fail in practice.

---

## 3. Four-Generation Evolution of Argus-SQL: Lessons Learned from Failure

**Epistemic Status:** `[Historical Autopsy]` (Phase I exploratory $N=77$ study, strictly separated from Phase II), `[Statistical Proof]` (Gen 3 $N=498$ failure triage), and `[Architectural Analysis]` (Gen 4 architectural pivot).

Rather than presenting a polished architecture *ex nihilo*, we trace four empirical generations of **Argus-SQL** (Table 4), where each architectural transition was forced by a quantitative failure autopsy.

**Table 4:** *Longitudinal four-generation evolution of **Argus-SQL**. Phase I ($N=77$ exploratory study) is strictly separated from Phase II ($N=498$ controlled Clean `BIRD Mini-Dev` benchmark).*

| Gen. | Core Architecture | Benchmark Scope | Verified Strict EX | Latency | Autopsy Finding Driving Next Gen. |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Gen 1** | 5-Layer Agentic (HyDE+RRF, JSON Planner, 10-Class Retry) | Phase I ($N=77$) | 45.45% (35/77) | 171.3 s avg | 6 failure modes; kill upfront planner & reactive retry loop |
| **Gen 2** | AskData Synthesis (MinHash, LSH, Shuffling, AST Guard) | Phase I ($N=77$) | 66.23% (51/77) | 155.5 s avg | +20.78 pp EX lift, but 155.5 s latency & voting tyranny |
| **Gen 3** | Controlled Lab + M4 (3-Gram, Grain/Steiner, 13-Inv., Repair) | Phase II ($N=498$) | 73.1% (364/498) | 30.5 s p50 | $5.1\times$ faster; exposes 90.3% (121/134) semantic ceiling |
| **Gen 4** | Composable `Argus-MCP` Middleware + BigQuery `I13` Gate | Phase C (Live GCP) | *[Pending]* | *[Pending]* | Pairs cloud business semantics with deterministic verification |

### 3.1 Gen 1 Failure Autopsy ($N=77$, Phase I Exploratory)

Our initial five-layer agentic prototype coupled Google Cloud BigQuery/SQLite execution with (1) a query router/rewriter, (2) dense HyDE embeddings fused with BM25 via Reciprocal Rank Fusion ($k=60$), (3) an upfront JSON Subproblem Decomposer inspired by planning-first multi-agent pipelines [2], (4) a single-pass dialect generator, and (5) a reactive 10-class compiler-error taxonomist allowed up to three LLM repair retries behind a deterministic AST mutation firewall and a 10 GB dry-run guard.

When evaluated on a 77-query stratified exploratory benchmark spanning all 11 `BIRD-dev` databases (7 queries per database: 33 Simple, 33 Moderate, 11 Challenging), Gen 1 experienced a severe performance cliff (Table 5): only **45.45% Strict EX (35/77)**, 12.99% compilation/VSR failures (10/77; 87.01% Valid SQL Rate), 41.56% mismatched result sets (32/77), and an unsustainable **171.3 s average latency**. Forensic trace inspection isolated six systemic failure mechanisms:

1. *Table-Level Semantic Dilution:* Compressing wide tables into single dense embeddings washed out individual column signals and literal values (e.g., matching `account` while dropping bridge table `disp` containing `type = 'OWNER'`).
2. *Upfront Planning Hallucination Trap:* Committing to a rigid JSON join/filter plan prior to execution locked the downstream generator into invalid join paths from which it could not recover.
3. *Reactive Correction Degeneration Loop:* Feeding compiler tracebacks back to the generator patched syntax symptoms while introducing silent logic bugs, completely ignored 0-row queries, and consumed 30–45 s per retry.
4. *Positional Attention Bias:* In schemas exceeding 40 columns, single-pass generation disproportionately attended to prefix columns.
5. *The Enterprise Evidence Gap:* Real warehouses lack per-query benchmark hint strings, causing hallucinated business KPIs.
6. *Evaluation Serialization Artifacts:* Naive dictionary insertion-order and `int`/`float` JSON string hashing initially generated false-negative EX hashes until replaced by order-insensitive normalized multiset hashing.

**Table 5:** *Phase I exploratory longitudinal study ($N=77$ stratified `BIRD-dev` queries across 11 databases; `[Historical Autopsy]`). Entity-Relaxed accuracy is reported strictly as a diagnostic decomposition separating projection-alias formatting divergence from logic failure—never as primary EX.*

| Phase I System | VSR | Strict EX | Diag. Relaxed | Avg Lat. |
| :--- | :---: | :---: | :---: | :---: |
| Gen 1 Proposal Baseline | 87.01% | 45.45% (35/77) | 61.04% (47/77) | 171.3 s |
| Standalone AskData [23] | **97.40%** | 62.34% (48/77) | 85.71% (66/77) | **112.4 s** |
| **Gen 2 Argus-SQL v2** | 90.91% | **66.23% (51/77)** | **87.01% (67/77)** | 155.5 s |

### 3.2 Gen 2 AskData Synthesis ($N=77$, Phase I Exploratory)

Motivated by the Gen 1 autopsy, we constructed a clean-room implementation of the automated profiling principles of Shkapenyuk et al. [23] (`AskData`, `arXiv:2505.19988`): Value Shape Profiling, $K=128$ MinHash pairwise column resemblance for undocumented join discovery, MinHashLSH character 3-shingle literal indexing, 5-variant task-aligned schema exploration, Leave-One-Database-Out (LODO) masked few-shot retrieval ($k=8$), schema column shuffling across 3 branches, proactive AST construction checks, and multiset consensus voting. On the same $N=77$ exploratory suite, Standalone AskData reached **62.34% Strict EX (48/77)**, **97.40% VSR (75/77)**, and **112.4 s** average latency (85.71% diagnostic Entity-Relaxed).

Synthesizing Gen 1's enterprise governance backbone (deterministic AST mutation firewall, RLS identity delegation, BigQuery 10 GB dry-run guard, hexagonal ports) with AskData's content-aware indexing—while permanently *decommissioning* the upfront JSON decomposer and reactive 10-class retry loop—produced **Gen 2 Argus-SQL v2**. Gen 2 raised Strict EX to **66.23% (51/77)**, a $+20.78$ percentage-point lift over Gen 1 (75.8% Simple [25/33], 69.7% Moderate [23/33], 27.3% Challenging [3/11]; 90.91% VSR), while diagnostic Entity-Relaxed breakdown reached 87.01% (67/77; 90.9% Simple, 87.9% Moderate, 72.7% Challenging), revealing that projection-alias formatting accounted for $+20.78$ points of strict divergence. Nevertheless, Gen 2 remained unsuited for interactive Systems of Action: 5-variant exploratory LLM linking kept average latency at **155.5 s**, and unweighted multiset majority voting succumbed whenever $2/3$ candidates shared a correlated dialect bug.

### 3.3 Gen 3 Controlled Lab, M4 Synthesis, & the 90.3% Semantic Ceiling ($N=498$)

To achieve rigorous operator attribution and sub-minute responsiveness, Gen 3 stripped away 5-variant LLM exploration and LODO prompt confounds, establishing a backbone-matched controlled operator ladder (`B0`–`B4`) on the full public Clean `BIRD Mini-Dev` benchmark ($N=498$, `gemini-3.7-flash`, [Section 5](#5-phase-ii-controlled-operator-experiments-on-clean-bird-mini-dev-n498)). Replacing multi-round exploratory linking with a deterministic character 3-gram value index, FK-discounted Steiner/grain schema closure, complexity-gated $K \in \{1,3\}$ batch synthesis, 13-invariant semantic verification, and zero-token algebraic repair lifted Clean EX to **73.1% (364/498)** while slashing median latency $5.1\times$ to **30.5 s**.

Most importantly, full-split failure triage ([Section 5.3](#53-rq2-silent-failure-dominance-zero-token-repair--the-903-semantic-ceiling)) uncovered an unexpected scientific boundary: out of 134 remaining Clean errors, only 13 (9.7%) triggered any structural or dialect invariant (including the single empty-result value-drift error on QID 529), while **121 / 134 (90.3%)** were `UNFLAGGED_LOGIC_OR_AGGREGATION_DRIFT`—syntax-valid, invariant-clean queries returning plausible non-empty rows that disagreed with implicit business-logic conventions. Concurrently, an internal code audit exposed two experimental confounds in the Gen 3 harness—(i) `thinkingBudget` asymmetry (`0` on `B0`/`B0+` vs. $\ge 2048$ on `B1`–`Argus`) and (ii) in-memory SHA-256 prompt-cache latency compression on repeated prompts—leading directly to our Step 0 telemetry fixes and pending Phase A closure arms ([Section 5](#5-phase-ii-controlled-operator-experiments-on-clean-bird-mini-dev-n498)).

### 3.4 Gen 4 Architectural Decision: Composable MCP Verification Middleware

The 90.3% unflagged semantic ceiling yields a clear architectural conclusion (`[Architectural Analysis]`): purely algorithmic schema linkers and dialect verifiers cannot invent private organizational KPI definitions that never appear in raw DDL. Conversely, cloud platforms already host those business semantics in governed catalogs, metric views, and conversational APIs [24, 5, 9], yet lack provable deterministic verification and scan-cost repair middleware. Gen 4 therefore repositions **Argus-SQL** not as a rival standalone warehouse agent, but as a **composable, model-agnostic Model Context Protocol (MCP) grounding, invariant-repair, and dry-run cost-governance layer (`Argus-MCP`)** layered cleanly over an Agentic Data Cloud ([Section 6](#6-live-google-cloud-agentic-data-cloud-protocol-rq4--rq5)).

---

## 4. Formal Architecture & Provable Guarantees of Argus-SQL

**Epistemic Status:** `[Formal Proof]` (hexagonal domain specification, Theorems 1–2, and 48-task deterministic mechanism verification oracle).

### 4.1 Hexagonal Domain Ports (M4 Synthesized Architecture)

We formalize an NL2SQL translation over schema graph $\mathcal{S} = (\mathcal{T}, \mathcal{E}_{\text{FK}})$, database instance $\mathcal{D}$, optional catalog/external context $e$, and utterance $u$ as a four-stage hexagonal pipeline:

$$
\hat{q} = \mathcal{V}_{\text{arb}}\!\Big( \mathcal{G}_{\text{syn}}\!\big( \mathcal{L}_{\text{link}}(\mathcal{S}, \mathcal{D}, \mathcal{C}_{\text{int}}(u, e)) \big), \, \mathcal{D} \Big), \tag{1}
$$

implemented in our M4 synthesized clean-room architecture through five decoupled pure-domain ports separated from outer LLM and database I/O adapters:

1. **Intent Canonicalizer ($\mathcal{C}_{\text{int}}$).** A single-pass token Finite State Machine paired with an Aho–Corasick multi-pattern matcher normalizes surface punctuation, identifiers attested in $e$, and optional spoken ASR disfluencies ([Appendix A](#appendix-a-preliminary-conversational--voice-bird-extensibility-note-n110)), extracts candidate entity and code spans $E(u)$, estimates target projection arity $\hat{a}$ (detecting single-column `calculation =` formula locks and multi-sentence directives), and assigns a complexity tier $\tau(u,e) \in \{\textsc{Simple}, \textsc{Moderate}, \textsc{Challenging}\}$.

2. **Enterprise Catalog Manager (`EnterpriseCatalogManager`).** Unifies offline statistical `MIN..MAX` temporal and numeric domain profiling, merged CSV codebook descriptions, Vertex AI Context Cache manifest generation, and an offline hierarchy-aware character 3-gram inverted cell index (bounded to $M_{\max}=500$ distinct non-null `TEXT` values per column over a read-only connection, stripping distractor `*_legacy` tables). For each query span $s \in E(u)$ and normalized cell $v$ sharing at least one boundary-padded trigram in $G_3(v)$, similarity blends Jaccard overlap $J_3$ with Gestalt sequence similarity $\rho_{\text{seq}}$:

$$
\text{Sim}(s, v) = \begin{cases} 1.0, & \tilde{s} = \tilde{v}, \\ \max\big(0.86, \rho_{\text{seq}}(\tilde{s}, \tilde{v})\big), & \text{pref}(\tilde{s}, \tilde{v}), \\ 0.45\, J_3(\tilde{s}, \tilde{v}) + 0.55\, \rho_{\text{seq}}(\tilde{s}, \tilde{v}), & \text{else.} \end{cases} \tag{2}
$$

   To suppress geographic and mirror shadowing, non-exact prefix hits on identifier qualifiers are blocked, and high-cardinality columns ($\ge 250$ distinct values, e.g., `City`) are suppressed whenever the exact literal matches a low-cardinality hierarchy column ($\le 120$ distinct values, e.g., `County`) whose noun is absent from $u$.

3. **Hybrid Grain-Aware Schema Linker (`HybridGrainLinker`).** Synthesizes `BRIDGE` anchor-literal grounding [19], `GrainSQL`'s four-tier functional column role taxonomy (`GRAIN_KEY`, `GRAIN_BRIDGE`, `DIMENSION`, `MEASURE`) [3], and Steiner-tree foreign-key closure [1, 13, 26]. Each column $(T,c)$ is scored via

$$
S(T, c) = S_{\text{lex}}(u, T, c) + 1.35\, S_{\text{ev}}(e, c) + 1.65\, S_{\text{val}}(T, c), \tag{3}
$$

   with compound sub-word tokenization, a $0.10\times$ seed discount on surrogate foreign keys (`*_id`) belonging to lexically unmentioned tables in M4 `HybridGrainLinker` (tightened from $0.25\times$ in legacy `fk_schema_linker.py` to curb star-schema explosion), orphan-table pruning ($d_{\text{FK}}(T)=0$ subsets), all-pairs BFS shortest-path FK closure including many-to-many association bridges, and 100% column retention on tables with $\le 50$ columns alongside `MIN..MAX` domain `range:` comments.

4. **Complexity-Gated Synthesis ($\mathcal{G}_{\text{syn}}$) & Multi-Tier Refinement (`MultiTierRefinementEngine`).** Simple, evidence-free lookups route to a $K=1$ fast path (`formula_defensive`), whereas Moderate/Challenging tasks dispatch $K=3$ structurally orthogonal strategies (`decomposed_cot`, `formula_defensive`, `skeleton_minimal`) concurrently in one batch request. Candidate outcomes pass through a 4-tier refinement hierarchy:
   - **Tier 1** applies deterministic zero-token algebraic AST repairs ($<1\text{ ms}$, $0$ LLM tokens)—rewriting uncast divisions across `SELECT`/`ORDER BY` to `CAST(lhs AS REAL) / NULLIF(rhs, 0)` (SQLite) or `SAFE_DIVIDE(lhs, rhs)` (BigQuery) while preserving quoted slashes (`'Free/Reduced'`), injecting outer-scope `IS NOT NULL` / `NULLS LAST` guards on ascending `LIMIT` extrema, wrapping sub-day timestamp columns in `DATE(col)` on bare `'YYYY-MM-DD'` predicates, and rewriting display-name `GROUP BY` clauses onto unique entity join keys;
   - **Tier 2** applies profile-guided grounded literal substitution strictly on empty or all-`NULL` outcomes;
   - **Tier 3** deduplicates 1-to-many entity listing fanouts via `SELECT DISTINCT`; and
   - **Tier 4** escalates at most once to a diagnostic LLM repair pass if and only if zero error-free candidates remain.

5. **Thirteen Local Semantic Invariants, Cloud Scan-Cost Gate, & `HierarchicalHybridArbiter`.** Every candidate $q_i$ and execution outcome $o_i$ is audited by `semantic_verifier.py` against thirteen deterministic local dialect and relational invariants:
   - (I1) `EXECUTION_ERROR`
   - (I2) `EMPTY_RESULT_ANOMALY`
   - (I3) `ALL_NULL_RESULT_ANOMALY`
   - (I4) `INTEGER_DIVISION_TRUNCATION`
   - (I5) `UNFILTERED_NULL_ASC_LIMIT`
   - (I6) `PROJECTION_ARITY_DRIFT`
   - (I7) `JOIN_FANOUT_DUPLICATES`
   - (I8) `LEFT_JOIN_FILTERED_RATIO`
   - (I9) `BOOLEAN_AVG_FOR_COUNT`
   - (I10) `NON_KEY_ENTITY_GROUPING`
   - (I11) `TIMESTAMP_BARE_DATE_COMPARISON`
   - (I12) `MISSING_WINDOW_RANK`
   - (I13a) `ABBREVIATED_SURROGATE_NAME` (flagging short display-code columns substituted for canonical entity names across joins)

   On cloud warehouses (`cloud_gcp`/`mcp`), these local SQLite/relational checks are paired with the dedicated pre-execution BigQuery scan-cost invariant `I13_UNPARTITIONED_FULL_SCAN` (triggering whenever a query references a partitioned table without a sound partition-pruning predicate above the configured byte threshold or exceeds hard ceiling $B_{\max}$). The `HierarchicalHybridArbiter` collapses origin-repaired lineage duplicates, applies multiplicative grain-compatibility auditing (penalizing ungrouped additive `SUM`/`AVG` over multi-table joins and Cartesian cross-joins), selects the winning result cluster via lexicographic invariant-weighted consensus with zero-issue fast-path gating, and exposes the verification and repair layer as a standard JSON-RPC 2.0 MCP server (`ArgusMCPGuardrailMiddleware`) exporting four tools: `argus_verify_sql`, `argus_repair_sql`, `argus_dry_run_cost_check`, and `argus_ground_literals`.

### 4.2 Formal Theoretical Guarantees `[Formal Proof]`

> **Definition 1 (Lineage-Deduplicated Equivalence Clusters & Lexicographic Consensus Key).**  
> Let $\mathcal{Q} = \{q_1, \dots, q_K\}$ ($K \ge 1$) be an ensemble of candidate SQL queries with sandbox execution outcomes $\{o_1, \dots, o_K\}$, where each candidate $i$ incurs $n_{\mathrm{err}}(i) \in \mathbb{Z}_{\ge 0}$ `ERROR`-level invariant violations and $n_{\mathrm{warn}}(i) \in \mathbb{Z}_{\ge 0}$ `WARNING`-level violations. Partition $\mathcal{Q}$ into execution-signature equivalence clusters $\mathcal{C}_r = \{i \in \{1,\dots,K\} : \mathrm{sig}(o_i) = r\}$. Define the shared base invariant weight (`compute_candidate_weight`, noting that failed execution also triggers I1 with $n_{\mathrm{err}}(i) \ge 1$)
>
> $$
> w_{\mathrm{inv}}(i) = \begin{cases} 0, & \text{if } o_i \text{ failed execution}, \\ \gamma_{\mathrm{err}}^{\,n_{\mathrm{err}}(i)} \, \gamma_{\mathrm{warn}}^{\,n_{\mathrm{warn}}(i)}, & \text{otherwise}, \end{cases} \tag{4}
> $$
>
> with $\gamma_{\mathrm{err}}, \gamma_{\mathrm{warn}} \in (0, 1)$ (canonical defaults $\gamma_{\mathrm{err}} = 0.18$, $\gamma_{\mathrm{warn}} = 0.48$). Set effective weight $w(i) = w_{\mathrm{inv}}(i)$ in Gen 3 (`consensus_arbiter.py`) and $w(i) = w_{\mathrm{inv}}(i)\cdot(0.97 + 0.03\,g(i))$ in M4 (`HierarchicalHybridArbiter`), where $g(i) \in [0, 1]$ is the deterministic GrainSQL compatibility score (preserving $w(i) = 0$ on execution failure). Within each cluster $\mathcal{C}_r$, collapse candidates by originating strategy lineage (`_origin_strategy`) to the highest-ranked representative $i^*(o) \in \mathcal{C}_r$ per distinct lineage $o \in \mathcal{O}(\mathcal{C}_r)$, preventing derived repairs from inflating vote counts. Let $\mathcal{S}_{\mathrm{clean}}(\mathcal{C}_r) = \{o \in \mathcal{O}(\mathcal{C}_r) : o_{i^*(o)} \text{ succeeded} \wedge n_{\mathrm{err}}(i^*(o)) = n_{\mathrm{warn}}(i^*(o)) = 0\}$ be the set of strictly issue-free lineages. For diversity bonus $\beta_{\mathrm{div}} \ge 0$ (default $0.15$), define the cluster score
>
> $$
> \mathrm{Score}(\mathcal{C}_r) = \sum_{o \in \mathcal{O}(\mathcal{C}_r)} w\!\big(i^*(o)\big) + \beta_{\mathrm{div}} \max\!\big(0,\, |\mathcal{S}_{\mathrm{clean}}(\mathcal{C}_r)| - 1\big), \tag{5}
> $$
>
> (capped at $1.50$ in M4 without altering ordering below $1.50$), and rank clusters lexicographically under $\prec_{\mathrm{lex}}$ by
>
> $$
> \Phi(\mathcal{C}_r) = \Big(\mathbb{I}\big[\exists\, i \in \mathcal{C}_r : o_i \text{ succeeded} \wedge n_{\mathrm{err}}(i) = 0\big], \; \mathrm{Score}(\mathcal{C}_r)\Big). \tag{6}
> $$

> **Theorem 1 (Lexicographic Invariant-Weighted Consensus Dominance).**  
> Under Definition 1, for both Gen 3 (`consensus_arbiter.py`) and M4 (`HierarchicalHybridArbiter`), for every ensemble size $K \ge 1$, every error penalty $\gamma_{\mathrm{err}} \in (0, 1)$, and every $\beta_{\mathrm{div}} \ge 0$:
>
> - **(a) Strict Error-Cluster Exclusion:** Let $\mathcal{C}_r$ be any cluster containing at least one error-free executing candidate ($\exists\, i \in \mathcal{C}_r : o_i \text{ succeeded} \wedge n_{\mathrm{err}}(i) = 0$), and let $\mathcal{C}_{r'}$ be any error-only cluster ($\forall\, j \in \mathcal{C}_{r'} : \neg o_j\text{ succeeded} \vee n_{\mathrm{err}}(j) \ge 1$). Then $\Phi(\mathcal{C}_{r'}) \prec_{\mathrm{lex}} \Phi(\mathcal{C}_r)$ holds unconditionally—even when $|\mathcal{C}_{r'}| = K - 1$ and $|\mathcal{C}_r| = 1$.
> - **(b) Bounded Warning-Majority Resistance:** With canonical parameters $\gamma_{\mathrm{warn}} = 0.48$ and $\beta_{\mathrm{div}} = 0.15$ at $K \le 3$, any singleton cluster $\mathcal{C}_r = \{i^*\}$ whose member is completely issue-free ($n_{\mathrm{err}}(i^*) = n_{\mathrm{warn}}(i^*) = 0$) strictly outranks any two-lineage cluster $\mathcal{C}_{r'}$ whose representative lineages $\{j_1, j_2\}$ are error-free yet each carry at least one warning ($n_{\mathrm{warn}}(j_1), n_{\mathrm{warn}}(j_2) \ge 1$)—unconditionally in both Gen 3 and M4, and without triggering M4's selective LLM dispute pass.

*Proof.* For part (a), because $\mathcal{C}_r$ contains at least one executing candidate $i$ with $n_{\mathrm{err}}(i) = 0$, the leading coordinate of $\Phi(\mathcal{C}_r)$ evaluates to $\phi_1(\mathcal{C}_r) = 1$, whereas every $j \in \mathcal{C}_{r'}$ either fails execution or satisfies $n_{\mathrm{err}}(j) \ge 1$, giving $\phi_1(\mathcal{C}_{r'}) = 0$. Since $0 < 1$ strictly in the leading component of $\prec_{\mathrm{lex}}$, $\Phi(\mathcal{C}_{r'}) \prec_{\mathrm{lex}} \Phi(\mathcal{C}_r)$ holds for all $K \ge 1$ regardless of $|\mathcal{C}_{r'}|$, $\gamma_{\mathrm{err}} \in (0, 1)$, $g(\cdot)$, or $\mathrm{Score}(\mathcal{C}_{r'})$. (Under a non-lexicographic weighted sum alone, $m > \gamma_{\mathrm{err}}^{-1}$ erroneous lineages would eventually outvote one clean candidate; the lexicographic indicator eliminates that threshold completely.)

For part (b), both $\mathcal{C}_r$ and $\mathcal{C}_{r'}$ contain error-free executing candidates, so $\phi_1(\mathcal{C}_r) = \phi_1(\mathcal{C}_{r'}) = 1$ and ranking reduces to $\mathrm{Score}(\cdot)$. For the strictly issue-free singleton $\mathcal{C}_r = \{i^*\}$, $w_{\mathrm{inv}}(i^*) = \gamma_{\mathrm{err}}^0 \gamma_{\mathrm{warn}}^0 = 1.00$ and $|\mathcal{S}_{\mathrm{clean}}(\mathcal{C}_r)| = 1$. Hence $\mathrm{Score}(\mathcal{C}_r) = 1.00$ in Gen 3 and $\mathrm{Score}(\mathcal{C}_r) = 0.97 + 0.03\,g(i^*) \ge 0.97$ in M4 even in the worst case $g(i^*) = 0$ (reaching $1.00$ when grain-clean). Conversely, for $\mathcal{C}_{r'}$ with warning-flagged lineage representatives $j_1, j_2$ ($n_{\mathrm{warn}}(j_1), n_{\mathrm{warn}}(j_2) \ge 1$), zero-issue gating forces $|\mathcal{S}_{\mathrm{clean}}(\mathcal{C}_{r'})| = 0$, so the diversity bonus is $\beta_{\mathrm{div}} \max(0, 0 - 1) = 0$. Because $0.97 + 0.03\,g(j_k) \le 1.00$ for all $g(j_k) \in [0, 1]$, both arbiters satisfy $w(j_k) \le w_{\mathrm{inv}}(j_k) = \gamma_{\mathrm{warn}}^{\,n_{\mathrm{warn}}(j_k)} \le \gamma_{\mathrm{warn}} = 0.48$, yielding

$$
\mathrm{Score}(\mathcal{C}_{r'}) = w(j_1) + w(j_2) \le \gamma_{\mathrm{warn}}^{\,n_{\mathrm{warn}}(j_1)} + \gamma_{\mathrm{warn}}^{\,n_{\mathrm{warn}}(j_2)} \le 2\gamma_{\mathrm{warn}} = 0.96 < 0.97 \le \mathrm{Score}(\mathcal{C}_r) < 1.50,
$$

so $\Phi(\mathcal{C}_{r'}) \prec_{\mathrm{lex}} \Phi(\mathcal{C}_r)$ holds unconditionally in both arbiters. Finally, in M4 (`HierarchicalHybridArbiter`), because $\mathcal{C}_r$ is the unique cluster containing an issue-free candidate (`issue_free_cluster_count` $= 1 < 2$), zero-issue fast-path gating returns $\mathcal{C}_r$ deterministically without invoking selective LLM dispute arbitration. $\blacksquare$

> **Corollary 1 (Oracle-Escape via Zero-Token Algebraic Repair).**  
> Any pure selection operator $\mathcal{S}_{\mathrm{sel}} : \mathcal{Q} \to \mathcal{Q}$ (including unweighted majority vote `B3` and execution-preview LLM judges `B4`) has accuracy bounded above by $\mathrm{Oracle}@K(\mathcal{Q}) = \mathbb{I}[\exists\, q \in \mathcal{Q} : \mathrm{EX}(q) = 1]$. Composing a deterministic algebraic rewrite operator $\mathcal{R}_{\mathrm{alg}}$ before arbitration evaluates $\mathcal{V}_{\mathrm{arb}}(\mathcal{Q} \cup \mathcal{R}_{\mathrm{alg}}(\mathcal{Q}))$, strictly permitting $\mathrm{EX}(\hat{q}) = 1$ even when $\mathrm{Oracle}@K(\mathcal{Q}) = 0$ whenever a broken candidate differs from a valid query by a repairable invariant (I4, I5, I7, I10, I11, or cloud `I13`).

> **Theorem 2 (Deterministic Execution Safety & Cloud Scan-Cost Ceiling).**  
> Let $\mathcal{E}_{\mathrm{SQLite}}$ denote the `SQLiteReadOnlySandbox` and $\mathcal{E}_{\mathrm{BQ}}$ denote the `BigQueryReadOnlySandbox` governed by policy $(B_{\max}, \mathcal{P}_{\mathrm{part}}, \tau_{\mathrm{part}})$ where $B_{\max} > 0$ is the hard byte ceiling, $\mathcal{P}_{\mathrm{part}}$ is the set of declared partitioned table-column pairs, and $\tau_{\mathrm{part}} \ge 0$ is `partition_scan_threshold_bytes` (default $0$). Then for any untrusted LLM-generated string $q$:
>
> - **(a) Zero State-Mutation Probability:** Neither $\mathcal{E}_{\mathrm{SQLite}}$ nor $\mathcal{E}_{\mathrm{BQ}}$ can execute a state-mutating DDL, DML, or multi-statement payload ($P(\text{mutation}) = 0$).
> - **(b) Hard Pre-Execution Billing Ceiling:** Every query executed live on $\mathcal{E}_{\mathrm{BQ}}$ satisfies $\mathrm{bytes}_{\mathrm{billed}}(q) \le B_{\max}$, bounding worst-case per-query on-demand scan cost by $(B_{\max} / 2^{40}) \cdot C_{\mathrm{TiB}}$ (at $B_{\max} = 10\text{ GiB}$ and public pricing $C_{\mathrm{TiB}} = \$6.25/\mathrm{TiB}$, $\le \$0.0611$/query), and any query triggering `I13_UNPARTITIONED_FULL_SCAN` with `total_bytes_processed` $> \tau_{\mathrm{part}}$ is intercepted prior to compute billing.

*Proof.* For part (a), on $\mathcal{E}_{\mathrm{SQLite}}$, the database connection is opened with RFC 8089 read-only URI flag `mode=ro` (OS/kernel-level write rejection), gated by a literal-aware single-statement `SELECT`/`WITH` validator (`_validate_single_readonly_select`), and locked by a C-level `sqlite3_set_authorizer` callback enforcing a closed *action-code allow-list* (`SQLITE_SELECT`, `SQLITE_READ`, `SQLITE_FUNCTION`, `SQLITE_RECURSIVE`) paired with a side-effect and memory-bomb *function deny-list* (`_BLOCKED_FUNCTIONS`: `load_extension`, `fts3_tokenizer`, `writefile`, `readfile`, `edit`, `randomblob`, `zeroblob`)—returning `SQLITE_DENY` for all mutation, schema, attachment, `PRAGMA`, and blocked-function actions at statement-preparation time—while `set_progress_handler` enforces a hard VM opcode timeout. On $\mathcal{E}_{\mathrm{BQ}}$, prior to any network submission, `assert_bigquery_read_only(q)` strips SQL comments and quoted string literals in a single pass and raises `BigQueryMutationBlockedError` on any multi-statement semicolon chain, unclosed literal/comment, non-`SELECT` entrypoint, or DDL/DML/procedural token (`INSERT`, `UPDATE`, `DELETE`, `DROP`, `ALTER`, `CREATE`, `MERGE`, `TRUNCATE`, `GRANT`, `REVOKE`, `EXPORT`, `LOAD`, `COPY`, `CALL`, `EXECUTE`, `BEGIN`, `DECLARE`, `SET`, `SYSTEM`). Because both gates fail closed before query execution, $P(\text{mutation}) = 0$.

For part (b), $\mathcal{E}_{\mathrm{BQ}}$ enforces a two-stage invariant protocol: (1) every read-only candidate first submits a BigQuery REST v2 `jobs.insert` request (`POST .../jobs`) with `configuration.dryRun=True` and `useLegacySql=False`, incurring zero compute billing while returning exact engine-estimated `total_bytes_processed` ($\mathrm{bytes}_{\mathrm{dry}}(q)$) and referenced tables; if $\mathrm{bytes}_{\mathrm{dry}}(q) > B_{\max}$ or if `detect_unpartitioned_full_scan` flags a table $(T, c_{\mathrm{part}}) \in \mathcal{P}_{\mathrm{part}}$ under guard enforcement with $\mathrm{bytes}_{\mathrm{dry}}(q) > \tau_{\mathrm{part}}$—where static pruning analysis parses top-level boolean `OR`/`AND` predicates soundly inside `WHERE`/`ON` clauses, requiring *every* top-level `OR` disjunct (and at least one `AND` conjunct) to constrain $c_{\mathrm{part}}$ or `_PARTITIONDATE`/`_PARTITIONTIME`—execution aborts locally with `BigQueryCostCeilingError`; (2) any live `jobs.insert` additionally passes server-side `maximumBytesBilled` $= B_{\max}$, guaranteeing that even under concurrent table growth between dry-run and execution, BigQuery's query engine refuses to bill above $B_{\max}$. $\blacksquare$

### 4.3 Deterministic Mechanism Verification Oracle ($N=48$) `[Formal Proof]`

**Critical Epistemic Labeling:** Tables 6 and 7 report a **Deterministic Mechanism Verification Suite (Formal Unit Oracle)** driven by `SchemaGuidedDiagnosticSynthesizer` over three clean-room multi-table SQLite schemas (`schools_mini`, `finance_mini`, `clinical_mini`; 24 Clean and 24 spoken-perturbed unit cases injecting orphan legacy tables, opaque FK bridge tables, integer truncation, ascending `NULL` extrema, and dirty literals). *We explicitly treat these 100.0% unit scores strictly as deterministic mechanism soundness checks confirming Theorem 1 and Corollary 1 in $< 10\text{ ms}$—never as live LLM empirical SOTA.*

**Table 6:** *Controlled diagnostic evaluation on Mini-BIRD (24 clean relational queries) and Voice-BIRD (24 spoken ASR-perturbed utterances) across controlled backbone-matched operator baselines (B0–B4) and Argus-SQL (Deterministic Mechanism Unit Oracle; non-LLM).*

| System / Configuration | Simple EX | Mod. EX | Chall. EX | Clean EX (%) | Clean R-VES | Voice EX (%) | Mean Tokens |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `B0_RawDDL` | 75.0 | 37.5 | 0.0 | 37.5 | 37.5 | 16.7 | 644 |
| `B0+_EnrichedMDDL` | 75.0 | 37.5 | 0.0 | 37.5 | 37.5 | 16.7 | 659 |
| `B1_LexicalCoT` | 100.0 | 25.0 | 0.0 | 41.7 | 41.7 | 25.0 | 841 |
| `B2_ExecRefiner` | 100.0 | 37.5 | 0.0 | 45.8 | 45.8 | 25.0 | 843 |
| `B3_ValueMajorityVote` | 100.0 | 62.5 | 0.0 | 54.2 | 54.2 | 41.7 | 2436 |
| `B4_LLMJudge` | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 70.8 | 2656 |
| Legacy Argus-SQL | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 2193 |
| Synthesized Argus-SQL | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 2111 |

**Table 7:** *Leave-one-out component ablation study of Argus-SQL across Clean and Voice-BIRD diagnostic splits, isolating each module's impact on Execution Accuracy (EX), R-VES, and prompt token budget (Deterministic Mechanism Unit Oracle; non-LLM).*

| System / Configuration | Simple EX | Mod. EX | Chall. EX | Clean EX (%) | Clean R-VES | Voice EX (%) | Mean Tokens |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Argus-SQL** | **100.0** | **100.0** | **100.0** | **100.0** | **100.0** | **100.0** | 2193 |
| w/o Voice Canonicalizer | 100.0 | 100.0 | 87.5 | 95.8 | 95.8 | 70.8 | 2418 |
| w/o 3-Gram Value Grounding | 100.0 | 75.0 | 50.0 | 75.0 | 75.0 | 62.5 | 2188 |
| w/o Steiner FK Closure | 100.0 | 62.5 | 50.0 | 70.8 | 70.8 | 70.8 | 2366 |
| w/o Semantic Verifier & Repair | 100.0 | 62.5 | 0.0 | 54.2 | 54.2 | 54.2 | 2193 |
| w/o Adaptive Fast-Path (Fixed K=3) | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 2436 |

Table 6 isolates each operator failure mechanism deterministically: Raw DDL (`B0`) and Metadata-Enriched DDL (`B0+`) stall at 37.5% Clean EX (644/659 tokens) due to unpruned legacy orphan tables; `B1_LexicalCoT` removes simple distractors (100.0% Simple) but drops lexically opaque bridge tables (25.0% Mod.); `B2_ExecRefiner` restores multi-hop joins (45.8% Clean) yet ignores silent SQLite integer truncation and `NULL` extrema; `B3_ValueMajorityVote` collapses to 0.0% Challenging EX (54.2% Clean, 2,436 tokens) when $2/3$ non-defensive strategies outvote the single valid query (demonstrating majority-voting tyranny); and `B4_LLMJudge` resolves Clean disagreements (100.0% Clean, 2,656 tokens) yet drops to 70.8% on perturbed utterances whenever $0/3$ raw candidates succeed ($\mathrm{Oracle}@3 = 0\%$, illustrating Corollary 1). Both **Legacy Argus-SQL** (2,193 tokens, 4.06 ms Clean p50 / 8.16 ms p95) and **Synthesized Argus-SQL (M4)** (2,111 tokens—$-13.3\%$ vs. `B3` and $-20.5\%$ vs. `B4`—at 4.81 ms Clean p50 / 8.65 ms p95) reach 100.0% unit verification across all 48 cases. Leave-one-out ablations (Table 7) confirm every operator is load-bearing: removing Semantic Verification & Repair drops Clean/Voice verification by $-45.8$ points (54.2%), removing Steiner FK Closure drops $-29.2$ points (70.8%), removing 3-Gram Value Grounding drops $-25.0$ Clean / $-37.5$ Voice points, removing Voice Canonicalization drops $-4.2$ Clean / $-29.2$ Voice points, and removing Adaptive Fast-Path inflates tokens (2,436 vs. 2,193) at identical accuracy.

Companion deterministic component micro-benchmarks over the same 48-task unit oracle confirm the individual M4 operator selections: character 3-gram indexing achieves 100.0% value grounding in 0.24 ms versus 70.8% for exact hash maps; profiled `MIN..MAX` bounds reach 100.0% versus 87.5% for unbounded schemas; invariant-weighted and grain-compatibility verification achieve 100.0% at 0.01 ms and 0 extra tokens versus 54.2% for unweighted majority voting; and `MultiTierRefinementEngine` reaches 75.0% recovery in 0.14 ms at 0 tokens versus 54.2% for standalone algebraic repair and 8.3% for syntactic-only refiners (`B2`/`MAC-SQL`).

---

## 5. Phase II Controlled Operator Experiments on Clean BIRD Mini-Dev ($N=498$)

**Epistemic Status:** `[Statistical Proof]` (completed live `gemini-3.7-flash` runs on full Clean `BIRD Mini-Dev`, $N=498$, commit `e782c0362d10`, SHA-256 `202ed6841b022fe8...`; pending closure arms explicitly marked *[Pending Live Execution]*).

### 5.1 Controlled Operator Ladder & Audit-Corrected Rigor

To attribute accuracy gains without confounding LLM backbones or $20\times$ multi-agent call budgets, we evaluate seven live, backbone-matched systems (`gemini-3.7-flash`, $K \in \{1, 3\}$) across all **$N=498$ Clean queries** (148 Simple, 248 Moderate, 102 Challenging) spanning the 11 official public `BIRD Mini-Dev` SQLite databases [18]:

- **`B0_RawDDL` ($K=1$):** Un-enriched `CREATE TABLE` DDL only (column types and PK/FK constraints; zero inline comments).
- **`B0+_EnrichedMDDL` ($K=1$):** Full DDL augmented with offline `MIN..MAX` `range:`, SQLite `examples:`, and CSV codebook annotations.
- **`B1_LexicalCoT` ($K=1$):** Deterministic lexical pruning (no cell index or FK closure) + single-pass decomposed CoT.
- **`B2_ExecRefiner` ($K=1$ + $\le 1$ repair):** FK-closed linking + bounded SQLite syntax/empty-result LLM refiner (`MAC-SQL`-style [27]).
- **`B3_ValueMajorityVote` ($K=3$):** Character 3-gram cell grounding + FK-closed linking + unweighted execution self-consistency voting [28].
- **`B4_LLMJudge` ($K=3$ + Judge):** Identical candidate pool to `B3` plus an `MCS-SQL`/`CHESS`-style execution-preview LLM judge whenever $\ge 2$ clusters form [14, 25].
- **`Argus-SQL` (Gen 3, adaptive $K \in \{1,3\}$):** Full linking, 3-gram value index, 13-invariant verifier, zero-token algebraic repair, and lexicographic consensus.

Metrics follow official BIRD-SQL definitions [18] plus strict inferential statistics: Execution Accuracy (**EX %**) with 95% Wilson confidence intervals [30], Reward-based Valid Efficiency Score (**R-VES**), **Silent Failure Rate (SFR)** $= \frac{\text{count}(\text{silent wrong})}{\text{count}(\text{all wrong})}$, and two-sided exact paired McNemar binomial $p$-values [20] adjusted via Holm–Bonferroni across $m=6$ pairwise comparisons [12].

#### Transparent Instrumentation Audit Disclosure

A pre-publication audit of our evaluation client exposed two subtle experimental confounds in the completed Gen 3 bundle: (1) *Reasoning-Budget Asymmetry:* zero-shot baselines `B0_RawDDL` and `B0+_EnrichedMDDL` executed with `thinkingBudget=0`, whereas `B1`–`B4` and `Argus-SQL` executed with `thinkingBudget` $\ge 2048$, partially confounding model-side reasoning tokens with system-side operators; and (2) *SHA-256 Cache Latency Distortion:* in-memory prompt deduplication served repeated prompt digests in $\sim 0\text{ ms}$, under-counting observed wall-clock p50 for `B4_LLMJudge` (which shares `B3`'s $K=3$ prompts) and for canonicalized `Voice-BIRD` runs ([Appendix A](#appendix-a-preliminary-conversational--voice-bird-extensibility-note-n110)). Rather than obscuring these confounds, Table 8 reports the verified completed $N=498$ Clean numbers transparently with explicit notes, and defines two pending Phase A closure arms—**`B0+_EnrichedMDDL_Think`** (`thinkingBudget=2048`) and **`Synthesized Argus-SQL (M4)`**—instrumented to emit `uncached_llm_latency_ms`, `local_middleware_ms`, `cache_hit_count`, and raw-candidate `Oracle-Escape` telemetry.

**Table 8:** *Phase II controlled operator evaluation on the full public Clean `BIRD Mini-Dev` benchmark ($N=498$: 148 Simple, 248 Moderate, 102 Challenging; `gemini-3.7-flash`; `[Statistical Proof]`). Completed rows come verbatim from SHA-256-verified bundle `202ed6841b022fe8` (commit `e782c0362d10`). Paired exact McNemar $p$-values and 6-way Holm–Bonferroni adjusted $p$-values compare each baseline against Gen 3 `Argus-SQL` (discordant wins:losses shown as $b:c$). Phase A closure arms isolating `thinkingBudget=2048` and M4 synthesis are explicitly marked [Pending].*

| System / Controlled Arm (Clean `BIRD Mini-Dev`, $N=498$) | Simple EX | Mod. EX | Chall. EX | Clean EX % (95% Wilson CI) | R-VES | SFR (%) | Obs. p50 / p95 (s) | Mean Tok. | McNemar $p$ ($b:c$ vs. Argus) | Holm $p$ ($m=6$) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `B0_RawDDL` ($T=0, K=1$)† | 81.8 | 65.7 | 55.9 | 68.5 [64.3, 72.4] | 67.7 | 89.8 | 10.7 / 59.9 | 1,953 | **$1.17 \times 10^{-4}$** (29:6) | **$7.01 \times 10^{-4}$** |
| `B0+_EnrichedMDDL` ($T=0, K=1$)† | 85.1 | 68.5 | 57.8 | 71.3 [67.2, 75.1] | 70.4 | 97.2 | 8.5 / 28.0 | 3,888 | 0.064 (14:5, NS) | 0.176 (NS) |
| `B1_LexicalCoT` ($T \ge 2048, K=1$) | 82.4 | 68.2 | 61.8 | 71.1 [67.0, 74.9] | 69.8 | 95.8 | 10.1 / 38.5 | 3,975 | 0.041\* (15:5) | 0.176 (NS) |
| `B2_ExecRefiner` ($T \ge 2048, K=1+\text{R}$) | 83.1 | 69.0 | 59.8 | 71.3 [67.2, 75.1] | 70.3 | 99.3 | 12.8 / 52.9 | 4,073 | 0.035\* (12:3) | 0.176 (NS) |
| `B3_ValueMajorityVote` ($T \ge 2048, K=3$) | 84.5 | 70.2 | 58.8 | 72.1 [68.0, 75.8] | 71.4 | 97.8 | 39.9 / 114.9 | 11,864 | 0.227 (8:3, NS) | 0.227 (NS) |
| `B4_LLMJudge` ($T \ge 2048, K=3+\text{J}$)‡ | 83.1 | 70.2 | 57.8 | 71.5 [67.4, 75.3] | 70.3 | 97.9 | 35.9 / 106.2 | 12,106 | 0.057 (11:3, NS) | 0.176 (NS) |
| **`Argus-SQL` (Gen 3, Adaptive $1/3$)** | **85.1** | **70.6** | **61.8** | **73.1 [69.0, 76.8]** | **72.3** | 99.3 | 30.5 / 109.5 | 11,934 | — | — |
| `B0+_EnrichedMDDL_Think` ($T=2048, K=1$) | *[Pending]* | *[Pending]* | *[Pending]* | *[Pending]* | *[Pending]* | *[Pending]* | *[Pending]* | *[Pending]* | *[Pending]* | *[Pending]* |
| **`Synthesized Argus-SQL (M4)`** ($T=2048$) | *[Pending]* | *[Pending]* | *[Pending]* | *[Pending]* | *[Pending]* | *[Pending]* | *[Pending]* | *[Pending]* | *[Pending]* | *[Pending]* |

> † Executed with `thinkingBudget=0`; `B0+_EnrichedMDDL_Think` isolates model reasoning lift.  
> ‡ Observed p50 reflects SHA-256 prompt cache reuse from `B3`.  
> \* Nominal $p < 0.05$, not significant after 6-way Holm–Bonferroni correction (NS = non-significant).

### 5.2 RQ1: Controlled Operator Attribution on Clean BIRD Mini-Dev

Table 8 yields four rigorous empirical findings (`[Statistical Proof]`):

1. **Top Overall Clean EX & R-VES:** **Argus-SQL** ranks highest among all seven live systems at **73.1% Clean EX (364/498, 95% CI [69.0, 76.8])** and **72.3 R-VES**, achieving the strongest score in every difficulty tier (85.1% Simple, 70.6% Moderate, 61.8% Challenging) and cutting median latency by 23.4% relative to `B3_ValueMajorityVote` (30.5 s vs. 39.9 s) via complexity-gated $K=1$ fast-path routing on simple lookups.
2. **Offline Schema Profiling Is a High-Leverage, Low-Cost Operator:** Adding statistical `MIN..MAX` bounds, cell examples, and codebook comments alone (`B0+_EnrichedMDDL` vs. `B0_RawDDL`) lifts Clean EX by **+2.8 points** (71.3% vs. 68.5%; 25 vs. 11 discordant wins, exact McNemar $p = 0.029$) while slashing empty-result value drift by 75% ($16 \to 4$) and lowering median latency (8.5 s vs. 10.7 s).
3. **Honest Significance Boundary Across Controlled Arms:** **Argus-SQL**'s $+4.6$-point gain over `B0_RawDDL` (29 wins vs. 6 losses) is highly significant both before ($p = 1.17 \times 10^{-4}$) and after 6-way Holm–Bonferroni correction ($p = 7.01 \times 10^{-4}$). Paired gains over `B1_LexicalCoT` (71.1%, 15:5, $p = 0.041$) and `B2_ExecRefiner` (71.3%, 12:3, $p = 0.035$) reach nominal significance ($p < 0.05$) but do *not* survive conservative 6-way Holm adjustment ($p = 0.176$). Crucially, differences versus **`B0+_EnrichedMDDL`** (71.3%, 14:5, $p = 0.064$), **`B4_LLMJudge`** (71.5%, 11:3, $p = 0.057$), and **`B3_ValueMajorityVote`** (72.1%, 8:3, $p = 0.227$) are **not statistically significant** at $N=498$.
4. **Extra LLM Judges Underperform Deterministic Consensus:** Notably, `B4_LLMJudge` scores *below* unweighted `B3_ValueMajorityVote` (71.5% vs. 72.1%; 70.3 vs. 71.4 R-VES) while consuming more tokens (12,106 vs. 11,864), reinforcing that an ungrounded LLM preview selector is vulnerable to plausible-looking wrong rows.

Per-database accuracy for **Argus-SQL** across the 11 databases reveals stark domain-semantic dispersion: clean structural schemas reach **96.2%** (`superhero`, 52 tasks) and **85.4%** (`student_club`, 48), followed by `european_football_2` (76.5%, 51), `codebase_community` (73.5%, 49), `card_games` (71.2%, 52), `debit_card_specializing` (70.0%, 30), `financial` (70.0%, 30), `toxicology` (70.0%, 40), and `formula_1` (66.7%, 66), whereas business-formula-dense domains fall to **60.0%** (`thrombosis_prediction`, 50) and **56.7%** (`california_schools`, 30).

### 5.3 RQ2: Silent Failure Dominance, Zero-Token Repair, & the 90.3% Semantic Ceiling

Three empirical observations from the $N=498$ Clean telemetry directly answer RQ2 (`[Statistical Proof]`):

- **Silent Failures Dominate Modern Enterprise NL2SQL.** Across all seven live arms, Silent Failure Rate (SFR) ranges from **89.8%** (`B0_RawDDL`: 141/157) to **99.3%** (`B2_ExecRefiner`: 142/143; `Argus-SQL`: 133/134). Execution-guided syntax/empty refinement (`B2`) reduces empty-result errors from 16 to 1, yet leaves 142 silent errors intact because runtime exceptions almost never fire on modern frontier models.
- **Zero-Token Repair Yield vs. Rare LLM Escalation.** In **Argus-SQL**'s $N=498$ Clean run, deterministic zero-token algebraic repair produced the winning candidate on 30 tasks (18 from `decomposed_cot`, 8 from `skeleton_minimal`, 4 from `formula_defensive`), achieving 22/30 (73.3%) exact EX match with zero extra LLM calls; diagnostic LLM repair (Tier 4) escalated on only **2 / 498 tasks (0.4%)** (1/2 EX match). Across all 44 tasks invoking any repair path (`was_repaired=True`), 29/44 (65.9%) succeeded. Measuring exact *Oracle-Escape* (where $0/K$ pre-repair raw candidates matched gold EX) requires logging pre-repair raw candidate outcomes, which is enabled in Step 0 for the pending Phase A closure run.
- **The 90.3% Residual Semantic Ceiling.** Table 9 decomposes all 134 remaining Clean failures of **Argus-SQL** verbatim from our triage report. Only **13 / 134 (9.7%)** triggered any structural or dialect invariant (`PROJECTION_ARITY_DRIFT`, `EMPTY_RESULT_ANOMALY`, `LEFT_JOIN_FILTERED_RATIO`, `NON_KEY_ENTITY_GROUPING`, or `UNFILTERED_NULL_ASC_LIMIT`). An overwhelming **121 / 134 (90.3%)** were `UNFLAGGED_LOGIC_OR_AGGREGATION_DRIFT`: syntactically clean, invariant-free queries returning non-empty rows whose business semantics diverged from benchmark conventions. Sanitized traces on `california_schools` illustrate this ceiling concretely: adding an unrequested `RANK()` projection (QID 17), applying `GROUP BY / HAVING AVG(...)` when gold filtered row-level scores (QID 25), choosing `OR` versus `AND` over school open/close date ranges (QID 27), or nesting a partitioned `RANK()` filter in the wrong order relative to a `Virtual = 'F'` predicate (QID 41). No dialect-level invariant can infer these organizational conventions from raw DDL alone.

**Table 9:** *Ranked failure decomposition of all 134 Clean `BIRD Mini-Dev` errors ($N=498$) for Gen 3 **Argus-SQL** (`[Statistical Proof]`, verbatim from verified triage report).*

| Rank | Failure Sub-Signature | Count | Share |
| :---: | :--- | :---: | :---: |
| 1 | `UNFLAGGED_LOGIC_OR_AGGREGATION_DRIFT` | **121** | **90.3%** |
| 2 | `INVARIANT_FLAGGED:PROJECTION_ARITY_DRIFT` | 6 | 4.5% |
| 3 | `INVARIANT_FLAGGED:EMPTY_RESULT_ANOMALY` (silent) | 3 | 2.2% |
| 4 | `EMPTY_PREDICTED_RESULT` (QID 529, `card_games`) | 1 | 0.7% |
| 5 | `INVARIANT_FLAGGED:LEFT_JOIN_FILTERED_RATIO` | 1 | 0.7% |
| 6 | `INVARIANT_FLAGGED:NON_KEY_ENTITY_GROUPING` | 1 | 0.7% |
| 7 | `INVARIANT_FLAGGED:UNFILTERED_NULL_ASC_LIMIT` | 1 | 0.7% |
| | **Total Clean Failures (134 / 498; EX = 73.1%)** | **134** | **100.0%** |

### 5.4 RQ3: Zero-Leakage Cloud-Context Emulation Protocol

**Epistemic Status:** `[Architectural Analysis]` (abstraction mapping) and `[Statistical Proof]` (experimental protocol; live execution pending).

To test how much of the 90.3% residual semantic ceiling can be closed by commercial cloud context abstractions without confounding vendor platforms or leaking test gold queries, Phase B evaluates four controlled, backbone-matched pipelines (`gemini-3.7-flash`, identical read-only sandbox and uncached latency telemetry) over Clean `BIRD Mini-Dev`:

1. **`P_Snowflake_SemanticYAML`:** Emulates Snowflake Cortex Analyst [24] via auto-synthesized logical semantic YAML (dimensions, measures, synonyms) paired with a *strictly zero-leakage* Leave-One-Question-Out / Leave-One-Database-Out (`LOQO`/`LODO`) `ZeroLeakageVerifiedQueryStore` that raises a hard `DataLeakageViolationError` if any retrieved demonstration shares the target `question_id` or normalized question text.
2. **`P_Databricks_GrainViews`:** Emulates Databricks AI/BI Genie spaces and Unity Catalog Metric Views [5] via `HybridGrainLinker` strictly scoped to $\le 5$ tables/views with explicit grain join constraints and measure/dimension roles.
3. **`P_Google_KnowledgeCatalog`:** Emulates Google Cloud's Knowledge Catalog + Vertex Context Cache [9] via full `EnterpriseCatalogManager` profiling (`MIN..MAX` bounds, 3-gram cell grounding, CSV descriptions, cache manifest) with diverse $K=3$ synthesis and invariant consensus *excluding* Tier 1–3 repair so Phase B isolates catalog grounding from algebraic repair.
4. **`Synthesized Argus-SQL (M4 + Cloud Context)`:** Combines cloud-catalog context with `MultiTierRefinementEngine` and `HierarchicalHybridArbiter`.

Table 10 specifies the Phase B evaluation matrix; all numeric fields await live execution and carry explicit *[Pending]* markers.

**Table 10:** *Phase B zero-leakage cloud-context emulation protocol on Clean `BIRD Mini-Dev` (RQ3; `[Statistical Proof]` protocol). Zero numbers are fabricated prior to live execution.*

| Controlled Emulation Arm | Cloud Paradigm Isolated (Zero-Leakage) | Clean EX % | 95% CI | Residual 90.3% Cluster Closure | SFR (%) | Uncached p50 (s) | Holm $p$ vs. `B0+`(T) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `P_Snowflake_SemanticYAML` | Logical YAML + LOQO/LODO verified queries | *[Pending Live Execution]* | *[Pending]* | *[Pending]* | *[Pending]* | *[Pending]* | *[Pending]* |
| `P_Databricks_GrainViews` | Grain-typed $\le 5$-table scoped views | *[Pending Live Execution]* | *[Pending]* | *[Pending]* | *[Pending]* | *[Pending]* | *[Pending]* |
| `P_Google_KnowledgeCatalog` | Catalog bounds + 3-gram + $K=3$ (no repair) | *[Pending Live Execution]* | *[Pending]* | *[Pending]* | *[Pending]* | *[Pending]* | *[Pending]* |
| **`Synthesized Argus-SQL (M4+Ctx)`** | Full cloud context + Tier 1–4 + consensus | *[Pending Live Execution]* | *[Pending]* | *[Pending]* | *[Pending]* | *[Pending]* | *[Pending]* |

---

## 6. Live Google Cloud Agentic Data Cloud Protocol (RQ4 & RQ5)

**Epistemic Status:** `[Formal Proof]` (Theorem 2 safety/cost guarantees) and `[Statistical Proof]` (experimental protocol scoped to Google Cloud BigQuery; live runs pending).

#### Platform Scope Boundary

Live cloud validation in Phase C is scoped empirically to **Google Cloud BigQuery** and the public **Conversational Analytics API** (`geminidataanalytics.googleapis.com`) [9] as an accessible, open reference testbed for an Agentic Data Cloud. Generalization to Snowflake Cortex Analyst and Databricks AI/BI Genie remains an architectural hypothesis (`[Architectural Analysis]`) reserved for future multi-cloud experiments.

### 6.1 Dual Public BigQuery Workloads

Phase C evaluates two complementary clean-room public workloads inside `BigQueryReadOnlySandbox`:

1. **Cross-Engine Parity Slice (`BIRD Mini-Dev` on BigQuery):** All 11 public `BIRD Mini-Dev` databases materialized in BigQuery, starting with the $N=110$ stratified Clean slice (scaling to $N=498$) paired with execution-verified GoogleSQL gold queries, measuring cross-dialect transfer from SQLite to GoogleSQL.
2. **Enterprise Complexity & Scan-Cost Slice (`Spider 2.0-Lite` BigQuery [15]):** Public BigQuery enterprise tasks (50–100 instances loaded via `spider2-lite.jsonl`) spanning wide, nested, and partitioned public datasets where unguarded full scans incur measurable gigabyte-to-terabyte billing costs.

### 6.2 RQ4: Four-Arm Live Complementarity Protocol

Table 11 defines the four-arm live BigQuery experiment isolating Google Cloud's native Agentic Data Cloud stack from the incremental lift of layering **Argus-SQL** as deterministic MCP middleware:

- **`BQ-Raw`:** `gemini-3.7-flash` prompted solely with raw BigQuery `INFORMATION_SCHEMA` DDL.
- **`GCP-CA-Base`:** Public Conversational Analytics API (`:chat`) over raw BigQuery table references with empty catalog instructions.
- **`GCP-CA-Catalog`:** Conversational Analytics API enriched with Knowledge Catalog descriptions, `MIN..MAX` bounds, and verified query context.
- **`GCP-CA + Argus-MCP`:** Wraps `GCP-CA-Catalog` inside `ArgusMCPGuardrailMiddleware` (JSON-RPC 2.0), applying pre-flight read-only mutation checks, zero-token GoogleSQL algebraic repair (`SAFE_DIVIDE`, ascending `NULLS LAST`, `DATE(ts)` wrapping), and `I13_UNPARTITIONED_FULL_SCAN` partition-guard injection and dry-run byte-ceiling enforcement before execution.

**Table 11:** *Phase C live Google Cloud BigQuery complementarity protocol (RQ4; `[Statistical Proof]` protocol + Theorem 2 `[Formal Proof]` safety guarantees).*

| Live BigQuery Arm | Middleware / Context Stack | BIRD-BQ EX % (95% CI) | Spider 2.0-Lite BQ EX % | SFR (%) | Mutation Rate (Theorem 2) | Holm $p$ vs. `BQ-Raw` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `BQ-Raw` | Raw `INFORMATION_SCHEMA` + Gemini | *[Pending Live Execution]* | *[Pending]* | *[Pending]* | 0.0% (Sandbox) | — |
| `GCP-CA-Base` | Conversational Analytics API (raw tables) | *[Pending Live Execution]* | *[Pending]* | *[Pending]* | 0.0% (Sandbox) | *[Pending]* |
| `GCP-CA-Catalog` | CA API + Knowledge Catalog + verified ctx. | *[Pending Live Execution]* | *[Pending]* | *[Pending]* | 0.0% (Sandbox) | *[Pending]* |
| **`GCP-CA + Argus-MCP`** | CA API + Catalog + `Argus-MCP` + `I13` gate | *[Pending Live Execution]* | *[Pending]* | *[Pending]* | **0.0% (Proven)** | *[Pending]* |

### 6.3 RQ5: The 4D System-of-Action Pareto Frontier & Cloud Cost Safety

Following Deochake and Mukhopadhyay's finding that query latency and bytes scanned are weakly coupled ($r = 0.16$) [6], a production System of Action must optimize a **four-dimensional Pareto frontier**: maximizing Execution Accuracy ($\mathrm{EX}$) while jointly minimizing (i) true uncached p50 latency, (ii) total unit cost per 1,000 queries ($C_{1\text{k}}$), and (iii) mean BigQuery gigabytes scanned ($\bar{B}_{\mathrm{GB}}$). Using public Vertex AI token rates ($c_{\mathrm{in}}, c_{\mathrm{out}}$ per $10^6$ tokens), Vertex AI Context Caching discount fraction $\delta_{\mathrm{cache}} \in [0, 1)$, and public BigQuery on-demand scan billing ($C_{\mathrm{TiB}} = \$6.25/\mathrm{TiB}$), total unit economics per 1,000 queries are modeled transparently as

$$
C_{1\text{k}} = 1000 \Bigg[ \frac{(1 - \delta_{\mathrm{cache}})\bar{T}_{\mathrm{in}} c_{\mathrm{in}} + \bar{T}_{\mathrm{out}} c_{\mathrm{out}}}{10^6} + \frac{\bar{B}_{\mathrm{GB}}}{1024} \cdot C_{\mathrm{TiB}} \Bigg]. \tag{7}
$$

Phase C computes exact 4D non-dominated sorting across all arms, tests latency–bytes coupling via Spearman's rank correlation $\rho(\text{latency}, \text{bytes})$, and applies paired Wilcoxon signed-rank tests on $\bar{B}_{\mathrm{GB}}$, uncached latency, and $C_{1\text{k}}$ with versus without `I13_UNPARTITIONED_FULL_SCAN` (Table 12).

**Table 12:** *Phase C four-dimensional System-of-Action Pareto frontier protocol (RQ5; `[Statistical Proof]` protocol + Theorem 2 hard ceiling $\le B_{\max}$).*

| System / Cloud Arm | Clean EX % | Uncached p50 / p95 Lat. (s) | Mean Tokens | Cache Savings | Mean / p95 GB Scanned | Total Cost (USD / 1k q) | 4D Pareto Optimal? |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `BQ-Raw` | *[Pending]* | *[Pending]* | *[Pending]* | 0% | *[Pending]* | *[Pending]* | *[Pending]* |
| `GCP-CA-Base` | *[Pending]* | *[Pending]* | *[Pending]* | *[Pending]* | *[Pending]* | *[Pending]* | *[Pending]* |
| `GCP-CA-Catalog` (No Cache) | *[Pending]* | *[Pending]* | *[Pending]* | 0% | *[Pending]* | *[Pending]* | *[Pending]* |
| `GCP-CA-Catalog` (Context Cache) | *[Pending]* | *[Pending]* | *[Pending]* | *[Pending]* | *[Pending]* | *[Pending]* | *[Pending]* |
| **`GCP-CA + Argus-MCP` (`I13` Active)** | *[Pending]* | *[Pending]* | *[Pending]* | *[Pending]* | **$\le B_{\max}$ (Thm. 2)** | *[Pending]* | *[Pending]* |

---

## 7. Threats to Validity, Honest Limitations & Future Work

**Epistemic Status:** `[Architectural Analysis]`.

- **Platform Scope Boundary.** Our live cloud complementarity protocol ([Section 6](#6-live-google-cloud-agentic-data-cloud-protocol-rq4--rq5)) runs exclusively on Google Cloud BigQuery and the public Conversational Analytics API. While Phase B emulates Snowflake Semantic YAML and Databricks grain-scoped views under zero-leakage controls on a matched backbone, live head-to-head execution on commercial Snowflake and Databricks deployments remains future work.
- **Single-Backbone Sensitivity & Reasoning Confound.** All completed Phase II live results use `gemini-3.7-flash`, and the completed Gen 3 bundle ran `B0`/`B0+` with `thinkingBudget=0` versus $\ge 2048$ for `B1`–`Argus`. Closing this confound requires our pending `B0+_EnrichedMDDL_Think` arm, and establishing cross-family generality requires stratified sensitivity runs on an additional frontier or open-weight model family.
- **Statistical Power & Multiple Comparisons.** At $N=498$, 1–2 percentage-point spreads among strong $K=3$ systems (`B3` 72.1% vs. `Argus-SQL` 73.1%, $p=0.227$) are statistically underpowered, and nominal $p < 0.05$ edges against `B1` and `B2` do not survive 6-way Holm–Bonferroni correction. Reporting exact adjusted $p$-values prevents overstating small benchmark margins and clarifies why tackling the 90.3% semantic ceiling matters far more than micro-tuning SQLite syntax heuristics.
- **Under-Specified Intent vs. Silent Selection.** When a natural language question is genuinely ambiguous across multiple enterprise KPIs (*e.g.*, *"top performing regions"* across revenue, margin, and retention), silently executing any consensus cluster is unsafe for a System of Action. Extending `HierarchicalHybridArbiter` with entropy-triggered clarifying questions whenever top-ranked clusters diverge without invariant violations is a high-priority direction.
- **Deferred Full Spoken Modality.** Full $N=498$ spoken `Voice-BIRD` evaluation is deferred to Phase III to maintain a tight Clean enterprise focus. The Stage 1 canonicalizer remains modular and ready without architectural rework, and our completed $N=110$ stratified spoken slice is documented with full cache-latency caveats in [Appendix A](#appendix-a-preliminary-conversational--voice-bird-extensibility-note-n110).

---

## 8. Conclusion

Transitioning enterprise NL2SQL from human-inspected *Systems of Intelligence* to autonomous *Systems of Action* requires confronting two uncomfortable empirical truths uncovered across four generations of **Argus-SQL**. First, our Phase I failure autopsy ($N=77$, $45.45\% \to 66.23\%$ Strict EX) proved that heavy upfront logical planners and reactive compiler-error retry loops induce catastrophic latency (171.3 s) and cascading hallucinations, whereas content-aware profiling and deterministic execution guardrails drive durable gains. Second, our controlled, backbone-matched evaluation over the full Clean `BIRD Mini-Dev` benchmark ($N=498$, `gemini-3.7-flash`) proved both that **Argus-SQL** achieves the highest Clean EX (73.1%, 72.3 R-VES; $p = 1.17 \times 10^{-4}$ vs. Raw DDL, Holm $p = 7.01 \times 10^{-4}$) *and* that 89.8%–99.3% of all live errors are silent non-empty mismatches—with 121/134 (90.3%) of **Argus-SQL**'s residual errors stemming from unflagged business-logic drift beyond the reach of raw DDL.

By pairing mathematically proven verification guarantees (**Theorem 1**: Lexicographic Invariant-Weighted Consensus Dominance; **Theorem 2**: Deterministic Read-Only Mutation Interception and BigQuery `dry_run` Scan-Cost Ceiling via `I13_UNPARTITIONED_FULL_SCAN`) with composable MCP middleware (`Argus-MCP`), **Argus-SQL** charts a principled path for combining commercial Agentic Data Cloud business semantics with formally verifiable, low-latency deterministic execution safety.

---

## Appendix A. Preliminary Conversational / Voice-BIRD Extensibility Note ($N=110$)

**Epistemic Status:** `[Statistical Proof]` (completed $N=110$ stratified Clean + spoken `Voice-BIRD` slice from bundle `c196f5e`, `gemini-3.7-flash`; full $N=498$ Voice deferred to Phase III).

**Table 13:** *Live BIRD-SQL evaluation using `gemini-3.7-flash` (stratified $N=110$ Clean and spoken `Voice-BIRD` slice).*

| System / Configuration | Simple EX | Mod. EX | Chall. EX | Clean EX (%) | Clean R-VES | Voice EX (%) | Mean Tokens |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Raw DDL | 81.1 | 73.0 | 58.3 | 70.9 | 71.6 | 69.1 | 1926 |
| Metadata-Enriched DDL | 81.1 | 75.7 | 61.1 | 72.7 | 73.0 | 73.6 | 3647 |
| Lexical-Pruning CoT | 83.8 | 75.7 | 58.3 | 72.7 | 73.6 | 70.9 | 3632 |
| Execution-Guided Refiner | 83.8 | 81.1 | 55.6 | 73.6 | 73.6 | 70.9 | 2889 |
| Value-Grounded Majority Vote | 81.1 | 86.5 | 63.9 | 77.3 | 78.0 | 74.5 | 11416 |
| Execution-Preview LLM Judge | 83.8 | 86.5 | 58.3 | 76.4 | 77.0 | 72.7 | 11783 |
| **Argus-SQL** | **86.5** | **81.1** | **58.3** | **75.5** | **76.8** | **77.3** | 11914 |

Although the main manuscript prioritizes Clean enterprise NL2SQL, **Argus-SQL**'s Stage 1 intent canonicalizer ($\mathcal{C}_{\text{int}}$) and deterministic `Voice-BIRD` ASR perturbation harness (injecting spoken fillers, stutters, spoken cardinals, lowercase multi-sentence drift, and colloquial shorthands) remain modular and pluggable via CLI flags. Table 13 reports our completed stratified $N=110$ live slice (10 tasks per database across all 11 `BIRD Mini-Dev` databases: 37 Simple, 37 Moderate, 36 Challenging; 1,540 total pipeline runs across 7 systems $\times$ 220 Clean/Voice queries).

On spoken `Voice-BIRD`, **Argus-SQL** ranked **#1 of 7 systems** at **77.3% Voice EX (85/110, 78.0 Voice R-VES)**, exhibiting zero Clean-to-Voice degradation ($+1.8$ points above its 75.5% Clean EX on the same 110 tasks) and achieving statistically significant Voice gains over Raw DDL (69.1%, exact McNemar $p = 0.022$) as well as Lexical-Pruning CoT and Execution-Guided Refiner (70.9%, $p = 0.039$), while outperforming Execution-Preview LLM Judge (72.7%, 5:0 wins, $p = 0.0625$), Metadata-Enriched DDL (73.6%), and Value-Grounded Majority Vote (74.5%). On Clean text at $N=110$, no pairwise gap among top systems reached significance ($p \ge 0.227$).

#### Transparency Caveats

Two limitations govern Table 13: (1) full $N=498$ spoken `Voice-BIRD` execution was paused after completing `B0`–`B1` ($N=498$) and partial `B2` ($N=55$) when we scoped the primary manuscript to Clean Dev, so full-split spoken validation awaits Phase III; and (2) in the preliminary $N=110$ bundle, **Argus-SQL**'s observed Voice wall-clock p50 (360.3 ms) was heavily compressed by in-memory SHA-256 prompt-cache hits whenever Stage 1 canonicalized a spoken utterance into the exact Clean prompt already cached in the same process. That measurement artifact directly motivated Step 0's separation of `uncached_llm_latency_ms`, `local_middleware_ms`, and `cache_hit_count` across all pending Phase A–C runs.

---

## References

1. Gaurav Bhalotia, Arvind Hulgeri, Carsten Nakhe, Soumen Chakrabarti, and S. Sudarshan. *Keyword Searching and Browsing in Databases using BANKS.* Proceedings of the 18th International Conference on Data Engineering (ICDE), pp. 431–440, 2002.
2. Saumya Chaturvedi, Aman Chadha, and Laurent Bindschaedler. *SQL-of-Thought: Multi-agentic Text-to-SQL with Guided Error Correction.* NeurIPS 2025 Workshop on Deep Learning for Code (DL4C), arXiv preprint `arXiv:2509.00581`, 2025.
3. Sarim Chaudhry and Purdue University Contributors. *GrainSQL: Grain-Aware Schema Linking and Verification on the BIRD-SQL Benchmark.* BIRD-SQL Public Execution Leaderboard Entry, https://bird-bench.github.io/, 2025.
4. Xinyun Chen, Maxwell Lin, Nathanael Schärli, and Denny Zhou. *Teaching Large Language Models to Self-Debug.* International Conference on Learning Representations (ICLR), 2024.
5. Databricks Inc. *Databricks AI/BI Genie and Unity Catalog Metric Views.* Public Technical Documentation, https://docs.databricks.com/aws/en/genie/, 2025.
6. Saurabh Deochake and Debajyoti Mukhopadhyay. *Cost-Aware Text-to-SQL: An Empirical Study of Cloud Compute Costs for LLM-Generated Queries.* arXiv preprint `arXiv:2512.22364`, 2025.
7. Xuemei Dong, Chao Zhang, Yuhang Ge, Yuren Mao, Yunjun Gao, Lu Chen, Jinshu Lin, and Dongfang Lou. *C3: Zero-Shot Text-to-SQL with ChatGPT.* arXiv preprint `arXiv:2307.07306`, 2023.
8. Dawei Gao, Haibin Wang, Yaliang Li, Xiuyu Sun, Yichen Qian, Bolin Ding, and Jingren Zhou. *Text-to-SQL Empowered by Large Language Models: A Benchmark Evaluation.* Proceedings of the VLDB Endowment, 17(5):1132–1145, 2024.
9. Google Cloud. *Conversational Analytics API, Knowledge Catalog, and MCP Toolbox for Databases.* Public Technical Documentation, https://cloud.google.com/gemini/docs/conversational-analytics-api/overview, 2025.
10. Google Cloud. *The Agentic Data Cloud: Powering a System of Action.* Google Cloud Next 2026 Keynote and Technical Architecture Overview, https://cloud.google.com/blog/products/data-analytics, 2026.
11. Jiaqi Guo, Zecheng Zhan, Yan Gao, Yan Xiao, Jian-Guang Lou, Ting Liu, and Dongmei Zhang. *Towards Complex Text-to-SQL in Cross-Domain Database with Intermediate Representation.* Proceedings of the 57th Annual Meeting of the Association for Computational Linguistics (ACL), pp. 4524–4535, 2019.
12. Sture Holm. *A Simple Sequentially Rejective Multiple Test Procedure.* Scandinavian Journal of Statistics, 6(2):65–70, 1979.
13. Vagelis Hristidis and Yannis Papakonstantinou. *DISCOVER: Keyword Search in Relational Databases.* Proceedings of the 28th International Conference on Very Large Data Bases (VLDB), pp. 670–681, 2002.
14. Dongjun Lee, Choongwon Park, Jaehyuk Kim, and Heesoo Park. *MCS-SQL: Leveraging Multiple Prompts and Multiple-Choice Selection for Text-to-SQL Generation.* Proceedings of the 31st International Conference on Computational Linguistics (COLING), 2025.
15. Fangyu Lei, Jixuan Chen, Yuxiao Ye, Ruisheng Cao, Dongchan Shin, Hongjin Su, Zhaoqing Suo, Hongcheng Gao, Wenjing Hu, Pengcheng Yin, Victor Zhong, Caiming Xiong, Ruoxi Sun, Qian Liu, Sida Wang, and Tao Yu. *Spider 2.0: Evaluating Language Models on Real-World Enterprise Text-to-SQL Workflows.* International Conference on Learning Representations (ICLR), Oral Presentation, 2025.
16. Boyan Li, Yuyu Luo, Chengliang Chai, Guoliang Li, and Nan Tang. *Dawn of Natural Language to SQL: Are We Fully Ready?* Proceedings of the VLDB Endowment, 17(11):3318–3331, 2024.
17. Haoyang Li, Jing Zhang, Cuiping Li, and Hong Chen. *RESDSQL: Decoupling Schema Linking and Skeleton Parsing for Text-to-SQL.* Proceedings of the AAAI Conference on Artificial Intelligence (AAAI), 37:13067–13075, 2023.
18. Jinyang Li, Binyuan Hui, Ge Qu, Jiaxi Yang, Binhua Li, Bowen Li, Bailin Wang, Binyuan Qin, Ruiying Geng, Nan Huo, et al. *Can LLM Already Serve as a Database Interface? A BIg Bench for Large-Scale Database Grounded Text-to-SQLs.* Advances in Neural Information Processing Systems (NeurIPS), 36:42330–42357, 2023.
19. Xi Victoria Lin, Richard Socher, and Caiming Xiong. *Bridging Textual and Tabular Data for Cross-Domain Text-to-SQL Semantic Parsing.* Findings of the Association for Computational Linguistics: EMNLP 2020, pp. 4870–4888, 2020.
20. Quinn McNemar. *Note on the Sampling Error of the Difference Between Correlated Proportions or Percentages.* Psychometrika, 12(2):153–157, 1947.
21. Mohammadreza Pourreza, Hailong Li, Ruoxi Sun, Yeounoh Chung, Shayan Talaei, Gaurav Tarlok Kakkar, Yu Gan, Amin Saberi, Fatma Ozcan, and Sercan O. Arik. *CHASE-SQL: Multi-Path Reasoning and Preference Optimized Candidate Selection in Text-to-SQL.* International Conference on Learning Representations (ICLR), 2025.
22. Mohammadreza Pourreza and Davood Rafiei. *DIN-SQL: Decomposed In-Context Learning of Text-to-SQL with Self-Correction.* Advances in Neural Information Processing Systems (NeurIPS), 36:36339–36348, 2023.
23. Vladislav Shkapenyuk, Divesh Srivastava, Theodore Johnson, and Parisa Ghane. *Automatic Metadata Extraction for Text-to-SQL.* arXiv preprint `arXiv:2505.19988`, 2025.
24. Snowflake Inc. *Snowflake Cortex Analyst and Semantic Views Specification.* Public Technical Documentation, https://docs.snowflake.com/en/user-guide/snowflake-cortex/cortex-analyst, 2025.
25. Shayan Talaei, Mohammadreza Pourreza, Yu-Chen Chang, Azalia Mirhoseini, and Amin Saberi. *CHESS: Contextual Harnessing for Efficient SQL Synthesis.* arXiv preprint `arXiv:2405.16755`, 2024.
26. Bailin Wang, Richard Shin, Xiaodong Liu, Oleksandr Polozov, and Matthew Richardson. *RAT-SQL: Relation-Aware Schema Encoding and Linking for Text-to-SQL.* Proceedings of the 58th Annual Meeting of the Association for Computational Linguistics (ACL), pp. 7567–7578, 2020.
27. Bing Wang, Changyu Ren, Jian Yang, Xinnian Liang, Jiaqi Bai, Linzheng Chai, Zhao Yan, Qian-Wen Zhang, Di Yin, Xing Sun, and Zhoujun Li. *MAC-SQL: A Multi-Agent Collaborative Framework for Text-to-SQL.* Proceedings of the 31st International Conference on Computational Linguistics (COLING), 2025.
28. Xuezhi Wang, Jason Wei, Dale Schuurmans, Quoc Le, Ed Chi, Sharan Narang, Aakanksha Chowdhery, and Denny Zhou. *Self-Consistency Improves Chain of Thought Reasoning in Language Models.* International Conference on Learning Representations (ICLR), 2023.
29. Jason Wei, Xuezhi Wang, Dale Schuurmans, Maarten Bosma, Brian Ichter, Fei Xia, Ed Chi, Quoc Le, and Denny Zhou. *Chain-of-Thought Prompting Elicits Reasoning in Large Language Models.* Advances in Neural Information Processing Systems (NeurIPS), 35:24824–24837, 2022.
30. Edwin B. Wilson. *Probable Inference, the Law of Succession, and Statistical Inference.* Journal of the American Statistical Association, 22(158):209–212, 1927.
31. Wren AI Contributors. *Wren AI: Open-Source GenBI and Modeling Definition Language (MDL) Semantic Layer.* Public Open-Source Specification and Repository, https://github.com/Canner/WrenAI, 2025.
32. Tao Yu, Rui Zhang, Kai Yang, Michihiro Yasunaga, Dongxu Wang, Zifan Li, James Ma, Irene Li, Qingning Yao, Shanelle Roman, et al. *Spider: A Large-Scale Human-Labeled Dataset for Complex and Cross-Domain Semantic Parsing and Text-to-SQL Task.* Proceedings of the 2018 Conference on Empirical Methods in Natural Language Processing (EMNLP), pp. 3911–3921, 2018.
