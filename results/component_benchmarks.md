# Empirical Component Benchmark Results: BIRD-SQL Comparative Evaluation

**Status**: Experimental Benchmark Matrix  
**Evaluation Backing**: Clean-Room Stratified BIRD Micro-Suite (Clean & Voice)  
**Execution Sandbox**: SQLite Read-Only Sandbox (mode=ro, C-Authorizer, Step Limits)  

---

## Component: Schema Linking

Controlled comparative evaluation of 5 Schema Linking paradigms on BIRD benchmark tasks.

| Algorithmic Variant | EX Accuracy (%) | p50 Latency (ms) | Mean Tokens | Successful / Total |
| :--- | :---: | :---: | :---: | :---: |
| **AskData (MinHash & Profiles)** | 77.1% | 0.08 ms | 87.6 | 37 / 48 |
| **GrainSQL (4-Tier Grain Linking)** | 77.1% | 0.11 ms | 86.4 | 37 / 48 |
| **Wren-SQL (Semantic Graph)** | 77.1% | 0.03 ms | 78.0 | 37 / 48 |
| **BRIDGE (Anchor Text Tagging)** | 70.8% | 0.02 ms | 29.0 | 34 / 48 |
| **Argus-SQL (FK-Steiner BFS)** | 29.2% | 0.03 ms | 96.8 | 14 / 48 |

**Definitive Winner**: `bridge`  
**Selection Rationale**: Variant 'BRIDGE (Anchor Text Tagging)' (bridge) selected as winner with Execution Accuracy of 70.8%, Table F1 of 89.8% (Precision 100.0%), median latency of 0.02 ms, and mean token cost of 29.0 tokens/task. It achieves the superior balance between join path recall and distractor/over-retention precision.

---

## Component: Metadata Catalog & Retrieval

Controlled comparative evaluation of Cell Value Indexing, Domain Profiling, and Description Grounding.

| Algorithmic Variant | EX Accuracy (%) | p50 Latency (ms) | Mean Tokens | Successful / Total |
| :--- | :---: | :---: | :---: | :---: |
| **Cell Value 3-Gram Inverted Index** | 100.0% | 0.24 ms | 1.7 | 48 / 48 |
| **Exact Hash Map Index** | 70.8% | 0.04 ms | 0.2 | 34 / 48 |
| **Lexical Token Matching** | 75.0% | 0.04 ms | 0.4 | 36 / 48 |
| **Profiled MIN..MAX Domain Ranges** | 100.0% | 2.00 ms | 64.7 | 48 / 48 |
| **Unbounded Raw Schema** | 87.5% | 2.11 ms | 0.0 | 42 / 48 |
| **Semantic Descriptions + Codebooks** | 77.1% | 1.96 ms | 20.5 | 37 / 48 |
| **Raw DDL (No Metadata Comments)** | 77.1% | 2.17 ms | 0.0 | 37 / 48 |

**Definitive Winner**: `trigram_indexing`  
**Selection Rationale**: Variant 'Cell Value 3-Gram Inverted Index' (trigram_indexing) selected as winner with Execution Accuracy of 100.0%, median latency of 0.24 ms, and mean token cost of 1.7 tokens/task. It achieves the superior Pareto frontier balance between task accuracy and operational overhead.

---

## Component: Query Analysis & Judging

Controlled comparative evaluation of Majority Voting, LLM Judging, Invariant Consensus, and Hierarchical Hybrid Arbitration.

| Algorithmic Variant | EX Accuracy (%) | p50 Latency (ms) | Mean Tokens | Successful / Total |
| :--- | :---: | :---: | :---: | :---: |
| **Unweighted Majority Vote (B3 / C3-SQL)** | 54.2% | 0.03 ms | 0.0 | 26 / 48 |
| **LLM Judge on Previews (B4 / MCS-SQL)** | 100.0% | 0.05 ms | 162.3 | 48 / 48 |
| **Invariant-Weighted Consensus Arbiter (Argus-SQL)** | 100.0% | 0.01 ms | 0.0 | 48 / 48 |
| **Grain-Compatibility Verification (GrainSQL)** | 100.0% | 0.01 ms | 0.0 | 48 / 48 |
| **Hierarchical Hybrid Arbiter (Argus Synthesized)** | 100.0% | 0.05 ms | 16.5 | 48 / 48 |

**Definitive Winner**: `grain_verification`  
**Selection Rationale**: Variant 'Grain-Compatibility Verification (GrainSQL)' (grain_verification) selected as winner with Execution Accuracy of 100.0%, median latency of 0.01 ms, and mean token cost of 0.0 tokens/task. It achieves the superior Pareto frontier balance between task accuracy and operational overhead.

---

## Component: Self-Correction & Execution Repair

Controlled comparative evaluation of Syntactic Refiners, Algebraic Repairs, Profile-Guided Relaxations, and Multi-Tier Refinement.

| Algorithmic Variant | EX Accuracy (%) | p50 Latency (ms) | Mean Tokens | Successful / Total |
| :--- | :---: | :---: | :---: | :---: |
| **Syntactic/Exception Refiner (B2 / MAC-SQL)** | 8.3% | 0.00 ms | 7.0 | 4 / 48 |
| **Zero-Token Algebraic Repair (Argus-SQL)** | 54.2% | 0.13 ms | 0.0 | 26 / 48 |
| **Profile-Guided Range & Literal Repair (AskData)** | 29.2% | 0.01 ms | 0.0 | 14 / 48 |
| **Grain Fanout Repair (GrainSQL / Wren-SQL)** | 8.3% | 0.00 ms | 0.0 | 4 / 48 |
| **Multi-Tier Diagnostic Refinement (Argus Synthesized)** | 75.0% | 0.14 ms | 0.0 | 36 / 48 |

**Definitive Winner**: `multi_tier_repair`  
**Selection Rationale**: Variant 'Multi-Tier Diagnostic Refinement (Argus Synthesized)' (multi_tier_repair) selected as winner with Execution Accuracy of 75.0%, median latency of 0.14 ms, and mean token cost of 0.0 tokens/task. It achieves the superior Pareto frontier balance between task accuracy and operational overhead.

---
