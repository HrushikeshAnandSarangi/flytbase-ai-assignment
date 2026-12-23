# End-to-End & Accuracy Benchmarks

This benchmark ledger tracks empirical **accuracy**, **latency**, **token usage**, **cost**, and **threshold-sweep** metrics across all three architecture modes (`arch2` / **Event-Driven Dual-Path Reflex**, `arch3` / **Multi-Agent Critic-Verified**, and `hybrid` / **Dual-Path Reflex with Conditional Critic**).

* **Live Stack Evaluated:** `gemini-3.5-flash-lite` (VLM, Critic, Summarizer, Q&A) + `models/gemini-embedding-001` (`3072`-dim) + **Qdrant Cloud** (`drone_frames_3072`) + **LangSmith** (`flytbase-drone-analyst`).
* **Offline Deterministic Stack:** Deterministic text-echo extractor + `384`-dim semantic-hashed embeddings + Qdrant `:memory:` (tests rules, gating, and graph routing—not VLM vision accuracy).

---

## 1. Live End-to-End 6-Scenario Accuracy & Cost Evaluation

Evaluated via `evaluate_labeled_suite` across 5 labeled scenarios (`stationary_midnight_loiterer`, `truck_entering_twice`, `daytime_delivery_negative_control`, `telemetry_safety_emergencies`, `single_frame_shadow_trap`) plus video footage.  
*Statistical note:* Results below are from single stochastic runs (28–42 frames/mode); latency and alert-count differences are indicative under API variance rather than statistically significant.

| Mode | Precision | Recall | FP Rate | Recall@5 (Qdrant) | Avg Alert Latency | VLM Calls | Critic Calls | Gated Frames | Total Tokens | Est. Cost (USD) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Event-Driven Dual-Path Reflex** (`arch2`) | 0.75 | **1.00** | 0.333 | **1.00** | 3,430.97 ms | 22 | **0** | 6/28 | **11,975** | \$0.001796 |
| **Multi-Agent Critic-Verified** (`arch3`) | **1.00** | **1.00** | **0.000** | **1.00** | 8,418.46 ms | 28 | 28 | 0/28 | 22,040 | \$0.003306 |
| **Dual-Path + Conditional Critic** (`hybrid`, Default) | **1.00** | 0.667* | **0.000** | **1.00** | **2,204.51 ms** | 22 | 12 | 6/28 | 16,182 | \$0.002427 |

*\*Post-fix Recall Verification:* The `0.667` recall above occurred before relaxing `object_labels` Re-ID filtering across all vehicle types (`truck`, `pickup`, `van`, `car`, `suv`, `sedan`). After applying the cross-vehicle fix, live verification on `truck_entering_twice` in `hybrid` mode succeeded cleanly (`visit_count = 2`, `events = ['ENTERED', 'EXITED', 'ENTERED']`, `REPEAT_VEHICLE_ENTRY` `CONFIRMED`).

---

## 2. Real Overhead Mixkit Drone Clip Evaluation (`public/scene.mp4`, 20 Frames)

Evaluated on 20 evenly sampled frames (`1.1s` interval, `1280×720`, `22.65s`) of the real Mixkit overhead plaza/intersection clip (`arch2` live run completed after integrating `public/scene.mp4`):

| Metric | Observed Live Result |
| :--- | :---: |
| **Frames Analyzed / Gated Out** | `7` analyzed / `13` gated out (`65%` reduction) |
| **Vehicle Detection Rate** | **100.0%** |
| **Pedestrian Detection Rate** | **42.9%** *(small top-down pedestrians near fountain)* |
| **Combined Object-Label Accuracy** | **71.4%** |
| **Out-of-Taxonomy Hallucinated Objects** | **0** |
| **Qdrant Search Recall@5** | **1.00** |

---

## 3. Live Standard 24-Hour Patrol Benchmark (`standard_gate_and_garage`, 9 Frames)

| Mode | Gated Out | VLM Calls | Critic Calls | Confirmed Alerts | Suppressed Noise | Total Tokens | Est. Cost | Total Run Latency | Avg Alert Latency |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `arch2` | 2/9 | 7 | 0 | 4 | 0 | 2,164 | \$0.000325 | 39,369.22 ms | 2,072.45 ms |
| `arch3` | 0/9 | 9 | 9 | 3 | 1 | 4,878 | \$0.000732 | 97,472.62 ms | 7,280.30 ms |
| **`hybrid` (Default)** | **2/9** | **7** | **4** | **2** | **2** | **3,360** | **\$0.000504** | **60,807.40 ms** | **4,254.65 ms** |

---

## 4. Live Gate Threshold Sweep (`hybrid` Mode, 14 Frames)

| `motion_delta_threshold` | `tracked_zone_sample_sec` | `frame_heartbeat_sec` | Frames Gated Out (%) | Alerts Missed (%) | Live VLM Calls |
| :---: | :---: | :---: | :---: | :---: | :---: |
| `0.02` | `2.0s` | `5.0s` | 7.1% | 0.0% | 13 |
| **`0.045` (Default)** | **`3.0s`** | **`10.0s`** | **7.1%** | **0.0%** | **13** |
| `0.08` | `5.0s` | `15.0s` | **42.9%** | **0.0%** | **8** |

---

## 5. Offline Deterministic Baseline (`mock` Provider + Qdrant `:memory:`)

Reproducible with zero API keys via `python -m drone_analyst.benchmark --evaluate-suite` (tests deterministic rules, gating, and graph routing):

| Mode | Precision | Recall | FP Rate | Recall@5 | Avg Alert Latency | VLM Calls | Critic Calls | Gated Frames | Total Tokens |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `arch2` | 0.75 | 1.0 | 0.333 | 1.0 | 4.68 ms | 18 | 0 | 10/28 | 2,578 |
| `arch3` | 1.0 | 1.0 | 0.0 | 1.0 | 10.0 ms | 28 | 28 | 0/28 | 7,212 |
| **`hybrid` (Default)** | **1.0** | **1.0** | **0.0** | **1.0** | **6.68 ms** | **18** | **10** | **10/28** | **4,048** |
