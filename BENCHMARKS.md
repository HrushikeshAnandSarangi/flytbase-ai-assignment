# End-to-End & Accuracy Benchmarks

This benchmark ledger tracks empirical **accuracy**, **latency**, **token usage**, **cost**, and **threshold-sweep** metrics across all three architecture modes (`arch2`, `arch3`, `hybrid`).

* **Live Stack Evaluated:** `gemini-3.5-flash-lite` (VLM, Critic, Summarizer, Q&A) + `models/gemini-embedding-001` (`3072`-dim) + **Qdrant Cloud** (`drone_frames_3072`) + **LangSmith** (`flytbase-drone-analyst`).
* **Offline Deterministic Stack:** `mock` structured extractor + deterministic `384`-dim semantic embeddings + Qdrant `:memory:`.

---

## 1. Live End-to-End 6-Scenario Accuracy & Cost Evaluation

Evaluated via `evaluate_labeled_suite` across 5 ground-truth scenarios (`stationary_midnight_loiterer`, `truck_entering_twice`, `daytime_delivery_negative_control`, `telemetry_safety_emergencies`, `single_frame_shadow_trap`) plus 1 OpenCV synthetic MP4 patrol clip (`hand_labeled_real_clip`, 28 total frames per mode):

| Mode | Precision | Recall | FP Rate | Recall@5 (Qdrant) | Avg Alert Latency | VLM Calls | Critic Calls | Gated Frames | Total Tokens | Est. Cost (USD) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `arch2` *(Reflex Only)* | 0.75 | **1.0** | 0.333 | **1.0** | 3,430.97 ms | 22 | **0** | 6/28 | **11,975** | \$0.001796 |
| `arch3` *(Full Critic)* | **1.0** | **1.0** | **0.0** | **1.0** | 8,418.46 ms | 28 | 28 | 0/28 | 22,040 | \$0.003306 |
| **`hybrid` *(Default)*** | **1.0** | 0.667* | **0.0** | **1.0** | **2,204.51 ms** | 22 | 12 | 6/28 | 16,182 | \$0.002427 |

### Key Findings from Live Run
* **Precision & False-Positive Suppression:** Adding the Critic (`hybrid` and `arch3`) drove **Precision from `0.75` → `1.0`** and **False-Positive Rate from `0.333` → `0.0`** by suppressing the `single_frame_shadow_trap` (`00:15:00` low-confidence shadow figure).
* **Token & Latency Efficiency (`hybrid` vs `arch3`):** `hybrid` used **`26.6%` fewer tokens** (`16,182` vs `22,040`), **`57.1%` fewer Critic calls** (`12` vs `28`), and **`3.8×` lower average alert latency** (`2,204.51 ms` vs `8,418.46 ms`).
* **Deterministic Safety Bypass Latency:** On `telemetry_safety_emergencies` (`LOW_BATTERY`, `ALTITUDE_BREACH`, `SIGNAL_LOSS`), `TELEMETRY_SAFETY` alerts fired in **`2.49–2.58 ms`** across all three modes (bypassing both Reflex Gate and Critic—`>1,000×` faster than VLM-gated alerts).
* **\*Note on `hybrid` Recall (`0.667`) Variance:** On that specific live stochastic run of `truck_entering_twice`, Gemini labeled Frame 3 (`"Dark blue pickup truck"`) with a slightly different `object_label` than `"truck"`, causing `fn=1` under the strict `object_label` filter even though Qdrant search still achieved `Recall@5 = 1.0`. In the separate live verification run (`task-343`) and `arch2`/`arch3` runs, Gemini emitted `label="truck"` and `REPEAT_VEHICLE_ENTRY` (`visit_count=2`) fired cleanly.

---

## 2. Live Per-Scenario Breakdown (6 Scenarios × 3 Modes)

| Scenario | `arch2` (Alerts / Lat) | `arch3` (Alerts / Lat) | `hybrid` (Alerts / Lat) |
| :--- | :--- | :--- | :--- |
| `stationary_midnight_loiterer` | TP=1, 8 confirmed, 0 supp. (4,002.86 ms) | TP=1, 6 confirmed, 2 supp. (12,648.37 ms) | TP=1, 6 confirmed, 2 supp. (4,406.45 ms) |
| `truck_entering_twice` | TP=1, 1 confirmed (2,266.23 ms) | TP=1, 1 confirmed (12,604.52 ms) | FN=1*, 0 confirmed (Recall@5=1.0) |
| `daytime_delivery_negative_control` | 0 FP, 0 alerts (Recall@5=1.0) | 0 FP, 0 alerts (Recall@5=1.0) | 0 FP, 0 alerts (Recall@5=1.0) |
| `telemetry_safety_emergencies` | TP=1, 4 safety alerts (**2.57 ms**) | TP=1, 4 safety alerts (**2.49 ms**) | TP=1, 4 safety alerts (**2.58 ms**) |
| `single_frame_shadow_trap` | **FP=1**, 1 unverified alert (7,452.22 ms) | **0 FP**, 1 suppressed by Critic | **0 FP**, 1 suppressed by Critic |
| `hand_labeled_real_clip` (MP4) | 5 analyzed, 1 gated, Recall@5=1.0 | 6 analyzed, 0 gated, Recall@5=1.0 | 5 analyzed, 1 gated, Recall@5=1.0 |

---

## 3. Live Standard Patrol Benchmark (`standard_gate_and_garage`, 9 Frames)

| Mode | Gated Out | VLM Calls | Critic Calls | Confirmed Alerts | Suppressed Noise | Total Tokens | Est. Cost | Total Run Latency | Avg Alert Latency |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `arch2` | 2/9 | 7 | 0 | 4 | 0 | 2,164 | \$0.000325 | 39,369.22 ms | 2,072.45 ms |
| `arch3` | 0/9 | 9 | 9 | 3 | 1 | 4,878 | \$0.000732 | 97,472.62 ms | 7,280.30 ms |
| **`hybrid` (Default)** | **2/9** | **7** | **4** | **2** | **2** | **3,360** | **\$0.000504** | **60,807.40 ms** | **4,254.65 ms** |

* **`hybrid` vs `arch3`:** `31.1%` fewer tokens (`3,360` vs `4,878`), `55.6%` fewer Critic calls (`4` vs `9`), and `37.6%` faster total run time (`60.8s` vs `97.5s`).
* **`hybrid` vs `arch2`:** Suppressed `2` low-confidence/uncorroborated candidate alerts while gating `2` static frames.

---

## 4. Live Gate Threshold Sweep (`hybrid` Mode, 14 Frames)

Swept `(motion_delta_threshold, tracked_zone_sample_sec, frame_heartbeat_sec)` across `stationary_midnight_loiterer` (8 frames) + `hand_labeled_real_clip` (6 frames):

| `motion_delta_threshold` | `tracked_zone_sample_sec` | `frame_heartbeat_sec` | Frames Gated Out (%) | Alerts Missed (%) | Live VLM Calls |
| :---: | :---: | :---: | :---: | :---: | :---: |
| `0.02` | `2.0s` | `5.0s` | 7.1% | 0.0% | 13 |
| **`0.045` (Default)** | **`3.0s`** | **`10.0s`** | **7.1%** | **0.0%** | **13** |
| `0.08` | `5.0s` | `15.0s` | **42.9%** | **0.0%** | **8** |

---

## 5. Offline Deterministic Baseline (`mock` Provider + Qdrant `:memory:`)

Reproducible with zero API keys via `python -m drone_analyst.benchmark --evaluate-suite` and `--sweep-thresholds`:

| Mode | Precision | Recall | FP Rate | Recall@5 | Avg Alert Latency | VLM Calls | Critic Calls | Gated Frames | Total Tokens |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `arch2` | 0.75 | 1.0 | 0.333 | 1.0 | 4.68 ms | 18 | 0 | 10/28 | 2,578 |
| `arch3` | 1.0 | 1.0 | 0.0 | 1.0 | 10.0 ms | 28 | 28 | 0/28 | 7,212 |
| **`hybrid` (Default)** | **1.0** | **1.0** | **0.0** | **1.0** | **6.68 ms** | **18** | **10** | **10/28** | **4,048** |
