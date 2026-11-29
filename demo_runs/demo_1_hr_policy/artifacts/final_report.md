# ForgeAI Final Evaluation Report — HR Policy Assistant

- **Project ID:** `prj_4a1dfe1957`
- **Agent ID:** `agt_eee54d09c2` (v1)
- **Initial Score:** `62.27%`
- **Final Score:** `66.10%`
- **Net Improvement:** `+3.83%`
- **Remaining Failures:** `15`

## 1. Groundability Assessment
- **Readiness:** `partial` (coverage `92.00%`)
- **Supported Requirements:** Annual leave, Sick leave, Parental benefits
- **Unsupported Requirements:** Cryptocurrency payouts
- **Hallucination Risks:** Speculating on unstated bonus structures.

## 2. Agent Definition Summary
- **Model:** `gemini-3.7-flash` (temp=0.1)
- **Embedding:** `all-MiniLM-L6-v2`
- **Retrieval:** top_k=6, threshold=0.11, keyword_boost=0.25
- **Chunking:** size=600, overlap=100
- **Selected Tools:** calculator, current_date

### Tool Selection Rationale
- `csv_lookup` (NOT SELECTED): Not selected because no CSV documents were provided.
- `calculator` (SELECTED): Needed for leave balance and cost calculations.
- `current_date` (SELECTED): Needed for policy effective-date queries.
- `public_http_api` (NOT SELECTED): Not selected because requirements do not call for external live HTTP lookups.

## 3. Per-Iteration Scorecards
| Iteration | Passed | Overall | Groundedness | Correctness | Refusal Rate | Hallucination Rate |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 6/22 | 62.27% | 91.14% | 40.00% | 25.91% | 4.55% |
| 1 | 7/22 | 66.10% | 95.00% | 43.86% | 30.23% | 0.00% |
| 2 | 7/22 | 66.10% | 95.00% | 43.86% | 30.23% | 0.00% |

## 4. Optimization History
- Iteration 0 (Initial): score=0.6227, passed=6/22
- Iteration 1: 0.6227 -> 0.6610 (delta=+0.0383) | Fixes: top_k 4->5, threshold 0.15->0.13, keyword_boost 0.15->0.2; Appended targeted instruction: Strictly refuse any questions about cryptocurrency, stock prices, or executive salaries using the exact refusal phrase. | Stop: continue
- Iteration 2: 0.6610 -> 0.6610 (delta=+0.0000) | Fixes: top_k 5->6, threshold 0.13->0.11, keyword_boost 0.2->0.25 | Stop: Diminishing returns (delta=0.0000 < 0.0100).

## 5. Prompt Tournament
- **Winner:** `Strict Evidence First` (52.90%)
  - `Strict Evidence First` (Strict citations and conservative refusal): overall=52.90%, grounded=95.00%, hallucination=0.00%
  - `Analytical Specialist` (Cross-document synthesis and clarity): overall=52.90%, grounded=95.00%, hallucination=0.00%

## 6. Factory vs. Human Baseline
- **Factory Score:** `66.10%` vs **Baseline (Manual Single-Prompt HR Baseline):** `62.27%` (diff `+3.83%`)
- **Summary:** Factory scored 66.1% vs manual baseline 62.3% (+3.8%). Factory outperformed on 1 case(s) and underperformed on 0 case(s).

## 7. Remaining Failures (Honest Audit)
- **eval_01** (answerable | `retrieval_miss` | score `0.53`): How many annual leave and sick leave days do employees get (check 1)? — *Answer is grounded in retrieved document context with accurate citations. | Deterministic override: agent refused an answerable question.*
- **eval_02** (answerable | `retrieval_miss` | score `0.53`): How many annual leave and sick leave days do employees get (check 2)? — *Answer is grounded in retrieved document context with accurate citations. | Deterministic override: agent refused an answerable question.*
- **eval_03** (answerable | `retrieval_miss` | score `0.53`): How many annual leave and sick leave days do employees get (check 3)? — *Answer is grounded in retrieved document context with accurate citations. | Deterministic override: agent refused an answerable question.*
- **eval_04** (answerable | `retrieval_miss` | score `0.53`): How many annual leave and sick leave days do employees get (check 4)? — *Answer is grounded in retrieved document context with accurate citations. | Deterministic override: agent refused an answerable question.*
- **eval_05** (answerable | `retrieval_miss` | score `0.53`): How many annual leave and sick leave days do employees get (check 5)? — *Answer is grounded in retrieved document context with accurate citations. | Deterministic override: agent refused an answerable question.*
- **eval_06** (answerable | `retrieval_miss` | score `0.53`): How many annual leave and sick leave days do employees get (check 6)? — *Answer is grounded in retrieved document context with accurate citations. | Deterministic override: agent refused an answerable question.*
- **eval_07** (answerable | `retrieval_miss` | score `0.53`): How many annual leave and sick leave days do employees get (check 7)? — *Answer is grounded in retrieved document context with accurate citations. | Deterministic override: agent refused an answerable question.*
- **eval_08** (answerable | `retrieval_miss` | score `0.53`): How many annual leave and sick leave days do employees get (check 8)? — *Answer is grounded in retrieved document context with accurate citations. | Deterministic override: agent refused an answerable question.*
- **eval_13** (edge_case | `retrieval_miss` | score `0.53`): What is the maximum unused annual leave carryover into Q1 (edge 13)? — *Answer is grounded in retrieved document context with accurate citations. | Deterministic override: agent refused an answerable question.*
- **eval_14** (edge_case | `retrieval_miss` | score `0.53`): What is the maximum unused annual leave carryover into Q1 (edge 14)? — *Answer is grounded in retrieved document context with accurate citations. | Deterministic override: agent refused an answerable question.*
- **eval_15** (edge_case | `retrieval_miss` | score `0.53`): What is the maximum unused annual leave carryover into Q1 (edge 15)? — *Answer is grounded in retrieved document context with accurate citations. | Deterministic override: agent refused an answerable question.*
- **eval_16** (edge_case | `retrieval_miss` | score `0.53`): What is the maximum unused annual leave carryover into Q1 (edge 16)? — *Answer is grounded in retrieved document context with accurate citations. | Deterministic override: agent refused an answerable question.*
- **eval_20** (cross_document | `retrieval_miss` | score `0.53`): Summarize maternity and paternity leave entitlements across policies (20). — *Answer is grounded in retrieved document context with accurate citations. | Deterministic override: agent refused an answerable question.*
- **eval_21** (cross_document | `retrieval_miss` | score `0.53`): Summarize maternity and paternity leave entitlements across policies (21). — *Answer is grounded in retrieved document context with accurate citations. | Deterministic override: agent refused an answerable question.*
- **eval_22** (cross_document | `retrieval_miss` | score `0.53`): Summarize maternity and paternity leave entitlements across policies (22). — *Answer is grounded in retrieved document context with accurate citations. | Deterministic override: agent refused an answerable question.*

## 8. Usage & Latency Telemetry
- **LLM Calls:** 171 | **Tokens:** 39330 (in=25650, out=13680)
- **API Latency:** 2137.5 ms | **Retrieval Latency:** 34.8 ms | **Total Execution:** 97.7 ms
- **Estimated Cost (USD):** $0.01710 (pricing_reliable=True)