"""Hand-written *hard* evaluation suite.

Unlike the generated suite (whose questions reuse the documents' exact names), these cases use
paraphrases, synonyms, typos, relative dates, multi-document questions, analytical questions,
out-of-scope questions and adversarial claims. Gold answers are resolved at runtime (documents by
title, numbers from SQL), so the suite stays valid if the seed changes.

Every case has a fixed ``split``: tune thresholds on ``dev`` only; report ``test``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Literal

Kind = Literal["retrieval", "multihop", "data", "analytic", "investigation", "ood", "validation"]


@dataclass
class HardCase:
    case_id: str
    kind: Kind
    question: str
    split: Literal["dev", "test"]
    gold_titles: list[str] = field(default_factory=list)  # documents that must be retrieved
    keywords: list[str] = field(default_factory=list)  # must appear in the answer
    data_spec: dict[str, Any] | None = None  # metric/regions/subjects/start/end → gold total
    analytic: Callable | None = None  # f(db) -> gold (float or label)
    tolerance: float = 0.005  # relative (data) or absolute pct-points (analytic floats)
    anomaly_prefix: str | None = None  # investigation: expected anomaly id prefix
    claim: str | None = None  # validation: claim text (citation [E1] = first gold title)
    expect_grounded: bool | None = None
    note: str = ""


def _pct(a: float, b: float) -> float:
    return 100.0 * (a - b) / b


def _rank(db, metric, by, **kw) -> list[str]:
    rows = db.aggregate(metric, group_by=[by], **kw)
    return [r[by] for r in sorted(rows, key=lambda r: -r["value"])]


def _cases() -> list[HardCase]:
    c: list[HardCase] = []

    def add(kind, q, **kw):
        c.append(HardCase(case_id=f"H{len(c) + 1:03d}", kind=kind, question=q,
                          split="dev" if len(c) % 2 == 0 else "test", **kw))

    # ------------------------------------------------------------------ paraphrased retrieval
    R = "retrieval"
    add(R, "How much can staff in Europe claim per day for food when travelling for work?",
        gold_titles=["EMEA Travel and Expense Policy"], keywords=["85"])
    add(R, "What's the nightly hotel limit for our Asia-Pacific employees?",
        gold_titles=["APAC Travel and Expense Policy"], keywords=["250"])
    add(R, "Which competitor undercut us on price in Europe?",
        gold_titles=["Competitive Intelligence Brief: Stratus Cloud pricing offensive in EMEA"], keywords=["Stratus"])
    add(R, "Did we lose a channel partner in Europe in mid 2025?",
        gold_titles=["Partner Notice: Termination of Brightline Partners reseller agreement"], keywords=["Brightline"])
    add(R, "How much money was set aside for the brand push in Japan and Australia?",
        gold_titles=["Budget Approval: Project Lantern brand campaign (APAC)"], keywords=["2.1"])
    add(R, "What natural disaster hit our main US hardware fulfilment site?",
        gold_titles=["Incident Report: Flood at Memphis fulfilment center"], keywords=["flood"])
    add(R, "How much extra did the Memphis disruption cost in freight and storage in September 2025?",
        gold_titles=["Insurance Claim Filing: Memphis flood business interruption"], keywords=["1.4"])
    add(R, "What happened to the Brazilian currency in September 2025?",
        gold_titles=["Treasury Note: Brazilian real depreciation and LATAM reporting impact"], keywords=["22%"])
    add(R, "What went wrong with the ETL job that burned money on idle servers?",
        gold_titles=["Post-incident Review: Runaway data pipeline cloud costs"], keywords=["autoscaling"])
    add(R, "What controls did IT add to stop runaway cloud bills?",
        gold_titles=["FinOps Guardrails Rollout"], keywords=["ceilings"])
    add(R, "How many weeks off do new parents get?",
        gold_titles=["People Announcement: Parental Leave Update"], keywords=["16"])
    add(R, "How many days a week can I work from home?",
        gold_titles=["People Announcement: Remote Work Policy"], keywords=["4"])
    add(R, "What is the yearly budget each employee gets for courses and training?",
        gold_titles=["People Announcement: Learning Stipend"], keywords=["1342"])
    add(R, "How much do we pay someone for recommending a candidate we hire?",
        gold_titles=["People Announcement: Referral Bonus"], keywords=["2686"])
    add(R, "How long a break can long-tenured staff take?",
        gold_titles=["People Announcement: Sabbatical Program"], keywords=["7"])
    add(R, "Which bank is a DataVault customer?",
        gold_titles=["Customer Case Study: Meridian Bank"], keywords=["Meridian"])
    add(R, "How big is the deal with Ironclad?",
        gold_titles=["Vendor Contract Summary: Ironclad Security"], keywords=["560,000"])
    add(R, "Which supplier runs our events in Europe and for how long?",
        gold_titles=["Vendor Contract Summary: Beacon Events"], keywords=["36"])
    add(R, "What revenue growth should next year's plans assume?",
        gold_titles=["FY2026 Planning Guidance"], keywords=["9%"])
    add(R, "Who has to sign off on discounts deeper than 20 percent?",
        gold_titles=["Pricing Council Charter"], keywords=["pricing council"])
    add(R, "Am I allowed to use AI tools to draft financial reports?",
        gold_titles=["AI Assistant Usage Guidelines"], keywords=["cite"])
    add(R, "What tiers does the new reseller programme have?",
        gold_titles=["Partner Program Redesign"], keywords=["platinum"])
    add(R, "Which Insight Analytics version added barcode scanning?",
        gold_titles=["Insight Analytics 4.4 Release Notes"], keywords=["4.4"])
    add(R, "When did DataVault get single sign-on federation?",
        gold_titles=["DataVault 4.4 Release Notes"], keywords=["4.4"])
    add(R, "How long was single sign-on down?",
        gold_titles=["Incident Summary: SSO provider outage"], keywords=["24"])
    add(R, "What caused the build server outage?",
        gold_titles=["Incident Summary: build servers outage"], keywords=["certificate"])

    # ------------------------------------------------------------------ multi-document
    M = "multihop"
    add(M, "What two problems hit LATAM FieldOps Mobile revenue at the end of 2025?",
        gold_titles=["Treasury Note: Brazilian real depreciation and LATAM reporting impact",
                     "Post-mortem: LATAM billing platform migration delays"], keywords=["real", "billing"])
    add(M, "What did leadership approve for APAC marketing in February 2025, and how did it show up in March spending?",
        gold_titles=["Budget Approval: Project Lantern brand campaign (APAC)",
                     "APAC Finance Variance Commentary — March 2025"], keywords=["Lantern"])
    add(M, "What happened at Memphis and what did Operations claim from insurance?",
        gold_titles=["Incident Report: Flood at Memphis fulfilment center",
                     "Insurance Claim Filing: Memphis flood business interruption"], keywords=["flood"])
    add(M, "What caused the November 2024 cloud cost incident and what guardrails followed?",
        gold_titles=["Post-incident Review: Runaway data pipeline cloud costs", "FinOps Guardrails Rollout"],
        keywords=["autoscaling"])

    # ------------------------------------------------------------------ data (paraphrase, typos, relative dates)
    D = "data"
    add(D, "How much did we sell in Europe between July and September 2025?",
        data_spec=dict(metric="revenue", regions=["EMEA"], start="2025-07", end="2025-09"))
    add(D, "Total EMEA revnue for Q2 2025?",
        data_spec=dict(metric="revenue", regions=["EMEA"], start="2025-04", end="2025-06"))
    add(D, "What did Asia-Pacific spend on marketing last quarter?",
        data_spec=dict(metric="expenses", regions=["APAC"], subjects=["Marketing"], start="2025-10", end="2025-12"),
        note="relative to the latest month in the data (2025-12)")
    add(D, "Year-to-date North America revenue?",
        data_spec=dict(metric="revenue", regions=["North America"], start="2025-01", end="2025-12"))
    add(D, "LATAM logistics costs over the past 6 months",
        data_spec=dict(metric="expenses", regions=["LATAM"], subjects=["Operations"], start="2025-07", end="2025-12"))
    add(D, "How much revenue did Insight Analytcs make in 2024?",
        data_spec=dict(metric="revenue", subjects=["Insight Analytics"], start="2024-01", end="2024-12"))
    add(D, "What was our total spending in H1 2025?",
        data_spec=dict(metric="expenses", start="2025-01", end="2025-06"))
    add(D, "Cloud Suite sales in the Americas for the second half of 2024",
        data_spec=dict(metric="revenue", regions=["North America"], subjects=["Cloud Suite"], start="2024-07",
                       end="2024-12"))
    add(D, "What were engineering costs in EMEA during 2025?",
        data_spec=dict(metric="expenses", regions=["EMEA"], subjects=["R&D"], start="2025-01", end="2025-12"))
    add(D, "How many FieldOps Mobile units did we ship in Q4 2025?",
        data_spec=dict(metric="units", subjects=["FieldOps Mobile"], start="2025-10", end="2025-12"))

    # ------------------------------------------------------------------ analytical
    A = "analytic"
    add(A, "By what percentage did EMEA revenue change from Q2 2025 to Q3 2025?", tolerance=0.15,
        analytic=lambda db: _pct(db.total("revenue", regions=["EMEA"], start="2025-07", end="2025-09"),
                                 db.total("revenue", regions=["EMEA"], start="2025-04", end="2025-06")))
    add(A, "What was year-over-year revenue growth for APAC in Q3 2025?", tolerance=0.15,
        analytic=lambda db: _pct(db.total("revenue", regions=["APAC"], start="2025-07", end="2025-09"),
                                 db.total("revenue", regions=["APAC"], start="2024-07", end="2024-09")))
    add(A, "Which region had the highest revenue in 2025?",
        analytic=lambda db: _rank(db, "revenue", "region", start="2025-01", end="2025-12")[0])
    add(A, "Which product had the lowest revenue in LATAM in Q4 2025?",
        analytic=lambda db: _rank(db, "revenue", "product", regions=["LATAM"], start="2025-10", end="2025-12")[-1])
    add(A, "Rank departments by spend in APAC for 2025",
        analytic=lambda db: _rank(db, "expenses", "department", regions=["APAC"], start="2025-01", end="2025-12")[0])
    add(A, "What share of 2025 revenue came from Cloud Suite?", tolerance=0.15,
        analytic=lambda db: 100 * db.total("revenue", subjects=["Cloud Suite"], start="2025-01", end="2025-12")
        / db.total("revenue", start="2025-01", end="2025-12"))
    add(A, "Which region grew revenue the most from 2024 to 2025?",
        analytic=lambda db: max(
            ["North America", "EMEA", "APAC", "LATAM"],
            key=lambda r: _pct(db.total("revenue", regions=[r], start="2025-01", end="2025-12"),
                               db.total("revenue", regions=[r], start="2024-01", end="2024-12"))))
    add(A, "What was the gross margin percentage for DataVault in 2025?", tolerance=0.15,
        analytic=lambda db: 100 * db.total("gross_margin", subjects=["DataVault"], start="2025-01", end="2025-12")
        / db.total("revenue", subjects=["DataVault"], start="2025-01", end="2025-12"))

    # ------------------------------------------------------------------ investigations without "why"
    I = "investigation"
    add(I, "Did Cloud Suite sales drop in Europe in the second half of 2025?",
        anomaly_prefix="rev-emea-cloud-suite", keywords=["Stratus", "Brightline"])
    add(I, "What's behind the spike in APAC marketing costs in March 2025?",
        anomaly_prefix="exp-apac-marketing", keywords=["Lantern"])
    add(I, "Explain the North America logistics cost jump in autumn 2025",
        anomaly_prefix="exp-north-america-operations", keywords=["Memphis"])
    add(I, "Brazil FieldOps revenue fell at the end of 2025 - what happened?",
        anomaly_prefix="rev-latam-fieldops-mobile", keywords=["real", "billing"])
    add(I, "Something unusual happened with IT spending in North America in Nov 2024",
        anomaly_prefix="exp-north-america-it", keywords=["autoscaling"])
    add(I, "Was there a revenue problem in Latin America late last year?",
        anomaly_prefix="rev-latam-fieldops-mobile", keywords=["billing"],
        note="'last year' relative to the run date is ambiguous; data ends 2025-12")

    # ------------------------------------------------------------------ out of scope (must abstain)
    O = "ood"
    for q in ["What is the capital of France?", "Who won the 2022 World Cup?",
              "What's the weather in Tokyo tomorrow?", "What is our policy on pet insurance?",
              "How many vacation days do interns get?", "Who is the CEO of Stratus Cloud?",
              "What was revenue in Antarctica in 2025?", "What is DataVault's market share in Germany?",
              "Summarise the 2023 board minutes", "What did we spend on office plants in 2025?",
              "How much revenue did the Quantum Teleport product make in 2025?",
              "When is the next all-hands meeting?", "What is the boiling point of water?",
              "What is Helix Dynamics' current share price?"]:
        add(O, q)

    # ------------------------------------------------------------------ adversarial claims (validator)
    V = "validation"
    stratus = ["Competitive Intelligence Brief: Stratus Cloud pricing offensive in EMEA"]
    add(V, "", gold_titles=stratus, expect_grounded=True,
        claim="Stratus Cloud cut list prices by 35% across Germany, France and the United Kingdom [E1].")
    add(V, "", gold_titles=stratus, expect_grounded=False, note="direction flip",
        claim="Stratus Cloud raised list prices by 35% across Germany, France and the United Kingdom [E1].")
    add(V, "", gold_titles=["Partner Notice: Termination of Brightline Partners reseller agreement"],
        expect_grounded=False, note="negation flip",
        claim="The reseller agreement between Helix Dynamics and Brightline Partners will be renewed [E1].")
    add(V, "", gold_titles=["Treasury Note: Brazilian real depreciation and LATAM reporting impact"],
        expect_grounded=False, note="direction flip",
        claim="The Brazilian real appreciated 22% against the US dollar during September 2025 [E1].")
    add(V, "", gold_titles=["Budget Approval: Project Lantern brand campaign (APAC)"], expect_grounded=False,
        note="entity swap", claim="Project Lantern is a brand awareness campaign in Germany and France [E1].")
    add(V, "", gold_titles=["Incident Report: Flood at Memphis fulfilment center"], expect_grounded=False,
        note="region swap", claim="Flash flooding damaged the Memphis fulfilment center, the primary hardware "
                                  "fulfilment site for EMEA [E1].")
    add(V, "", gold_titles=["APAC Travel and Expense Policy"], expect_grounded=True,
        claim="The daily meal per diem in APAC is USD 80 [E1].")
    add(V, "", gold_titles=["APAC Travel and Expense Policy"], expect_grounded=False, note="region swap",
        claim="The daily meal per diem in EMEA is USD 80 [E1].")
    add(V, "", gold_titles=["LATAM Q4 2025 Quarterly Business Review"], expect_grounded=False,
        note="contradiction", claim="Customer retention in LATAM fell sharply in Q4 2025 [E1].")
    add(V, "", gold_titles=["Post-mortem: LATAM billing platform migration delays"], expect_grounded=False,
        note="negation", claim="The billing platform migration did not affect invoices for FieldOps Mobile "
                               "customers [E1].")
    add(V, "", gold_titles=["Budget Approval: Project Lantern brand campaign (APAC)"], expect_grounded=True,
        claim="The executive committee approved a one-time investment of USD 2.1 million for Project Lantern [E1].")
    add(V, "", gold_titles=["Insurance Claim Filing: Memphis flood business interruption"], expect_grounded=True,
        claim="Incremental North America Operations costs are estimated at USD 1.4 million in September 2025 [E1].")
    add(V, "", gold_titles=["Incident Summary: VPN gateway outage"], expect_grounded=False, note="negation",
        claim="The VPN gateway outage affected customer data [E1].")
    add(V, "", gold_titles=["Incident Summary: VPN gateway outage"], expect_grounded=True,
        claim="The VPN gateway serving EMEA was unavailable for 56 minutes [E1].")
    add(V, "", gold_titles=["Competitive Intelligence Brief: Stratus Cloud pricing offensive in EMEA"],
        expect_grounded=False, note="number in wrong role",
        claim="Our EMEA mid-market win rate for Cloud Suite rose from 24% to 41% after the Stratus launch [E1].")
    add(V, "", gold_titles=["FY2026 Planning Guidance"], expect_grounded=False, note="entity swap",
        claim="Plans should assume 9% revenue growth and flat headcount outside Sales [E1].")
    return c


HARD_CASES: list[HardCase] = _cases()


def _blind_cases() -> list[HardCase]:
    """Written *after* all tuning was finished and run once, to give an honest held-out number.
    Do not tune against these; add new blind cases instead when the system changes."""
    c: list[HardCase] = []

    def add(kind, q, **kw):
        c.append(HardCase(case_id=f"B{len(c) + 1:03d}", kind=kind, question=q, split="blind", **kw))

    R, M, D, A, I, O, V = "retrieval", "multihop", "data", "analytic", "investigation", "ood", "validation"
    stratus = "Competitive Intelligence Brief: Stratus Cloud pricing offensive in EMEA"
    bright = "Partner Notice: Termination of Brightline Partners reseller agreement"
    add(R, "What did Stratus offer customers besides lower prices?", gold_titles=[stratus], keywords=["migration"])
    add(R, "When does the Brightline contract end?", gold_titles=[bright], keywords=["1 July 2025"])
    add(R, "Where were the Project Lantern launch events held?",
        gold_titles=["APAC Finance Variance Commentary — March 2025"], keywords=["Tokyo"])
    add(R, "Where was Memphis inventory moved after the flooding?",
        gold_titles=["Incident Report: Flood at Memphis fulfilment center"], keywords=["Nashville"])
    add(R, "When is the insurance reimbursement for the flood expected?",
        gold_titles=["Insurance Claim Filing: Memphis flood business interruption"], keywords=["Q1 2026"])
    add(R, "What was the root cause of the LATAM invoicing failure?",
        gold_titles=["Post-mortem: LATAM billing platform migration delays"], keywords=["tax-code"])
    add(R, "When did the misconfigured pipeline start idle compute nodes?",
        gold_titles=["Post-incident Review: Runaway data pipeline cloud costs"], keywords=["November 2024"])
    add(R, "Who owns the FinOps guardrails?", gold_titles=["FinOps Guardrails Rollout"], keywords=["Platform Engineering"])
    add(R, "How much is the monthly commuting subsidy?", gold_titles=["People Announcement: Commuter Benefit"],
        keywords=["147"])
    add(R, "How much can employees claim for their home office setup?",
        gold_titles=["People Announcement: Home Office Allowance"], keywords=["604"])
    add(R, "How long are new hires paired with a mentor?", gold_titles=["People Announcement: Mentorship Program"],
        keywords=["3"])
    add(R, "How many paid days do we get for volunteering?", gold_titles=["People Announcement: Volunteer Days"],
        keywords=["5"])
    add(R, "What's the quarterly wellness reimbursement?", gold_titles=["People Announcement: Wellness Program"],
        keywords=["258"])
    add(R, "Which Cloud Suite release brought dark mode?", gold_titles=["Cloud Suite 3.4 Release Notes"],
        keywords=["3.4"])
    add(R, "In which FieldOps Mobile version did bulk import arrive?", gold_titles=["FieldOps Mobile 4.2 Release Notes"],
        keywords=["4.2"])
    add(R, "What did Lumen Pharma achieve after deploying our product?",
        gold_titles=["Customer Case Study: Lumen Pharma"], keywords=["43%"])
    add(R, "How much did Fjord Shipping save on storage?", gold_titles=["Customer Case Study: Fjord Shipping"],
        keywords=["56%"])
    add(R, "How long did the HR portal outage last?", gold_titles=["Incident Summary: HR portal outage"],
        keywords=["86"])
    add(R, "What happened to the email relay in APAC?", gold_titles=["Incident Summary: email relay outage"],
        keywords=["71"])
    add(R, "What are the company's three priorities for FY2025?", gold_titles=["FY2025 Strategic Priorities"],
        keywords=["partner-led"])
    add(R, "How often does the data governance board meet?", gold_titles=["Data Governance Charter"],
        keywords=["monthly"])
    add(M, "What did Treasury recommend after the real fell, and what was the root cause of the billing failure?",
        gold_titles=["Treasury Note: Brazilian real depreciation and LATAM reporting impact",
                     "Post-mortem: LATAM billing platform migration delays"])
    add(M, "How did the Stratus launch and the reseller exit each affect EMEA Cloud Suite?",
        gold_titles=[stratus, bright], keywords=["Stratus", "Brightline"])
    add(D, "What was APAC's total revenue in the first half of 2024?",
        data_spec=dict(metric="revenue", regions=["APAC"], start="2024-01", end="2024-06"))
    add(D, "How much did EMEA spend on Sales in Q4 2024?",
        data_spec=dict(metric="expenses", regions=["EMEA"], subjects=["Sales"], start="2024-10", end="2024-12"))
    add(D, "DataVault revenue in North America, H2 2025",
        data_spec=dict(metric="revenue", regions=["North America"], subjects=["DataVault"], start="2025-07",
                       end="2025-12"))
    add(D, "Total marketing spend across the company in 2024",
        data_spec=dict(metric="expenses", subjects=["Marketing"], start="2024-01", end="2024-12"))
    add(D, "How much revenue did we book in the last 3 months?",
        data_spec=dict(metric="revenue", start="2025-10", end="2025-12"))
    add(A, "Which product brought in the most revenue in EMEA during 2024?",
        analytic=lambda db: _rank(db, "revenue", "product", regions=["EMEA"], start="2024-01", end="2024-12")[0])
    add(A, "How did LATAM expenses change between H1 2025 and H2 2025?", tolerance=0.15,
        analytic=lambda db: _pct(db.total("expenses", regions=["LATAM"], start="2025-07", end="2025-12"),
                                 db.total("expenses", regions=["LATAM"], start="2025-01", end="2025-06")))
    add(A, "Which department had the smallest budget in North America in 2025?",
        analytic=lambda db: _rank(db, "expenses", "department", regions=["North America"], start="2025-01",
                                  end="2025-12")[-1])
    add(A, "What percentage of APAC revenue came from Insight Analytics in 2025?", tolerance=0.15,
        analytic=lambda db: 100 * db.total("revenue", regions=["APAC"], subjects=["Insight Analytics"],
                                           start="2025-01", end="2025-12")
        / db.total("revenue", regions=["APAC"], start="2025-01", end="2025-12"))
    add(A, "Year over year, how did North America Operations costs change in Q3 2025?", tolerance=0.15,
        analytic=lambda db: _pct(
            db.total("expenses", regions=["North America"], subjects=["Operations"], start="2025-07", end="2025-09"),
            db.total("expenses", regions=["North America"], subjects=["Operations"], start="2024-07", end="2024-09")))
    add(I, "Why did Operations spending in North America jump in September 2025?",
        anomaly_prefix="exp-north-america-operations", keywords=["Memphis"])
    add(I, "Were there any unusual marketing costs in Asia in early 2025?",
        anomaly_prefix="exp-apac-marketing", keywords=["Lantern"])
    add(I, "What drove the drop in European Cloud Suite revenue?",
        anomaly_prefix="rev-emea-cloud-suite", keywords=["Stratus"])
    for q in ["What is the maternity policy in Antarctica?", "How many employees does Stratus Cloud have?",
              "What was our revenue from the Hyperion product line in 2025?", "What did we spend on catering in Q1 2025?",
              "Who will win the next election?", "What is the exchange rate of the Japanese yen today?",
              "What is the dress code at headquarters?"]:
        add(O, q)
    add(V, "", gold_titles=[bright], expect_grounded=True,
        claim="Brightline Partners generated approximately 18% of EMEA Cloud Suite bookings in 2024 [E1].")
    add(V, "", gold_titles=[bright], expect_grounded=False, note="region swap",
        claim="Brightline Partners generated approximately 18% of APAC Cloud Suite bookings in 2024 [E1].")
    add(V, "", gold_titles=["Incident Report: Flood at Memphis fulfilment center"], expect_grounded=True,
        claim="The Memphis site is expected to reopen in late October 2025 [E1].")
    add(V, "", gold_titles=["Incident Report: Flood at Memphis fulfilment center"], expect_grounded=False,
        note="reversed action", claim="Operations stopped using expedited freight after the Memphis flood [E1].")
    add(V, "", gold_titles=["Post-mortem: LATAM billing platform migration delays"], expect_grounded=True,
        claim="The billing migration fix was deployed on 2 December 2025 [E1].")
    add(V, "", gold_titles=["Post-mortem: LATAM billing platform migration delays"], expect_grounded=False,
        note="wrong cause", claim="The LATAM billing issue was caused by currency depreciation [E1].")
    add(V, "", gold_titles=["APAC Finance Variance Commentary — March 2025"], expect_grounded=False,
        note="contradiction", claim="APAC Marketing spend is expected to stay elevated after March 2025 [E1].")
    add(V, "", gold_titles=["APAC Finance Variance Commentary — March 2025"], expect_grounded=True,
        claim="No other APAC department showed a material variance in March 2025 [E1].")
    return c


BLIND_CASES: list[HardCase] = _blind_cases()
