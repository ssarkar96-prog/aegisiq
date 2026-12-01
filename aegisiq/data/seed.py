"""Deterministic synthetic enterprise generator.

Produces, under ``settings.data_dir``:
  * ``aegisiq.db``          – 24 months of revenue (region × product) and expenses (region × department)
                              with five planted business anomalies.
  * ``documents/*.md``      – 200+ enterprise documents (QBRs, memos, incident reports, policies,
                              release notes, contracts, …). A subset explains the planted anomalies;
                              the rest are realistic distractors, including deliberate red herrings.
  * ``eval_queries.json``   – 100+ evaluation cases with gold documents / gold numbers / gold causes.

Run:  python -m aegisiq.data.seed
"""

from __future__ import annotations

import json
import random
import shutil
from dataclasses import dataclass, field
from datetime import date, timedelta

from aegisiq.config import Settings, get_settings
from aegisiq.data.catalog import COMPANY, DEPARTMENTS, MONTHS, PRODUCTS, REGIONS
from aegisiq.data.database import Database
from aegisiq.schemas import Document, EvalCase

SEED = 42

REGION_SCALE = {"North America": 1.0, "EMEA": 0.78, "APAC": 0.56, "LATAM": 0.32}
PRODUCT_BASE = {"Cloud Suite": 4_200_000, "DataVault": 2_600_000, "FieldOps Mobile": 1_400_000,
                "Insight Analytics": 1_900_000}
PRODUCT_PRICE = {"Cloud Suite": 1_250, "DataVault": 980, "FieldOps Mobile": 310, "Insight Analytics": 640}
DEPT_BASE = {"Marketing": 900_000, "Operations": 1_300_000, "IT": 800_000, "Sales": 1_100_000, "R&D": 1_600_000}


# =============================================================================== scenarios
@dataclass
class Scenario:
    key: str
    kind: str  # revenue_decline | expense_spike
    region: str
    subject: str  # product or department
    factors: dict[str, float]  # month -> multiplier
    cause_keywords: list[str]
    docs: list[dict] = field(default_factory=list)


def _scenarios() -> list[Scenario]:
    return [
        Scenario(
            key="emea_cloud_decline", kind="revenue_decline", region="EMEA", subject="Cloud Suite",
            factors={m: f for m, f in zip(["2025-07", "2025-08", "2025-09", "2025-10", "2025-11", "2025-12"],
                                         [0.74, 0.70, 0.69, 0.71, 0.72, 0.73])},
            cause_keywords=["Stratus", "Brightline"],
            docs=[
                dict(doc_type="competitive_intel", date="2025-06-18", region="EMEA", product="Cloud Suite",
                     department="Sales",
                     title="Competitive Intelligence Brief: Stratus Cloud pricing offensive in EMEA",
                     text=(
                         "Summary: Stratus Cloud announced an aggressive mid-market pricing programme across "
                         "Germany, France and the United Kingdom, cutting list prices by 35% and bundling "
                         "free migration services.\n\n"
                         "Impact on Helix: Our EMEA mid-market win rate for Cloud Suite fell from 41% in Q1 2025 "
                         "to 24% in the first weeks after the Stratus launch. Several renewal customers have "
                         "requested price matching.\n\n"
                         "Recommendation: Prepare a targeted discount band for Cloud Suite in EMEA and accelerate "
                         "the value-based selling playbook. Expect Cloud Suite revenue pressure in EMEA through "
                         "the second half of 2025.")),
                dict(doc_type="partner_notice", date="2025-06-30", region="EMEA", product="Cloud Suite",
                     department="Sales",
                     title="Partner Notice: Termination of Brightline Partners reseller agreement",
                     text=(
                         "The reseller agreement between Helix Dynamics and Brightline Partners ends on "
                         "1 July 2025 and will not be renewed after Brightline was acquired by a competitor.\n\n"
                         "Brightline Partners generated approximately 18% of EMEA Cloud Suite bookings in 2024. "
                         "Customers sourced through Brightline will transition to direct sales, but onboarding "
                         "gaps are expected to reduce EMEA Cloud Suite revenue in Q3 2025.\n\n"
                         "Owner: EMEA Channel Sales. Next step: recruit two replacement reseller partners.")),
                dict(doc_type="qbr", date="2025-10-08", region="EMEA", product="Cloud Suite", department="Sales",
                     title="EMEA Q3 2025 Quarterly Business Review — Cloud Suite deep dive",
                     text=(
                         "Cloud Suite revenue in EMEA declined roughly 30% against the first-half run rate during "
                         "Q3 2025. Two drivers explain most of the gap: the Stratus Cloud price cuts, which "
                         "lowered win rates in the mid-market, and the exit of reseller Brightline Partners on "
                         "1 July 2025.\n\n"
                         "DataVault and Insight Analytics performed in line with plan in EMEA. Mitigations "
                         "include a new partner recruitment programme and a competitive discount band.")),
            ],
        ),
        Scenario(
            key="apac_marketing_spike", kind="expense_spike", region="APAC", subject="Marketing",
            factors={"2025-03": 2.55},
            cause_keywords=["Lantern"],
            docs=[
                dict(doc_type="approval_memo", date="2025-02-10", region="APAC", department="Marketing",
                     title="Budget Approval: Project Lantern brand campaign (APAC)",
                     text=(
                         "The executive committee approved a one-time investment of USD 2.1 million for Project "
                         "Lantern, a brand awareness campaign in Japan and Australia.\n\n"
                         "Media buys, events and agency fees will be booked in March 2025 under APAC Marketing. "
                         "The spend is planned and non-recurring; the campaign targets enterprise awareness "
                         "for Cloud Suite and Insight Analytics.")),
                dict(doc_type="finance_commentary", date="2025-04-09", region="APAC", department="Marketing",
                     title="APAC Finance Variance Commentary — March 2025",
                     text=(
                         "APAC Marketing expenses for March 2025 were significantly above the monthly run rate. "
                         "The variance is fully explained by Project Lantern media buys and launch events in "
                         "Tokyo and Sydney, as approved in February.\n\n"
                         "No other APAC department showed a material variance. Marketing spend is expected to "
                         "return to the normal run rate in April 2025.")),
            ],
        ),
        Scenario(
            key="na_ops_spike", kind="expense_spike", region="North America", subject="Operations",
            factors={"2025-09": 1.95, "2025-10": 1.65},
            cause_keywords=["Memphis", "flood"],
            docs=[
                dict(doc_type="incident_report", date="2025-08-29", region="North America",
                     department="Operations",
                     title="Incident Report: Flood at Memphis fulfilment center",
                     text=(
                         "On 27 August 2025 flash flooding damaged the Memphis fulfilment center, the primary "
                         "hardware fulfilment site for North America.\n\n"
                         "Inventory was relocated to temporary third-party warehousing in Nashville and Dallas. "
                         "To meet customer commitments, Operations switched to expedited freight for all "
                         "FieldOps Mobile device shipments until the site reopens, expected in late October 2025.")),
                dict(doc_type="insurance_claim", date="2025-09-22", region="North America",
                     department="Operations",
                     title="Insurance Claim Filing: Memphis flood business interruption",
                     text=(
                         "Operations has filed a business interruption claim covering expedited freight, "
                         "temporary warehousing and clean-up costs following the Memphis flood.\n\n"
                         "Incremental North America Operations costs are estimated at USD 1.4 million in "
                         "September 2025 and USD 0.9 million in October 2025. Reimbursement is expected in Q1 2026.")),
                dict(doc_type="qbr", date="2025-10-10", region="North America", department="Operations",
                     title="North America Q3 2025 Quarterly Business Review",
                     text=(
                         "Revenue in North America grew in line with plan across all four product lines.\n\n"
                         "Operations expenses rose sharply in September because of the Memphis fulfilment "
                         "center flood, which forced expedited freight and temporary warehousing. Costs should "
                         "normalise once the site reopens.")),
            ],
        ),
        Scenario(
            key="latam_fieldops_decline", kind="revenue_decline", region="LATAM", subject="FieldOps Mobile",
            factors={"2025-10": 0.66, "2025-11": 0.60, "2025-12": 0.63},
            cause_keywords=["real", "billing"],
            docs=[
                dict(doc_type="treasury_note", date="2025-09-26", region="LATAM",
                     title="Treasury Note: Brazilian real depreciation and LATAM reporting impact",
                     text=(
                         "The Brazilian real depreciated 22% against the US dollar during September 2025. "
                         "Because most LATAM contracts are billed in local currency, USD-reported revenue for "
                         "LATAM will be reduced from October onwards.\n\n"
                         "FieldOps Mobile is most exposed, since nearly all of its LATAM customers are in "
                         "Brazil. Treasury recommends evaluating USD-denominated pricing for new contracts.")),
                dict(doc_type="postmortem", date="2025-11-04", region="LATAM", product="FieldOps Mobile",
                     department="IT",
                     title="Post-mortem: LATAM billing platform migration delays",
                     text=(
                         "The migration of LATAM accounts to the new billing platform in October 2025 failed "
                         "to generate invoices for roughly 40% of FieldOps Mobile customers for six weeks.\n\n"
                         "Revenue recognition for those invoices slipped, deepening the revenue decline that "
                         "was already caused by currency depreciation. Root cause: incomplete tax-code mapping "
                         "for Brazilian municipalities. Fix deployed 2 December 2025.")),
                dict(doc_type="qbr", date="2026-01-12", region="LATAM", product="FieldOps Mobile",
                     title="LATAM Q4 2025 Quarterly Business Review",
                     text=(
                         "FieldOps Mobile revenue in LATAM fell more than a third in Q4 2025. The decline "
                         "combines the Brazilian real depreciation with invoicing delays from the billing "
                         "platform migration.\n\n"
                         "Customer retention remained stable; the issue is pricing currency and billing, not "
                         "demand. Other LATAM products were broadly flat.")),
            ],
        ),
        Scenario(
            key="na_it_spike", kind="expense_spike", region="North America", subject="IT",
            factors={"2024-11": 2.2},
            cause_keywords=["pipeline", "autoscaling"],
            docs=[
                dict(doc_type="postmortem", date="2024-12-03", region="North America", department="IT",
                     title="Post-incident Review: Runaway data pipeline cloud costs",
                     text=(
                         "A misconfigured autoscaling policy in the analytics ETL pipeline launched thousands "
                         "of idle compute nodes between 4 and 26 November 2024.\n\n"
                         "The incident generated approximately USD 1.1 million of excess cloud compute charges "
                         "in North America IT for November 2024. The policy has been corrected and budget alerts "
                         "were added.")),
                dict(doc_type="policy", date="2024-12-16", region="North America", department="IT",
                     title="FinOps Guardrails Rollout",
                     text=(
                         "Following the November 2024 pipeline cost incident, IT is rolling out FinOps "
                         "guardrails: hard autoscaling ceilings, daily anomaly alerts on cloud spend, and "
                         "mandatory tagging for all compute resources.\n\n"
                         "Owners: Platform Engineering and IT Finance.")),
            ],
        ),
    ]


# =============================================================================== helpers
def _quarter_months(year: int, q: int) -> tuple[str, str]:
    return f"{year}-{3 * q - 2:02d}", f"{year}-{3 * q:02d}"


MONTH_NAMES = ["January", "February", "March", "April", "May", "June", "July", "August", "September",
               "October", "November", "December"]


def _rand_date(rng: random.Random, start: date, end: date) -> str:
    return (start + timedelta(days=rng.randint(0, (end - start).days))).isoformat()


# =============================================================================== structured data
def generate_business_data(db: Database, scenarios: list[Scenario], rng: random.Random) -> None:
    revenue_rows, expense_rows = [], []
    rev_factor = {(s.region, s.subject): s.factors for s in scenarios if s.kind == "revenue_decline"}
    exp_factor = {(s.region, s.subject): s.factors for s in scenarios if s.kind == "expense_spike"}

    for t, month in enumerate(MONTHS):
        m = int(month[5:])
        season = 1.06 if m == 12 else (1.03 if m in (3, 6, 9) else 1.0)
        for region in REGIONS:
            for product in PRODUCTS:
                base = PRODUCT_BASE[product] * REGION_SCALE[region] * (1.01 ** t) * season
                value = base * rng.gauss(1.0, 0.022)
                value *= rev_factor.get((region, product), {}).get(month, 1.0)
                units = int(value / PRODUCT_PRICE[product])
                cogs = value * rng.uniform(0.28, 0.34)
                revenue_rows.append((month, region, product, round(value, 2), units, round(cogs, 2)))
            for dept in DEPARTMENTS:
                base = DEPT_BASE[dept] * REGION_SCALE[region] * (1.006 ** t)
                value = base * rng.gauss(1.0, 0.03)
                value *= exp_factor.get((region, dept), {}).get(month, 1.0)
                expense_rows.append((month, region, dept, round(value, 2)))

    db.create_schema()
    db.insert_revenue(revenue_rows)
    db.insert_expenses(expense_rows)


# =============================================================================== documents
@dataclass
class _DocSpec:
    doc: dict
    qa: list[tuple[str, list[str]]] = field(default_factory=list)  # questions answered by this doc


def generate_documents(scenarios: list[Scenario], rng: random.Random) -> tuple[list[Document], list[EvalCase]]:
    specs: list[_DocSpec] = []

    # ---- 1. scenario (causal) documents
    scenario_doc_index: dict[str, list[int]] = {}
    for s in scenarios:
        scenario_doc_index[s.key] = []
        for d in s.docs:
            scenario_doc_index[s.key].append(len(specs))
            specs.append(_DocSpec(doc=d))

    # ---- 2. travel & expense policies (unique per-diem facts)
    for region in REGIONS:
        per_diem = rng.choice([65, 70, 75, 80, 85, 90, 95])
        hotel_cap = rng.choice([180, 190, 210, 230, 250])
        approver = rng.choice(["regional finance director", "VP of Finance", "country controller"])
        specs.append(_DocSpec(
            doc=dict(doc_type="policy", date="2024-01-15", region=region, department="Finance",
                     title=f"{region} Travel and Expense Policy",
                     text=(f"This policy governs business travel for {region} employees of {COMPANY}.\n\n"
                           f"The daily meal per diem in {region} is USD {per_diem}. Hotel stays are capped at "
                           f"USD {hotel_cap} per night outside capital cities. Expenses above USD 2,500 require "
                           f"approval from the {approver}.\n\n"
                           f"Receipts must be submitted within 30 days of travel.")),
            qa=[(f"What is the meal per diem allowance for employees travelling in {region}?", [str(per_diem)]),
                (f"Who must approve large travel expenses over 2,500 dollars in {region}?", [approver])],
        ))

    # ---- 3. product release notes (unique feature names)
    features = ["Smart Sync", "Zero-Trust Vault", "Offline Forms", "Anomaly Lens", "Bulk Import", "SSO Federation",
                "Geo Routing", "Audit Trail Export", "Predictive Restock", "Dark Mode", "Usage Metering",
                "Field Signature Capture", "Row-Level Security", "Query Cache", "Edge Backup", "Shift Planner",
                "Natural Language Search", "Retention Policies", "Barcode Scanner", "Cost Explorer",
                "Workflow Builder", "Key Rotation", "Route Optimizer", "Forecast Studio"]
    rng.shuffle(features)
    fi = 0
    for product in PRODUCTS:
        for k in range(6):
            major, minor = 3 + k // 3, (k % 3) * 2
            feature = features[fi]
            fi += 1
            d = _rand_date(rng, date(2024, 1, 10) + timedelta(days=120 * k), date(2024, 3, 1) + timedelta(days=120 * k))
            specs.append(_DocSpec(
                doc=dict(doc_type="release_notes", date=d, product=product, department="R&D",
                         title=f"{product} {major}.{minor} Release Notes",
                         text=(f"{product} version {major}.{minor} is now generally available.\n\n"
                               f"Highlight: {feature}, which customers requested most often in the last "
                               f"product advisory council. This release also includes performance improvements "
                               f"and {rng.randint(12, 48)} bug fixes.\n\n"
                               f"Upgrade guidance: no downtime is required for SaaS tenants.")),
                qa=[(f"Which {product} release introduced {feature}?", [f"{major}.{minor}"])],
            ))

    # ---- 4. regional QBRs (non-anomalous quarters: performance in line)
    anomalous_qbrs = {("EMEA", 2025, 3), ("North America", 2025, 3), ("LATAM", 2025, 4)}
    themes = ["pipeline coverage improved", "renewal rates were stable", "enterprise deal sizes grew",
              "partner-sourced bookings increased", "net retention stayed above target",
              "cross-sell of Insight Analytics accelerated"]
    for region in REGIONS:
        for year in (2024, 2025):
            for q in (1, 2, 3, 4):
                if (region, year, q) in anomalous_qbrs:
                    continue
                theme = rng.choice(themes)
                specs.append(_DocSpec(doc=dict(
                    doc_type="qbr", date=f"{year + (q == 4)}-{(3 * q + 1) % 12 or 12:02d}-0{rng.randint(5, 9)}",
                    region=region, department="Sales",
                    title=f"{region} Q{q} {year} Quarterly Business Review",
                    text=(f"{region} results for Q{q} {year} were broadly in line with plan. Highlights: {theme}, "
                          f"and customer satisfaction remained above 8 out of 10.\n\n"
                          f"No material variances were reported for Cloud Suite, DataVault, FieldOps Mobile or "
                          f"Insight Analytics. Operating expenses tracked budget within normal tolerance."))))

    # ---- 5. department budget reviews (H1/H2) — includes deliberate red herrings
    for dept in DEPARTMENTS:
        for region in REGIONS:
            for year in (2024, 2025):
                for half in (1, 2):
                    note = rng.choice([
                        "Spend tracked within 3% of budget.",
                        "A vendor contract renewal added a modest 3% price uplift, absorbed within budget.",
                        "Two open roles were filled; headcount is now at plan.",
                        "Small timing differences in accruals were reversed the following month.",
                        "Training and conference costs were slightly below plan.",
                    ])
                    specs.append(_DocSpec(doc=dict(
                        doc_type="budget_review",
                        date=f"{year}-{'07' if half == 1 else '12'}-{rng.randint(10, 20)}",
                        region=region, department=dept,
                        title=f"{region} {dept} Budget Review H{half} {year}",
                        text=(f"Budget review for {dept} in {region}, first half of {year}." if half == 1 else
                              f"Budget review for {dept} in {region}, second half of {year}.")
                        + f"\n\n{note} The team does not expect material changes to the run rate.")))

    # ---- 6. customer case studies
    customers = ["Northwind Freight", "Aurora Health", "Blue Mesa Energy", "Cobalt Retail", "Delta Agritech",
                 "Evergreen Utilities", "Fjord Shipping", "Granite Insurance", "Harbor Logistics", "Ionic Labs",
                 "Juniper Telecom", "Kestrel Mining", "Lumen Pharma", "Meridian Bank", "Nimbus Airlines",
                 "Orchid Hotels", "Pioneer Rail", "Quasar Media", "Redwood Construction", "Summit Foods"]
    for i, cust in enumerate(customers):
        product = PRODUCTS[i % len(PRODUCTS)]
        region = REGIONS[(i * 3) % len(REGIONS)]
        metric = rng.choice(["reduced reporting time by", "cut data storage costs by",
                             "improved technician productivity by", "lowered churn by"])
        pct = rng.randint(18, 61)
        specs.append(_DocSpec(
            doc=dict(doc_type="case_study", date=_rand_date(rng, date(2024, 2, 1), date(2025, 11, 30)),
                     region=region, product=product, department="Marketing",
                     title=f"Customer Case Study: {cust}",
                     text=(f"{cust} adopted {product} across its {region} operations.\n\n"
                           f"Within nine months the company {metric} {pct}%. The deployment was led by Helix "
                           f"professional services and completed in {rng.randint(6, 16)} weeks.")),
            qa=[(f"What improvement did {cust} achieve with {product}?", [f"{pct}%"])],
        ))

    # ---- 7. vendor contracts
    vendors = [("Atlas Freight", "Operations"), ("CloudPeak Hosting", "IT"), ("Brightwave Media", "Marketing"),
               ("Summit Staffing", "Sales"), ("Quantum Labs", "R&D"), ("Ironclad Security", "IT"),
               ("Crescent Print", "Marketing"), ("Vector Logistics", "Operations"), ("Nova Analytics", "R&D"),
               ("Beacon Events", "Marketing"), ("Polar Data Centers", "IT"), ("Swift Couriers", "Operations")]
    for vendor, dept in vendors:
        region = rng.choice(REGIONS)
        term = rng.choice([12, 24, 36])
        value = rng.choice([180_000, 240_000, 410_000, 560_000, 720_000])
        specs.append(_DocSpec(
            doc=dict(doc_type="contract", date=_rand_date(rng, date(2024, 1, 5), date(2025, 6, 30)),
                     region=region, department=dept, access="finance,procurement",
                     title=f"Vendor Contract Summary: {vendor}",
                     text=(f"{COMPANY} signed a {term}-month agreement with {vendor} for {dept} services in "
                           f"{region}.\n\nTotal contract value is USD {value:,}. Pricing is fixed for the term with "
                           f"a 30-day termination-for-convenience clause.")),
            qa=[(f"How long is the agreement with {vendor}?", [f"{term}-month"])],
        ))

    # ---- 8. minor IT/security incidents (unrelated)
    systems = ["VPN gateway", "email relay", "HR portal", "CRM sync job", "wiki search index", "badge readers",
               "expense app", "build servers", "status page", "SSO provider"]
    for sysname in systems:
        mins = rng.randint(14, 180)
        region = rng.choice(REGIONS)
        specs.append(_DocSpec(
            doc=dict(doc_type="incident_report", date=_rand_date(rng, date(2024, 1, 1), date(2025, 12, 1)),
                     region=region, department="IT",
                     title=f"Incident Summary: {sysname} outage",
                     text=(f"The {sysname} serving {region} was unavailable for {mins} minutes. "
                           f"Root cause was an expired certificate; it was renewed and monitoring was added.\n\n"
                           f"No customer data was affected and no financial impact was recorded.")),
            qa=[(f"How long was the {sysname} outage?", [f"{mins} minutes"])],
        ))

    # ---- 9. HR / people announcements
    hr_topics = [("Parental Leave Update", "parental leave increases to", "weeks", (16, 26)),
                 ("Learning Stipend", "the annual learning stipend is", "USD", (800, 2500)),
                 ("Remote Work Policy", "employees may work remotely up to", "days per week", (2, 4)),
                 ("Wellness Program", "the wellness reimbursement is", "USD per quarter", (100, 300)),
                 ("Volunteer Days", "every employee receives", "paid volunteer days", (2, 5)),
                 ("Referral Bonus", "the employee referral bonus is", "USD", (1500, 5000)),
                 ("Sabbatical Program", "employees with five years of tenure may take", "weeks of sabbatical", (4, 8)),
                 ("Commuter Benefit", "the monthly commuter subsidy is", "USD", (60, 150)),
                 ("Home Office Allowance", "the one-time home office allowance is", "USD", (300, 900)),
                 ("Mentorship Program", "the mentorship program pairs new hires for", "months", (3, 9))]
    for title, phrase, unit, (lo, hi) in hr_topics:
        val = rng.randint(lo, hi)
        fact = f"{val} {unit}" if unit not in ("USD", "USD per quarter") else f"USD {val}"
        specs.append(_DocSpec(
            doc=dict(doc_type="hr_announcement", date=_rand_date(rng, date(2024, 1, 1), date(2025, 10, 1)),
                     department="People",
                     title=f"People Announcement: {title}",
                     text=(f"Effective next quarter, {phrase} {fact}.\n\n"
                           f"This applies to all regions. Contact your People Partner with questions.")),
            qa=[(f"What does the {title.lower()} provide?", [str(val)])],
        ))

    # ---- 10. strategy memos
    for i, (topic, body) in enumerate([
        ("FY2025 Strategic Priorities", "Our three priorities are expanding partner-led growth, improving gross "
         "margin through automation, and scaling Insight Analytics in APAC."),
        ("Pricing Council Charter", "The pricing council reviews list price changes quarterly and approves any "
         "discount band deeper than 20%."),
        ("Data Governance Charter", "All financial metrics must be traceable to a system of record; the data "
         "governance board meets monthly."),
        ("FY2026 Planning Guidance", "Plans should assume 9% revenue growth and flat headcount outside R&D."),
        ("Partner Program Redesign", "The redesigned partner program introduces gold and platinum tiers with "
         "higher margins for certified resellers."),
        ("AI Assistant Usage Guidelines", "Employees may use approved AI assistants for drafting; outputs used "
         "in financial reporting must cite their sources."),
    ]):
        specs.append(_DocSpec(
            doc=dict(doc_type="strategy_memo", date=f"{2024 + i // 3}-{(i % 3) * 4 + 1:02d}-15",
                     department="Executive", access="executive", title=topic, text=f"{body}\n\nIssued by the Office of the CEO."),
            qa=[(f"What does the {topic} say?", [])],
        ))

    # ---- assign ids, build eval cases
    docs: list[Document] = []
    cases: list[EvalCase] = []
    for idx, spec in enumerate(specs):
        doc_id = f"DOC-{idx + 1:04d}"
        d = dict(spec.doc)
        if "access" in d:
            d["access"] = [x.strip() for x in d["access"].split(",")]
        docs.append(Document(doc_id=doc_id, **d))
        for q, kws in spec.qa:
            cases.append(EvalCase(case_id=f"R{len(cases) + 1:03d}", kind="retrieval", question=q,
                                  gold_doc_ids=[doc_id], gold_keywords=kws))

    # scenario retrieval questions (multi-gold)
    scen_questions = {
        "emea_cloud_decline": ["Why did Cloud Suite revenue fall in EMEA in Q3 2025?",
                               "What happened with the Brightline Partners reseller agreement?",
                               "How did Stratus Cloud pricing affect our EMEA win rate?"],
        "apac_marketing_spike": ["Why were APAC marketing expenses so high in March 2025?",
                                 "What is Project Lantern?"],
        "na_ops_spike": ["What caused the jump in North America operations costs in September 2025?",
                         "What happened at the Memphis fulfilment center?"],
        "latam_fieldops_decline": ["Why did FieldOps Mobile revenue drop in LATAM at the end of 2025?",
                                   "What went wrong with the LATAM billing platform migration?"],
        "na_it_spike": ["Why did North America IT cloud spend spike in November 2024?",
                        "What FinOps guardrails were introduced after the pipeline incident?"],
    }
    for s in scenarios:
        gold = [docs[i].doc_id for i in scenario_doc_index[s.key]]
        for q in scen_questions[s.key]:
            cases.append(EvalCase(case_id=f"R{len(cases) + 1:03d}", kind="retrieval", question=q,
                                  gold_doc_ids=gold, gold_keywords=[]))
    return docs, cases


def write_document(doc: Document, folder) -> None:
    meta = doc.model_dump(exclude={"text", "source_path"})
    meta["access"] = ", ".join(doc.access)
    header = ["---"] + [f"{k}: {v}" for k, v in meta.items() if v is not None] + ["---"]
    (folder / f"{doc.doc_id}.md").write_text("\n".join(header) + f"\n# {doc.title}\n\n{doc.text}\n", encoding="utf-8")


# =============================================================================== data eval cases
def generate_data_cases(db: Database, rng: random.Random, start_index: int) -> list[EvalCase]:
    cases: list[EvalCase] = []

    def add(q: str, value: float):
        cases.append(EvalCase(case_id=f"D{start_index + len(cases):03d}", kind="data", question=q,
                              gold_value=round(value, 2)))

    for _ in range(8):
        r, y, q = rng.choice(REGIONS), rng.choice([2024, 2025]), rng.randint(1, 4)
        s, e = _quarter_months(y, q)
        add(f"What was total revenue for {r} in Q{q} {y}?", db.total("revenue", regions=[r], start=s, end=e))
    for _ in range(8):
        r, d, m = rng.choice(REGIONS), rng.choice(DEPARTMENTS), rng.choice(MONTHS)
        add(f"How much did {r} spend on {d} in {MONTH_NAMES[int(m[5:]) - 1]} {m[:4]}?",
            db.total("expenses", regions=[r], subjects=[d], start=m, end=m))
    for _ in range(6):
        p, r, y = rng.choice(PRODUCTS), rng.choice(REGIONS), rng.choice([2024, 2025])
        add(f"What was {p} revenue in {r} during {y}?",
            db.total("revenue", regions=[r], subjects=[p], start=f"{y}-01", end=f"{y}-12"))
    for _ in range(5):
        d, y, q = rng.choice(DEPARTMENTS), rng.choice([2024, 2025]), rng.randint(1, 4)
        s, e = _quarter_months(y, q)
        add(f"What were total {d} expenses across all regions in Q{q} {y}?",
            db.total("expenses", subjects=[d], start=s, end=e))
    for _ in range(4):
        p, y, q = rng.choice(PRODUCTS), rng.choice([2024, 2025]), rng.randint(1, 4)
        s, e = _quarter_months(y, q)
        add(f"What was the gross margin for {p} in Q{q} {y}?", db.total("gross_margin", subjects=[p], start=s, end=e))
    return cases


# =============================================================================== entrypoint
def seed(settings: Settings | None = None, force: bool = True) -> dict:
    settings = settings or get_settings()
    rng = random.Random(SEED)
    settings.data_dir.mkdir(parents=True, exist_ok=True)
    if force:
        if settings.db_path.exists():
            settings.db_path.unlink()
        if settings.docs_dir.exists():
            shutil.rmtree(settings.docs_dir)
    settings.docs_dir.mkdir(parents=True, exist_ok=True)

    scenarios = _scenarios()
    db = Database(settings.db_path)
    generate_business_data(db, scenarios, rng)

    docs, retrieval_cases = generate_documents(scenarios, rng)
    for d in docs:
        write_document(d, settings.docs_dir)

    data_cases = generate_data_cases(db, rng, start_index=1)
    investigation_cases = [
        EvalCase(case_id=f"I{i + 1:03d}", kind="investigation",
                 question=f"Investigate the {s.kind.replace('_', ' ')} in {s.region} {s.subject}",
                 gold_keywords=s.cause_keywords,
                 anomaly_key={"kind": s.kind, "region": s.region, "subject": s.subject,
                              "first_month": min(s.factors)})
        for i, s in enumerate(scenarios)
    ]
    all_cases = retrieval_cases + data_cases + investigation_cases
    settings.eval_path.write_text(json.dumps([c.model_dump() for c in all_cases], indent=2), encoding="utf-8")
    summary = {"documents": len(docs), "eval_cases": len(all_cases), "retrieval_cases": len(retrieval_cases),
               "data_cases": len(data_cases), "investigation_cases": len(investigation_cases),
               "db": str(settings.db_path)}
    return summary


if __name__ == "__main__":
    print(json.dumps(seed(), indent=2))
