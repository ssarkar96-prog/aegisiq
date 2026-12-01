"""Business catalog shared by the seed generator, NLU and tools."""

COMPANY = "Helix Dynamics"

REGIONS = ["North America", "EMEA", "APAC", "LATAM"]
REGION_ALIASES = {
    "north america": "North America", "usa": "North America", "americas": "North America",
    "emea": "EMEA", "europe": "EMEA",
    "apac": "APAC", "asia": "APAC", "asia pacific": "APAC", "asia-pacific": "APAC",
    "latam": "LATAM", "latin america": "LATAM", "south america": "LATAM",
    # countries / demonyms → region (used for entity resolution and claim consistency checks)
    "united states": "North America", "canada": "North America", "american": "North America",
    "germany": "EMEA", "france": "EMEA", "united kingdom": "EMEA", "european": "EMEA", "uk": "EMEA",
    "japan": "APAC", "australia": "APAC", "india": "APAC", "singapore": "APAC", "asian": "APAC",
    "brazil": "LATAM", "brazilian": "LATAM", "mexico": "LATAM", "argentina": "LATAM",
}
CASE_SENSITIVE_ALIASES = {"US": "North America", "IT": "IT"}

PRODUCTS = ["Cloud Suite", "DataVault", "FieldOps Mobile", "Insight Analytics"]
PRODUCT_ALIASES = {
    "cloud suite": "Cloud Suite",
    "datavault": "DataVault", "data vault": "DataVault",
    "fieldops mobile": "FieldOps Mobile", "fieldops": "FieldOps Mobile", "field ops": "FieldOps Mobile",
    "insight analytics": "Insight Analytics",
}

DEPARTMENTS = ["Marketing", "Operations", "IT", "Sales", "R&D"]
DEPARTMENT_ALIASES = {
    "marketing": "Marketing",
    "operations": "Operations", "ops": "Operations", "logistics": "Operations", "fulfilment": "Operations",
    "fulfillment": "Operations",
    "it": "IT", "infrastructure": "IT", "cloud spend": "IT", "cloud costs": "IT",
    "sales": "Sales",
    "r&d": "R&D", "research": "R&D", "engineering": "R&D", "research and development": "R&D",
    "sales team": "Sales", "sales department": "Sales", "advertising": "Marketing", "warehousing": "Operations",
}

METRIC_SYNONYMS = {
    "revenue": ["revenue", "revenues", "sales", "sell", "sold", "selling", "income", "turnover", "top line",
                "bookings", "earn", "earned", "make", "made"],
    "expenses": ["expenses", "expense", "spend", "spent", "spending", "cost", "costs", "opex", "outlay"],
    "units": ["units", "unit", "shipped", "ship", "volume"],
    "gross_margin": ["gross margin", "margin"],
}

MONTHS = [f"{y}-{m:02d}" for y in (2024, 2025) for m in range(1, 13)]
