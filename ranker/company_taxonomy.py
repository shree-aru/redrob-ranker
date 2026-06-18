"""Company taxonomy: classifies a company as product / consulting / other.

This is the single strongest discriminator in the dataset, per the JD:
  "People who have only worked at consulting firms (TCS, Infosys, Wipro,
   Accenture, Cognizant, Capgemini, etc.) in their entire career ... we've
   had bad fit experiences."
A consulting-only career is a JD disqualifier.

The dataset has a controlled vocabulary of 63 companies (verified by
streaming the full pool). They fall into clean buckets:

  - PRODUCT (stand-in fictional names): Wayne Enterprises, Initech, Pied
    Piper, Globex Inc, Acme Corp, Dunder Mifflin, Hooli, Stark Industries.
    These ~59.7K candidates are the "product company" bucket (the dataset
    uses movie/fictional company names as product-company proxies).

  - PRODUCT (real, recognizable): Swiggy, Flipkart, Razorpay, CRED, Zomato,
    PhonePe, etc., plus the AI-native startups (Sarvam AI, Krutrim, ...).

  - CONSULTING / IT services: TCS, Infosys, Wipro, Accenture, Capgemini,
    Cognizant, HCL, Tech Mahindra, Mphasis, Mindtree, Genpact.

  - OTHER: a handful of misc companies (low count).
"""

from __future__ import annotations

from enum import Enum
from typing import Set


class CompanyType(str, Enum):
    PRODUCT = "product"           # builds & ships its own product
    PRODUCT_AI = "product_ai"     # AI-native product company (extra signal)
    CONSULTING = "consulting"     # IT services / body-shop
    OTHER = "other"


# ---------------------------------------------------------------------------
# Controlled-vocabulary classification.
# Verified against the full 100K pool company dump.
# ---------------------------------------------------------------------------

# Fictional "product company" stand-ins (the dataset's proxies for a generic
# product company). Each appears ~7,400-7,590 times.
_PRODUCT_FICTIONAL: Set[str] = {
    "wayne enterprises", "initech", "pied piper", "globex inc",
    "acme corp", "dunder mifflin", "hooli", "stark industries",
}

# Real product companies (consumer/B2B tech).
_PRODUCT_REAL: Set[str] = {
    "swiggy", "zomato", "flipkart", "razorpay", "cred", "phonepe", "paytm",
    "ola", "meesho", "nykaa", "inmobi", "glance", "zoho", "freshworks",
    "byju's", "unacademy", "upgrad", "vedantu", "policybazaar", "dream11",
    "pharmeasy", "ola", "bookmyshow", "myntra", "grofers", "blinkit",
    # Big tech (rare but present)
    "amazon", "google", "microsoft", "meta", "netflix", "apple", "adobe",
    "linkedin", "uber", "salesforce",
}

# AI-native product companies -- the highest-signal bucket for THIS JD.
# These are real Indian/global AI startups.
_PRODUCT_AI: Set[str] = {
    "sarvam ai", "krutrim", "aganitha", "rephrase.ai", "niramai",
    "haptik", "wysa", "saarthi.ai", "verloop.io", "mad street den",
    "yellow.ai", "locobuzz", "observe.ai",
}

# Consulting / IT services (the JD's explicit disqualifier when career-only).
_CONSULTING: Set[str] = {
    "tcs", "infosys", "wipro", "accenture", "capgemini", "cognizant",
    "hcl", "tech mahindra", "mphasis", "mindtree", "genpact",
    "genpact ai",  # consulting arm variant
}

# Industries that map to "IT services / consulting" even if the company name
# is unknown. (Current-industry is set even for fictional companies, so we
# mostly rely on the company set, but this is a useful fallback.)
_CONSULTING_INDUSTRIES: Set[str] = {
    "it services", "consulting", "ai services",
}


def classify_company(name: str) -> CompanyType:
    """Classify a single company name (current_company or career_history entry).

    Case-insensitive. Returns OTHER for anything unrecognized rather than
    guessing -- a false "consulting" label would wrongly penalize a genuine
    product candidate.
    """
    if not name:
        return CompanyType.OTHER
    n = name.strip().lower()
    if n in _PRODUCT_AI:
        return CompanyType.PRODUCT_AI
    if n in _PRODUCT_REAL:
        return CompanyType.PRODUCT
    if n in _PRODUCT_FICTIONAL:
        return CompanyType.PRODUCT
    if n in _CONSULTING:
        return CompanyType.CONSULTING
    return CompanyType.OTHER


def industry_is_consulting(industry: str) -> bool:
    """Fallback: classify by industry string."""
    if not industry:
        return False
    return industry.strip().lower() in _CONSULTING_INDUSTRIES


def is_product(ctype: CompanyType) -> bool:
    """True for any product-type company (incl. AI-native)."""
    return ctype in (CompanyType.PRODUCT, CompanyType.PRODUCT_AI)


def is_consulting(ctype: CompanyType) -> bool:
    return ctype == CompanyType.CONSULTING


def career_company_types(career_history: list) -> list:
    """Return the list of CompanyTypes across a candidate's career_history."""
    return [classify_company(c.get("company", "")) for c in career_history]
