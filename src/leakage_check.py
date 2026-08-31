import pandas as pd
from pathlib import Path
import tldextract

def get_registered_domain(url):
    ext = tldextract.extract(url)
    return ext.domain + "." + ext.suffix


DATA_DIR = Path(__file__).resolve().parent.parent / "data"

LEGITPHISH_CSV = DATA_DIR / "legitphish_converted.csv"
CUSTOM_CSV = DATA_DIR / "best_latest_dataset_extended.csv"

df_legit = pd.read_csv(LEGITPHISH_CSV)
df_custom = pd.read_csv(CUSTOM_CSV)

print("Original LegitPhish size:", len(df_legit))

# -------------------------------
# 1. Exact URL overlap
# -------------------------------
url_overlap = set(df_custom["url"]).intersection(set(df_legit["url"]))

print("\nExact URL overlap:")
print("Count:", len(url_overlap))
print("Percentage:",
      len(url_overlap) / len(df_legit) * 100)

# حذف URL تکراری
df_legit = df_legit[
    ~df_legit["url"].isin(url_overlap)
]

print("\nAfter removing exact URLs:")
print("Size:", len(df_legit))


# -------------------------------
# 2. Registered domain overlap
# -------------------------------
custom_domains = set(
    df_custom["url"].apply(get_registered_domain)
)

legit_domains_before = set(
    df_legit["url"].apply(get_registered_domain)
)

domain_overlap = custom_domains.intersection(
    legit_domains_before
)

print("\nDomain overlap:")
print("Count:", len(domain_overlap))

# تعداد URLهایی که این دامنه‌ها را دارند
affected_urls = df_legit[
    df_legit["url"]
    .apply(get_registered_domain)
    .isin(domain_overlap)
]

print("Affected URLs:", len(affected_urls))
print("Percentage:",
      len(affected_urls) / len(df_legit) * 100)


# حذف domain overlap
df_legit = df_legit[
    ~df_legit["url"]
    .apply(get_registered_domain)
    .isin(custom_domains)
]


print("\nFinal cleaned LegitPhish size:")
print(len(df_legit))


# ذخیره فایل نهایی
OUTPUT = DATA_DIR / "legitphish_clean.csv"

df_legit.to_csv(
    OUTPUT,
    index=False
)

print("\nSaved:", OUTPUT)

#The original LegitPhish dataset contained 101,218 URLs. 
# To prevent potential leakage, 50 exact URL duplicates (0.049%) and 2,349 URLs sharing registered domains with 
# the training dataset (2.32%) were removed. The final leakage-free evaluation set contained 98,815 URLs