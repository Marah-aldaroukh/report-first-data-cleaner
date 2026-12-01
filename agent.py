from datetime import datetime
import os
import re
import sys
from dotenv import load_dotenv
from google import genai
import pandas as pd

load_dotenv()
api_key = os.getenv("GEMINI_API_KEY")
client = genai.Client(api_key=api_key)

DEFAULT_FILE = "sales_data.csv"
FILE_PATH = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_FILE


def get_text_columns(dataframe: pd.DataFrame) -> list[str]:
  return [
      col
      for col in dataframe.columns
      if pd.api.types.is_object_dtype(dataframe[col])
      or pd.api.types.is_string_dtype(dataframe[col])
  ]


# 1. قراءة البيانات
df = pd.read_csv(FILE_PATH, encoding="latin1")

# 2. توحيد أسماء الأعمدة وتنظيف الفراغات للأعمدة النصية
df.columns = [col.strip() for col in df.columns]
text_cols = get_text_columns(df)
extra_spaces_cols = {}

for col in text_cols:
  raw_series = df[col].dropna().astype(str)
  multi_space_cnt = int(
      raw_series.apply(lambda x: bool(re.search(r"\s{2,}", x))).sum()
  )
  lead_trail_cnt = int(raw_series.apply(lambda x: x != x.strip()).sum())
  if multi_space_cnt > 0 or lead_trail_cnt > 0:
    extra_spaces_cols[col] = {
        "leading_or_trailing_spaces": lead_trail_cnt,
        "multiple_internal_spaces": multi_space_cnt,
    }

  cleaned_col = df[col].astype(str).str.strip()
  cleaned_col = cleaned_col.apply(
      lambda x: re.sub(r"\s{2,}", " ", x) if pd.notna(x) else x
  )
  df[col] = cleaned_col
  df.loc[df[col].str.lower().isin(["", "nan", "none", "null"]), col] = pd.NA

# 3. كشف القيم الشاذة (Outliers) للأعمدة الرقمية باستخدام IQR
numeric_cols = df.select_dtypes(include="number").columns
outliers_summary = {}

for col in numeric_cols:
  series = df[col].dropna()
  if len(series) > 0:
    q1 = series.quantile(0.25)
    q3 = series.quantile(0.75)
    iqr = q3 - q1
    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr
    outlier_count = int(((df[col] < lower) | (df[col] > upper)).sum())
    outliers_summary[col] = {
        "count": outlier_count,
        "lower_bound": round(float(lower), 2),
        "upper_bound": round(float(upper), 2),
        "min": round(float(series.min()), 2),
        "max": round(float(series.max()), 2),
    }

# 4. فحص القيم السالبة أو الصفرية ونطاقات النسب
logic_issues = {}
for col in numeric_cols:
  neg_count = int((df[col] < 0).sum())
  zero_count = int((df[col] == 0).sum())
  if neg_count > 0 or zero_count > 0:
    logic_issues[col] = {
        "negative_count": neg_count,
        "zero_count": zero_count,
    }

rate_out_of_unit_bounds = {}
for col in numeric_cols:
  if any(k in col.lower() for k in ["discount", "rate", "pct", "percent"]):
    out_cnt = int(((df[col] < 0) | (df[col] > 1)).sum())
    if out_cnt > 0:
      rate_out_of_unit_bounds[col] = out_cnt

# 5. فحص التواريخ
date_issues = {}
parsed_dates = {}
today = pd.Timestamp(datetime.now().date())

for col in df.columns:
  if "date" in col.lower():
    dt_series = pd.to_datetime(df[col], errors="coerce")
    parsed_dates[col] = dt_series
    invalid_parse = int(dt_series.isna().sum() - df[col].isna().sum())
    future_dates = int((dt_series > today).sum())
    min_dt = dt_series.min()
    max_dt = dt_series.max()
    date_issues[col] = {
        "invalid_date_format": max(0, invalid_parse),
        "future_dates_after_today": future_dates,
        "min_date": str(min_dt.date()) if pd.notna(min_dt) else "N/A",
        "max_date": str(max_dt.date()) if pd.notna(max_dt) else "N/A",
    }

ship_before_order_count = None
order_col = next((c for c in parsed_dates if "order" in c.lower()), None)
ship_col = next((c for c in parsed_dates if "ship" in c.lower()), None)
if order_col and ship_col:
  valid_pair = parsed_dates[order_col].notna() & parsed_dates[ship_col].notna()
  ship_before_order_count = int(
      (
          parsed_dates[ship_col][valid_pair]
          < parsed_dates[order_col][valid_pair]
      ).sum()
  )

# 6. فحص التكرارات الكاملة وبدون أعمدة المعرف
exact_dups = int(df.duplicated().sum())
non_id_cols = [
    c for c in df.columns if "row id" not in c.lower() and c.lower() != "id"
]
content_dups = (
    int(df.duplicated(subset=non_id_cols).sum())
    if len(non_id_cols) < len(df.columns)
    else exact_dups
)

# 7. تجميع ملخص لـ Gemini
summary = {
    "shape": df.shape,
    "columns": list(df.columns),
    "dtypes": df.dtypes.astype(str).to_dict(),
    "missing_values": df.isnull().sum().to_dict(),
    "exact_duplicate_rows": exact_dups,
    "content_duplicate_rows_excluding_id": content_dups,
    "outliers_iqr": outliers_summary,
    "negative_and_zero_values": logic_issues,
    "rate_out_of_0_1_bounds": rate_out_of_unit_bounds,
    "text_spacing_issues": extra_spaces_cols,
    "date_checks": date_issues,
    "ship_date_before_order_date_count": ship_before_order_count,
    "sample_rows": df.head(5).to_dict(orient="records"),
}

prompt = f"""
You are a senior data analyst reviewing a dataset before cleaning.
Based on the statistical summary, logic checks, date checks, and sample rows below,
write a clean, structured cleaning decision report using clear numbered sections and bullet points:

1. Missing Values Strategy (per column: drop, impute median/mode, or fill 'Unknown' where appropriate)
2. Duplicate Rows Strategy (exact duplicates vs content duplicates)
3. Logic, Range & Negative/Zero Values Review (distinguish valid losses like negative Profit from invalid negative quantities/sales, out-of-range rates, or illogical dates)
4. Date & Data Type Standardization (including numeric strings with currency/commas, while keeping IDs/postal codes non-numeric)
5. Text Formatting & Outliers Strategy (IQR bounds; keep genuine extreme values unless clearly erroneous)

Keep decisions practical, concise, and easy to scan.

Dataset summary:
{summary}
"""

# 8. استدعاء Gemini مع سكيب تلقائي عند الفشل
models_to_try = ["gemini-2.5-flash", "gemini-3.5-flash"]
ai_section_text = (
    "Skipped: Gemini models were unavailable or busy during this run."
)

for model_name in models_to_try:
  try:
    response = client.models.generate_content(
        model=model_name,
        contents=prompt,
    )
    if response and response.text:
      ai_section_text = f"(Model: {model_name})\n\n{response.text.strip()}"
      print(f"\n(Used model: {model_name})")
      break
  except Exception as e:
    print(f"Skipping {model_name} due to error: {e}")

# 9. تنسيق التقرير النهائي
outliers_lines = (
    "\n".join([
        f"  - {col}: {info['count']} outliers | IQR: [{info['lower_bound']},"
        f" {info['upper_bound']}] | Min/Max: {info['min']} / {info['max']}"
        for col, info in outliers_summary.items()
    ])
    or "  - None"
)

logic_lines = (
    "\n".join([
        f"  - {col}: negative={info['negative_count']},"
        f" zero={info['zero_count']}"
        for col, info in logic_issues.items()
    ])
    or "  - No negative or zero values found"
)

rate_lines = (
    "\n".join([
        f"  - {col}: {cnt} values outside [0, 1]"
        for col, cnt in rate_out_of_unit_bounds.items()
    ])
    or "  - No rate/discount out-of-range issues detected"
)

spacing_lines = (
    "\n".join([
        f"  - {col}: leading/trailing={info['leading_or_trailing_spaces']},"
        f" multi-spaces={info['multiple_internal_spaces']}"
        for col, info in extra_spaces_cols.items()
    ])
    or "  - No extra whitespace issues detected"
)

date_lines = (
    "\n".join([
        f"  - {col}: range [{info['min_date']} -> {info['max_date']}],"
        f" future_dates={info['future_dates_after_today']},"
        f" bad_format={info['invalid_date_format']}"
        for col, info in date_issues.items()
    ])
    or "  - No date columns detected"
)

ship_order_line = (
    f"  - Ship Date earlier than Order Date: {ship_before_order_count}"
    if ship_before_order_count is not None
    else "  - Ship vs Order date comparison: N/A"
)

missing_lines = "\n".join(
    [f"  - {col}: {cnt}" for col, cnt in df.isnull().sum().items()]
)

divider = "=" * 55
report_text = f"""{divider}
DATA QUALITY & CLEANING REPORT (REPORT-FIRST)
Generated at: {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}
{divider}

[1] DATASET OVERVIEW
  - Source file: {FILE_PATH}
  - Rows: {df.shape[0]} | Columns: {df.shape[1]}
  - Exact duplicate rows: {exact_dups}
  - Content duplicate rows (excluding ID): {content_dups}

[2] MISSING VALUES PER COLUMN
{missing_lines}

[3] OUTLIERS SUMMARY (IQR METHOD)
{outliers_lines}

[4] LOGIC, RANGE & NEGATIVE/ZERO CHECK
{logic_lines}
{rate_lines}

[5] TEXT FORMATTING & DATE CONSISTENCY CHECK
{spacing_lines}
{date_lines}
{ship_order_line}

{divider}
AI CLEANING DECISIONS & RECOMMENDATIONS
{divider}

{ai_section_text}
"""

with open("cleaning_report.txt", "w", encoding="utf-8") as f:
  f.write(report_text)

print(
    "\nReport saved cleanly to: cleaning_report.txt (No data was modified yet)")

from datetime import datetime
import re
import sys
import pandas as pd

DEFAULT_FILE = "sales_data.csv"
FILE_PATH = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_FILE
OUTPUT_PATH = "cleaned_data.csv"
NON_NUMERIC_KEYWORDS = ("id", "code", "zip", "postal", "phone", "ssn", "account")


def get_text_columns(dataframe: pd.DataFrame) -> list[str]:
  return [
      col
      for col in dataframe.columns
      if pd.api.types.is_object_dtype(dataframe[col])
      or pd.api.types.is_string_dtype(dataframe[col])
  ]


def is_protected_non_numeric_col(col_name: str) -> bool:
  lower_name = col_name.lower()
  return any(keyword in lower_name for keyword in NON_NUMERIC_KEYWORDS)


df = pd.read_csv(FILE_PATH, encoding="latin1")
df.columns = [col.strip() for col in df.columns]

initial_rows, initial_cols = df.shape
initial_missing = int(df.isna().sum().sum())

print("=== Interactive Data Cleaning Execution ===")
print(
    f"File: {FILE_PATH} | Initial Shape: {initial_rows} rows x"
    f" {initial_cols} cols | Missing cells: {initial_missing}\n"
)

# 1. تنظيف الفراغات وتوحيد القيم الفارغة النصية
for col in get_text_columns(df):
  s = df[col].astype(str).str.strip()
  s = s.apply(lambda x: re.sub(r"\s{2,}", " ", x) if pd.notna(x) else x)
  df[col] = s
  df.loc[df[col].str.lower().isin(["", "nan", "none", "null"]), col] = pd.NA

# 2. تحويل الأعمدة الرقمية النصية مع استثناء المعرفات والرموز البريدية
clean_num_strings = (
    input(
        "Convert currency/comma numeric strings to numbers? (y/n) [default: y]: "
    )
    .strip()
    .lower()
    or "y"
)
converted_num_cols = []
skipped_code_cols = []

if clean_num_strings == "y":
  for col in get_text_columns(df):
    if is_protected_non_numeric_col(col):
      skipped_code_cols.append(col)
      continue
    non_na = df[col].dropna()
    if len(non_na) > 0:
      cleaned_candidate = non_na.str.replace(r"[$€£,\s]", "", regex=True)
      num_try = pd.to_numeric(cleaned_candidate, errors="coerce")
      if num_try.notna().mean() >= 0.8:
        full_num = pd.to_numeric(
            df[col].astype(str).str.replace(r"[$€£,\s]", "", regex=True),
            errors="coerce",
        )
        df[col] = full_num
        converted_num_cols.append(col)

# 3. حذف التكرارات
dup_mode = (
    input("Remove duplicates? (exact / content / none) [default: exact]: ")
    .strip()
    .lower()
    or "exact"
)
dups_removed = 0
if dup_mode == "exact":
  before = len(df)
  df = df.drop_duplicates()
  dups_removed = before - len(df)
elif dup_mode == "content":
  before = len(df)
  subset_cols = [
      c for c in df.columns if "row id" not in c.lower() and c.lower() != "id"
  ]
  df = df.drop_duplicates(subset=subset_cols if subset_cols else None)
  dups_removed = before - len(df)

# 4. معالجة القيم المفقودة في الأعمدة الرقمية
numeric_cols = df.select_dtypes(include="number").columns
num_missing_strategy = (
    input(
        "Numeric missing values strategy (median / mean / none) [default:"
        " median]: "
    )
    .strip()
    .lower()
    or "median"
)
filled_numeric = []
if num_missing_strategy in ["median", "mean"]:
  for col in numeric_cols:
    if df[col].isna().sum() > 0:
      val = (
          df[col].median()
          if num_missing_strategy == "median"
          else df[col].mean()
      )
      df[col] = df[col].fillna(val)
      filled_numeric.append(col)

# 5. معالجة القيم المفقودة في الأعمدة النصية
text_missing_strategy = (
    input(
        "Text missing values strategy (unknown / mode / none) [default:"
        " unknown]: "
    )
    .strip()
    .lower()
    or "unknown"
)
filled_text = []
if text_missing_strategy == "unknown":
  for col in get_text_columns(df):
    if df[col].isna().sum() > 0:
      df[col] = df[col].fillna("Unknown")
      filled_text.append(col)
elif text_missing_strategy == "mode":
  for col in get_text_columns(df):
    if df[col].isna().sum() > 0 and not df[col].mode().empty:
      df[col] = df[col].fillna(df[col].mode()[0])
      filled_text.append(col)

# 6. توحيد أعمدة التواريخ
parse_dates = (
    input("Parse columns containing 'date' as datetime? (y/n) [default: y]: ")
    .strip()
    .lower()
    or "y"
)
parsed_date_cols = []
if parse_dates == "y":
  for col in df.columns:
    if "date" in col.lower():
      df[col] = pd.to_datetime(df[col], errors="coerce")
      parsed_date_cols.append(col)

# 7. الإبقاء على القيم الشاذة (Outliers) بدون حذف
df.to_csv(OUTPUT_PATH, index=False)

final_rows, final_cols = df.shape
final_missing = int(df.isna().sum().sum())

divider = "=" * 55
report_and_log = f"""{divider}
DATA CLEANING EXECUTION REPORT (BEFORE vs AFTER)
Timestamp: {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}
Source File: {FILE_PATH}
Output File: {OUTPUT_PATH}
{divider}

BEFORE: {initial_rows} rows x {initial_cols} cols | Missing cells: {initial_missing}
AFTER:  {final_rows} rows x {final_cols} cols | Missing cells: {final_missing}

ACTIONS APPLIED:
  - Duplicates mode: {dup_mode} (removed {dups_removed} rows)
  - Numeric strings converted: {converted_num_cols or "none"}
  - Protected ID/Code columns skipped from numeric conversion: {skipped_code_cols or "none"}
  - Numeric missing strategy: {num_missing_strategy} (updated: {filled_numeric or "none"})
  - Text missing strategy: {text_missing_strategy} (updated: {filled_text or "none"})
  - Date columns parsed: {parsed_date_cols or "none"}
  - Outliers policy: Preserved (not dropped)
{divider}
"""

with open("cleaning_log.txt", "w", encoding="utf-8") as f:
  f.write(report_and_log)

print(f"\nSaved '{OUTPUT_PATH}' and 'cleaning_log.txt' successfully.\n")
print(report_and_log)