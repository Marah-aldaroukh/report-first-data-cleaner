# Report-First AI Data Cleaning Pipeline

A data profiling and interactive cleaning tool built with Python, Pandas, and the Google Gemini API (`agent.py`).

It generates a data quality report first so you can review findings, then prompts you interactively in the terminal to apply cleaning choices safely and log results.

## Key Features
- Report-first workflow: generates a quality report before applying cleaning actions.
- Interactive CLI prompts to guide cleaning choices step by step.
- Protects ID and code columns (such as `Order ID`, `Customer ID`, `Product ID`) during numeric string conversion.
- Preserves statistical outliers instead of dropping them automatically.
- Prints a `BEFORE vs AFTER` summary in the terminal and saves execution logs (`cleaning_log.txt`).
- Supports passing a CSV file path via command line (defaults to `sales_data.csv`).

## How to Run
1. Install dependencies:
   `pip install -r requirements.txt`
2. Create a `.env` file with your key:
   `GEMINI_API_KEY=your_api_key_here`
3. Run the script:
   `python agent.py sales_data.csv`

## Sample Output Summary
- Dataset before cleaning: 9994 rows x 21 cols
- Dataset after cleaning: 9993 rows x 21 cols
- Duplicates mode: content (removed 1 rows)
- Protected ID/Code columns skipped from numeric conversion: ['Order ID', 'Customer ID', 'Product ID']
- Date columns parsed: ['Order Date', 'Ship Date']
- Outliers policy: Preserved (not dropped)