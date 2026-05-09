# Truth Layer Fact-Check Agent

Truth Layer is a Streamlit web app that reads PDF documents, extracts checkable atomic claims, searches live evidence with Tavily, and asks Gemini to reconcile each claim against current reputable sources.

It is designed for portfolio demos and assignment-style "trap" documents that include stale statistics, hallucinated numbers, or impossible claims.

## Features

- Upload a PDF and extract specific claims from its text.
- Verify each claim with live Tavily search.
- Reconcile claim + evidence with Gemini 1.5 Flash or Gemini 1.5 Pro.
- Highlight each result as ✅ Verified, ⚠️ Inaccurate, or ❌ False.
- Prioritize current 2024-2025 evidence or newer.
- Flag suspiciously large or hallucinated numbers.
- Works locally and is ready for Streamlit Cloud deployment.

## Project Structure

```text
.
|-- app.py
|-- core_logic.py
|-- requirements.txt
`-- README.md
```

## Setup

1. Create and activate a virtual environment:

```bash
python -m venv .venv
.venv\Scripts\activate
```

2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Add API keys.

For local development, create a `.env` file:

```bash
GEMINI_API_KEY="your-gemini-api-key"
TAVILY_API_KEY="your-tavily-api-key"
```

You can also paste the keys directly into the Streamlit sidebar.

4. Run the app:

```bash
streamlit run app.py
```

## How It Works

1. **Extract**

   The app uses `pdfplumber` to pull selectable text from the uploaded PDF. Gemini then extracts "atomic claims": individual statistics, dates, financial figures, technical specs, market claims, and other concrete facts.

2. **Search**

   For each claim, the agent sends a search query to Tavily. Queries explicitly request current 2024-2025 evidence, newer data when available, and reputable sources.

3. **Reconcile**

   Gemini receives the original claim, nearby document context, Tavily's answer, and source snippets. It acts as a skeptical fact-checker and returns a structured judgment:

   - ✅ **Verified:** The claim matches current reputable data.
   - ⚠️ **Inaccurate:** The claim is stale, incomplete, or slightly wrong, and the app provides the current real fact.
   - ❌ **False:** Evidence is missing or directly contradicts the claim.

## Streamlit Cloud Deployment

1. Push these files to a GitHub repository:

```text
app.py
core_logic.py
requirements.txt
README.md
```

2. Go to [Streamlit Cloud](https://streamlit.io/cloud) and choose **New app**.

3. Connect your GitHub repository.

4. Set the main file path to:

```text
app.py
```

5. Add secrets in the Streamlit Cloud app settings:

```toml
GEMINI_API_KEY = "your-gemini-api-key"
TAVILY_API_KEY = "your-tavily-api-key"
```

6. Deploy the app.

After deployment, upload a PDF and run the agent. The sidebar will automatically use the configured secrets, while still allowing manual key entry for testing.

## Notes

- Scanned PDFs without selectable text need OCR before this app can verify their content.
- The app caps the number of claims per run so demos stay responsive and API usage remains predictable.
- The verification output depends on live search results and model reasoning, so important findings should still be reviewed by a human before publication.
