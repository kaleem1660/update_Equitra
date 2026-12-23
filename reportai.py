"""Annual-report intelligence for EQUITRA X: PDF text extraction + Claude analysis (with offline demo mode)."""
import json
import re

import requests
import streamlit as st

MODEL = "claude-sonnet-5-5"
KEYWORDS = ["statement of financial position", "balance sheet", "profit or loss", "income statement", "earnings per share",
            "dividend", "auditor", "emphasis of matter", "going concern", "principal risks", "risk", "outlook",
            "directors' report", "chairman"]

SYSTEM = ("You are an equity research analyst for the Pakistan Stock Exchange. Read the annual-report excerpts and return ONLY valid JSON "
          "with keys: company, fiscal_year, revenue, net_income, assets, equity, debt, shares_mn, eps, dps (numbers; money in PKR million "
          "except eps and dps in PKR; null if not found), summary (3 sentences), strengths (list), risks (list), red_flags (list, e.g. going "
          "concern doubt, qualified audit opinion, sharply rising debt), outlook (1-2 sentences), view (BUY, HOLD or SELL, educational only), "
          "view_reason (one sentence). Never invent numbers.")

SAMPLE_TEXT = (
    "Demo Energy Ltd Annual Report 2025. Directors' report: revenue rose to PKR 250,000 million and profit after tax reached PKR 60,000 million. "
    "The Board recommended a final cash dividend of PKR 12 per share, in line with our policy of distributing about 40% of earnings. "
    "Principal risks: volatility in oil prices, circular debt build-up in the energy chain, rupee depreciation and changes in taxation. "
    "Outlook: management plans new drilling campaigns and expects stable production, subject to timely recovery of receivables. "
    "Auditor's report: unmodified opinion; emphasis of matter on overdue receivables from state-owned entities.")

SAMPLE = {
    "company": "Demo Energy Ltd (sample report)", "fiscal_year": "2025", "revenue": 250000, "net_income": 60000, "assets": 700000,
    "equity": 420000, "debt": 60000, "shares_mn": 2000, "eps": 30, "dps": 12,
    "summary": "Demo Energy grew revenue and profit in 2025 and keeps a steady dividend policy. Balance sheet leverage is low. "
               "Overdue receivables from state entities are the main concern.",
    "strengths": ["Profit of PKR 60bn with healthy margins", "Low debt compared with equity", "Consistent dividend (PKR 12 per share)"],
    "risks": ["Oil price volatility", "Circular debt and delayed receivables", "Rupee depreciation and tax changes"],
    "red_flags": ["Auditor emphasis of matter on overdue receivables"],
    "outlook": "Management expects stable production and plans new drilling, if receivables are recovered on time.",
    "view": "HOLD", "view_reason": "Solid fundamentals, but receivable risk limits the upside until cash recovery improves.",
    "_text": SAMPLE_TEXT,
}


def get_key():
    try:
        return st.secrets["ANTHROPIC_API_KEY"]
    except Exception:
        return None


def claude(system, user, key, max_tokens=1800):
    r = requests.post("https://api.anthropic.com/v1/messages", timeout=90,
                      headers={"x-api-key": key, "anthropic-version": "2023-06-01", "content-type": "application/json"},
                      json={"model": MODEL, "max_tokens": max_tokens, "system": system, "messages": [{"role": "user", "content": user}]})
    r.raise_for_status()
    return r.json()["content"][0]["text"]


def extract_pages(file):
    from pypdf import PdfReader
    return [(p.extract_text() or "") for p in PdfReader(file).pages]


def pick_sections(pages, limit=60000):
    """Annual reports are long: keep the pages richest in financial/risk keywords, within a size limit."""
    score = lambda i: sum(pages[i].lower().count(k) for k in KEYWORDS)
    chosen, total = [], 0
    for i in sorted(range(len(pages)), key=lambda i: -score(i)):
        if total + len(pages[i]) <= limit:
            chosen.append(i)
            total += len(pages[i])
    return "\n\n".join(f"[Page {i + 1}]\n{pages[i]}" for i in sorted(chosen))


def analyse_report(text, key):
    out = claude(SYSTEM, text, key)
    return json.loads(re.search(r"\{.*\}", out, re.S).group(0))


def find_snippets(text, q, k=3):
    words = set(re.findall(r"[a-z]{4,}", q.lower()))
    chunks = [text[i:i + 800] for i in range(0, max(len(text), 1), 700)]
    chunks.sort(key=lambda c: -len(words & set(re.findall(r"[a-z]{4,}", c.lower()))))
    return chunks[:k]


def ask_report(q, R, key):
    snippets = find_snippets(R.get("_text", ""), q, 5 if key else 3)
    if key:
        try:
            ctx = "\n---\n".join(snippets)
            return claude("Answer only from the annual-report excerpts and summary given. If the answer is not there, say so. "
                          "Keep it short and remind that this is educational, not financial advice.",
                          f"Summary: {R.get('summary', '')}\n\nExcerpts:\n{ctx}\n\nQuestion: {q}", key, 600)
        except Exception:
            pass
    return "**Most relevant passages (demo mode, no API key):**\n\n" + "\n\n".join(f"> {s.strip()}" for s in snippets)
