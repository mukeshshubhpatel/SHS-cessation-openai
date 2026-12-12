"""Add official, public-domain U.S. government guidance to the chatbot's knowledge base.

Sources (all U.S. federal government, public domain):
  - smokefree.gov / teen.smokefree.gov  (National Cancer Institute)
  - cancer.gov fact sheets               (National Cancer Institute)
  - fda.gov consumer update on quit products
  - medlineplus.gov                      (National Library of Medicine)
CDC pages block automated downloads, so they are not fetched here.

Step 1 (default): download, clean and chunk the pages into data/official_guidance.jsonl
Step 2 (--upload): upsert those passages into the Pinecone namespace (integrated embedding),
                   with ids "off-..." so they can be re-run or removed as a group.

Usage (from the repo root):
  python scripts/ingest_official_guidance.py
  PINECONE_API_KEY=... python scripts/ingest_official_guidance.py --upload
Env: PINECONE_API_KEY, PINECONE_INDEX_HOST (chatbot index), PINECONE_NAMESPACE (default kb-llama)
"""
import argparse
import hashlib
import json
import os
import re
import sys
import time
from pathlib import Path

import requests
from bs4 import BeautifulSoup

OUT = Path(__file__).resolve().parent.parent / "data" / "official_guidance.jsonl"
UA = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) "
                    "Chrome/130 Safari/537.36", "Accept-Language": "en-US,en;q=0.9"}

SF = "https://smokefree.gov"
TEEN = "https://teen.smokefree.gov"
PAGES = [
    # Secondhand smoke, children, pregnancy
    f"{SF}/quit-smoking/why-you-should-quit/secondhand-smoke",
    f"{SF}/quit-smoking/why-you-should-quit/how-smoking-harms-your-child",
    f"{SF}/quit-smoking/why-you-should-quit/health-effects",
    f"{SF}/quit-smoking/why-you-should-quit/benefits-of-quitting",
    f"{SF}/quit-smoking/why-you-should-quit/reasons-to-quit",
    f"{SF}/quit-smoking/quitting-while-pregnant",
    f"{SF}/quit-smoking/quitting-while-pregnant/how-quit-smoking-while-pregnant",
    f"{SF}/quit-smoking/quitting-while-pregnant/how-smoking-affects-babys-health",
    f"{SF}/quit-smoking/quitting-while-pregnant/myths-about-smoking-pregnancy",
    f"{SF}/quit-smoking/quitting-while-pregnant/stay-smokefree-after-giving-birth",
    f"{SF}/quit-smoking/quitting-while-pregnant/smoking-postpartum-depression",
    f"{SF}/challenges-when-quitting/stress/managing-parenting-stress",
    # Getting ready and quitting
    f"{SF}/quit-smoking/getting-started/prepare-to-quit",
    f"{SF}/quit-smoking/getting-started/tips-day-you-quit-smoking",
    f"{SF}/quit-smoking/getting-started/why-quitting-is-hard",
    f"{SF}/quit-smoking/getting-started/quitting-menthol-tobacco",
    f"{SF}/quit-smoking/getting-started/build-your-support/ask-for-help",
    f"{SF}/quit-smoking/getting-started/build-your-support/build-your-smokefree-team",
    f"{SF}/quit-smoking/getting-started/build-your-support/how-relationships-affect-your-quit",
    f"{SF}/quit-smoking/pick-your-path/i-want-to-quit",
    f"{SF}/quit-smoking/pick-your-path/my-quit-day",
    f"{SF}/quit-smoking/pick-your-path/i-recently-quit",
    f"{SF}/quit-smoking/pick-your-path/staying-quit",
    f"{SF}/build-your-quit-plan",
    # Medicines
    f"{SF}/tools-tips/quit-methods/medications-can-help-you-quit",
    f"{SF}/tools-tips/quit-methods/using-nicotine-replacement-therapy",
    f"{SF}/tools-tips/quit-methods/busting-nrt-myths",
    f"{SF}/tools-tips/quit-methods/explore-quit-methods",
    # Withdrawal, cravings, stress, mood, weight, slips
    f"{SF}/challenges-when-quitting/withdrawal/managing-nicotine-withdrawal",
    f"{SF}/challenges-when-quitting/cravings-triggers/how-manage-cravings",
    f"{SF}/challenges-when-quitting/cravings-triggers/know-your-triggers",
    f"{SF}/challenges-when-quitting/cravings-triggers/alcohol-smoking",
    f"{SF}/challenges-when-quitting/cravings-triggers/anxiety-smoking",
    f"{SF}/challenges-when-quitting/cravings-triggers/social-smoking",
    f"{SF}/challenges-when-quitting/stress/stress-smoking",
    f"{SF}/challenges-when-quitting/stress/coping-with-stress",
    f"{SF}/challenges-when-quitting/mood/smoking-depression",
    f"{SF}/challenges-when-quitting/weight-gain-appetite/manage-weight-gain",
    f"{SF}/challenges-when-quitting/stick-with-it/get-back-on-track",
    f"{SF}/challenges-when-quitting/stick-with-it/how-to-stay-smokefree",
    # Helping someone else quit (partner, grandparent, babysitter)
    f"{SF}/help-others-quit/how-to-support-someone-quitting",
    f"{SF}/help-others-quit/faqs-for-helping-someone-quit",
    # Text programs and vaping
    f"{SF}/tools-tips/text-programs/quit-for-good/smokefreetxt",
    f"{SF}/tools-tips/text-programs/quit-for-good/smokefreemom",
    f"{SF}/quit-vaping-resources/ecigs",
    f"{SF}/quit-vaping-resources/get-ready-to-quit-vaping",
    f"{SF}/quit-vaping-resources/nicotine-withdrawal-vaping",
    # Teens (for parents of teens who vape or smoke)
    f"{TEEN}/quit-vaping/how-to-quit-vaping",
    f"{TEEN}/quit-vaping/vaping-addiction-nicotine-withdrawal",
    f"{TEEN}/quit-vaping/deal-with-vape-cravings",
    f"{TEEN}/vaping-reality-check",
    # NCI, FDA, NLM
    "https://www.cancer.gov/about-cancer/causes-prevention/risk/tobacco/second-hand-smoke-fact-sheet",
    "https://www.cancer.gov/about-cancer/causes-prevention/risk/tobacco/cessation-fact-sheet",
    "https://www.fda.gov/consumers/consumer-updates/want-quit-smoking-fda-approved-and-fda-cleared-cessation-products-can-help",
    "https://medlineplus.gov/secondhandsmoke.html",
    # Parents of teens who vape; infant sleep
    "https://digitalmedia.hhs.gov/tobacco/educator_hub/prevention_tips",
    "https://magazine.medlineplus.gov/article/tips-for-talking-to-your-teen-about-vaping/",
    "https://nida.nih.gov/publications/drugfacts/vaping-devices-electronic-cigarettes",
    "https://www.fda.gov/tobacco-products/tobacco-products-ingredients-components/e-cigarettes-vapes-and-other-electronic-nicotine-delivery-systems-ends",
    "https://safetosleep.nichd.nih.gov/reduce-risk/reduce",
]

PUBLISHER = {
    "smokefree.gov": "Smokefree.gov (National Cancer Institute)",
    "teen.smokefree.gov": "Smokefree Teen (National Cancer Institute)",
    "www.cancer.gov": "National Cancer Institute",
    "www.fda.gov": "U.S. Food and Drug Administration",
    "medlineplus.gov": "MedlinePlus (National Library of Medicine)",
    "magazine.medlineplus.gov": "MedlinePlus Magazine (National Library of Medicine)",
    "digitalmedia.hhs.gov": "U.S. Department of Health and Human Services (FDA tips)",
    "nida.nih.gov": "National Institute on Drug Abuse",
    "safetosleep.nichd.nih.gov": "Safe to Sleep (NICHD, National Institutes of Health)",
}

DROP_LINE = re.compile(
    r"^(build my quit plan|get started|share|print|email|tweet|back to top|related (content|articles|resources)|sign up|download the|"
    r"take the quiz|last updated|reviewed|en español|skip to|menu|search|close|next|previous|"
    r"was this (page|information) helpful|\d+ min read)\b", re.I)


def page_text(url: str):
    r = requests.get(url, headers=UA, timeout=30)
    r.raise_for_status()
    soup = BeautifulSoup(r.content, "html.parser")  # bytes: let the page's own charset decide
    title = (soup.find("h1").get_text(" ", strip=True) if soup.find("h1") else
             (soup.title.get_text(strip=True) if soup.title else url)).strip()
    # smokefree.gov keeps the article in .syndicate/.article-content (there is no <main>)
    main = (soup.select_one(".syndicate") or soup.select_one(".article-content") or soup.find("main")
            or soup.find("article") or soup.body)
    for tag in main.find_all(["script", "style", "nav", "header", "footer", "form", "aside", "button",
                              "noscript", "svg", "iframe"]):
        tag.decompose()
    for tag in main.select("[class*=breadcrumb], [class*=share], [class*=related], [class*=footer], "
                           "[class*=nav], [id*=nav], [class*=quiz], [class*=signup], [class*=promo]"):
        tag.decompose()
    blocks, seen = [], set()
    for el in main.find_all(["h2", "h3", "h4", "p", "li"]):
        if el.name in ("p", "li") and el.find_parent("li") is not None and el.name == "p":
            continue
        txt = re.sub(r"\s+", " ", el.get_text(" ", strip=True)).strip()
        if len(txt) < 3 or DROP_LINE.match(txt) or txt in seen:
            continue
        seen.add(txt)
        if el.name in ("h2", "h3", "h4"):
            blocks.append(("h", txt))
        elif el.name == "li":
            blocks.append(("li", txt))
        else:
            blocks.append(("p", txt))
    return title, blocks


def chunk(title: str, blocks, target=1000):
    """Group blocks into ~1,000-character passages; each passage repeats its section heading."""
    chunks, cur, section = [], [], ""

    def flush():
        body = " ".join(cur).strip()
        if len(body) >= 120:
            head = f"{title}" + (f" - {section}" if section and section != title else "")
            chunks.append(f"{head}: {body}")

    for kind, txt in blocks:
        if kind == "h":
            if cur:
                flush()
                cur = []
            section = txt
            continue
        piece = f"- {txt}" if kind == "li" else txt
        if sum(len(c) + 1 for c in cur) + len(piece) > target and cur:
            flush()
            cur = []
        cur.append(piece)
    if cur:
        flush()
    return chunks


def build():
    OUT.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for url in PAGES:
        try:
            title, blocks = page_text(url)
        except Exception as exc:  # noqa: BLE001
            print(f"  skip {url}: {type(exc).__name__}: {exc}")
            continue
        host = re.sub(r"^https?://", "", url).split("/")[0]
        publisher = PUBLISHER.get(host, host)
        parts = chunk(title, blocks)
        for i, text in enumerate(parts):
            rid = "off-" + hashlib.md5(url.encode()).hexdigest()[:10] + f"-{i:02d}"
            rows.append({"_id": rid, "text": text, "source": f"{publisher}: {title}", "verified_source": url,
                         "document_name": title, "origin": "official", "age_relevance": "all"})
        print(f"  {len(parts):2d} passages  {title[:70]}")
        time.sleep(0.5)
    with OUT.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"Wrote {len(rows)} passages to {OUT}")


def upload():
    from pinecone import Pinecone
    rows = [json.loads(line) for line in OUT.read_text(encoding="utf-8").splitlines() if line.strip()]
    pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"])
    idx = pc.Index(host=os.environ.get("PINECONE_INDEX_HOST", "https://chatbot-73g0cht.svc.aped-4627-b74a.pinecone.io"))
    ns = os.environ.get("PINECONE_NAMESPACE", "kb-llama")
    for i in range(0, len(rows), 48):
        batch = rows[i:i + 48]
        for attempt in range(4):
            try:
                idx.upsert_records(ns, batch)
                break
            except Exception as exc:  # noqa: BLE001
                if attempt == 3:
                    raise
                print(f"  retry after {type(exc).__name__}")
                time.sleep(5 * (attempt + 1))
        print(f"  upserted {i + len(batch)}/{len(rows)}")
    print(f"Done: {len(rows)} official passages in namespace {ns!r}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--upload", action="store_true", help="upsert data/official_guidance.jsonl to Pinecone")
    args = ap.parse_args()
    upload() if args.upload else build()
    sys.exit(0)
