#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import io, csv, json, time, zipfile, hashlib, re
from io import BytesIO
from typing import List, Dict, Any, Optional
import requests
import pandas as pd
import streamlit as st

# =========================
# Config & constants
# =========================
BASE = "https://www.metaculus.com"
API  = f"{BASE}/api"

# 🔒 Token Metaculus hardcodé (demandé par l'utilisateur)
METACULUS_TOKEN = "a5217e06384668c082997ec2d5b0c68945497b43"

# Modèle OpenRouter par défaut
OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
DEFAULT_MODEL  = "openai/gpt-4o-mini"

# UI
st.set_page_config(page_title="Metaculus Tournament Comment Scorer", page_icon="🔮", layout="wide")
st.title("🔮 Metaculus — Tournament Comment Scorer (Streamlit)")

# =========================
# Prompts & few-shots
# =========================
SYSTEM_PROMPT = (
    "You are a strict rater for a forecasting forum.\n\n"
    "Return ONLY valid JSON with keys:\n"
    "- score (integer 1..5)\n"
    "- rationale (string, <=180 chars)\n"
    "- flags (object with booleans: off_topic, toxicity, low_effort, has_evidence, likely_ai)\n"
    "- evidence_urls (array of http/https URLs; <=5, deduplicated; MUST be [] if has_evidence=false)\n\n"
    "Core principle: A good comment ties facts/arguments to how to update the forecast.\n"
    "Edge rules: be conservative; rationale <=180 chars; output JSON only.\n"
)

FEWSHOTS = [
    {"role": "user", "content": "TEXT: Thanks for sharing!"},
    {"role": "assistant", "content": json.dumps({
        "score": 1,
        "rationale": "Trivial acknowledgement only.",
        "flags": {"off_topic": False, "toxicity": False, "low_effort": True, "has_evidence": False, "likely_ai": False},
        "evidence_urls": []
    })},
    {"role": "user", "content": "TEXT: Anyone who thinks this will happen is an idiot."},
    {"role": "assistant", "content": json.dumps({
        "score": 1,
        "rationale": "Toxic with no evidence.",
        "flags": {"off_topic": False, "toxicity": True, "low_effort": True, "has_evidence": False, "likely_ai": False},
        "evidence_urls": []
    })},
    {"role": "user", "content": "TEXT: Turnout fell 3–5% vs 2020 in key counties (CSV). I estimate P(win)=0.56."},
    {"role": "assistant", "content": json.dumps({
        "score": 4,
        "rationale": "Quantified comparison with evidence pointer.",
        "flags": {"off_topic": False, "toxicity": False, "low_effort": False, "has_evidence": True, "likely_ai": False},
        "evidence_urls": []
    })},
]

UA_DLZIP = {
    "User-Agent": "metaculus-project-dl/1.0 (+python-requests)",
    "Accept": "application/zip,application/octet-stream,*/*;q=0.8",
    "Referer": f"{BASE}/api/",
}
UA_JSON = {"User-Agent": "metaculus-json/1.0 (+python-requests)"}

# =========================
# Helpers
# =========================
def decode_bytes_to_text(data: bytes) -> str:
    for enc in ("utf-8", "utf-8-sig", "latin-1"):
        try:
            return data.decode(enc)
        except Exception:
            pass
    return data.decode("utf-8", "replace")

def openrouter_headers(api_key: str) -> Dict[str, str]:
    return {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "Accept": "application/json",
        "User-Agent": "metaculus-comments-llm-scorer/1.1",
        "X-Title": "Metaculus Comment Scorer (streamlit)",
        "Referer": "https://localhost",
    }

def parse_json_relaxed(s: str) -> Any:
    s = s.strip()
    try:
        return json.loads(s)
    except Exception:
        pass
    m = re.search(r"```(?:json)?\s*(.*?)\s*```", s, flags=re.DOTALL | re.IGNORECASE)
    if m:
        cand = m.group(1).strip()
        try:
            return json.loads(cand)
        except Exception:
            s = cand
    # single {...}
    depth = 0; start = s.find("{")
    if start != -1:
        for i in range(start, len(s)):
            if s[i] == "{": depth += 1
            elif s[i] == "}":
                depth -= 1
                if depth == 0:
                    try: return json.loads(s[start:i+1])
                    except Exception: break
    return None

def call_openrouter(messages: List[Dict[str, str]], api_key: str,
                    model: str = DEFAULT_MODEL, max_tokens: int = 220,
                    temperature: float = 0.0, retries: int = 3) -> Dict[str, Any]:
    payload = {"model": model, "messages": messages,
               "temperature": temperature, "top_p": 1, "max_tokens": max_tokens}
    last = None
    for k in range(retries):
        try:
            r = requests.post(OPENROUTER_URL, headers=openrouter_headers(api_key), json=payload, timeout=120)
            if r.status_code == 429:
                wait = float(r.headers.get("Retry-After", "2") or 2.0)
                time.sleep(min(wait, 10)); continue
            r.raise_for_status()
            data = r.json()
            if "error" in data:
                raise RuntimeError(str(data["error"]))
            choices = data.get("choices") or []
            if not choices: raise RuntimeError("No choices in response")
            content = choices[0].get("message", {}).get("content", "") or ""
            parsed = parse_json_relaxed(content) or {}
            return parsed if isinstance(parsed, dict) else {}
        except Exception as e:
            last = e
            time.sleep(0.7 * (k + 1))
    raise RuntimeError(f"OpenRouter failed after retries: {last!r}")

def robust_get(url: str, params: Optional[Dict[str, Any]] = None,
               headers: Optional[Dict[str, str]] = None, retries: int = 3) -> requests.Response:
    last = None
    for k in range(retries):
        try:
            r = requests.get(url, params=params or {}, headers=headers or UA_JSON, timeout=30)
            if r.status_code == 429:
                wait = float(r.headers.get("Retry-After", "1") or 1.0)
                time.sleep(min(wait, 10)); continue
            r.raise_for_status(); return r
        except Exception as e:
            last = e; time.sleep(0.6 * (k + 1))
    raise RuntimeError(f"GET failed after retries: {last!r} @ {url}")

def parse_question_csv_rows(data: bytes) -> List[Dict[str, Any]]:
    """
    Retourne une liste de dicts: {post_id:int, question_id:Optional[int], title:str, url:str}
    S'appuie sur 'Post ID' + 'Question Title' + 'Question URL' du CSV exporté.
    """
    text = decode_bytes_to_text(data)
    reader = csv.DictReader(io.StringIO(text))
    rows = []

    def parse_int(x):
        if x is None: return None
        s = str(x).strip().replace("\u00a0","").replace(",","")
        if not s: return None
        try: return int(float(s))
        except Exception:
            m = re.search(r'\d+', s); return int(m.group(0)) if m else None

    for row in reader:
        qid  = parse_int(row.get("Question ID") or row.get("question_id") or row.get("id"))
        pid  = parse_int(row.get("Post ID")     or row.get("post_id"))
        title = (row.get("Question Title") or row.get("title") or "").strip()
        url   = (row.get("Question URL")   or row.get("url")   or "").strip()
        if not url and qid: url = f"{BASE}/questions/{qid}/"
        if not url and pid: url = f"{BASE}/posts/{pid}/"
        if pid is None:     continue
        rows.append({"post_id": pid, "question_id": qid, "title": title, "url": url})
    return rows

def fetch_comments_for_post(post_id: int, max_comments: int = 200, page_limit: int = 100) -> List[Dict[str, Any]]:
    url = f"{API}/comments/"
    params = {"post": post_id, "limit": page_limit, "offset": 0, "is_private": "false", "sort": "-created_at"}
    out: List[Dict[str, Any]] = []
    next_url: Optional[str] = None
    while True:
        r = robust_get(next_url or url, None if next_url else params, UA_JSON)
        data = r.json()
        batch = data.get("results") or []
        out.extend(batch)
        if len(out) >= max_comments: return out[:max_comments]
        next_url = data.get("next")
        if not next_url:
            if batch and len(batch) >= page_limit:
                params["offset"] = params.get("offset", 0) + page_limit
                next_url = None
            else:
                break
    return out

def build_messages_for_comment(qtitle: str, qurl: str, comment_text: str,
                               cid: int, aid: Optional[int], votes: Optional[int]) -> List[Dict[str, str]]:
    u = (
        "Rate this comment for quality.\n\n"
        f"QUESTION_TITLE: {qtitle}\nQUESTION_URL: {qurl}\n\n"
        f"COMMENT_ID: {cid}\nAUTHOR_ID: {aid}\nVOTE_SCORE: {votes}\nTEXT:\n{comment_text}\n\n"
        'Return JSON: {"score":1|2|3|4|5,"rationale":"...",'
        '"flags":{"off_topic":bool,"toxicity":bool,"low_effort":bool,"has_evidence":bool,"likely_ai":bool},'
        '"evidence_urls":["..."]}'
    )
    return [{"role": "system", "content": SYSTEM_PROMPT}] + FEWSHOTS + [{"role": "user", "content": u}]

# =========================
# Sidebar — only 3 inputs
# =========================
with st.sidebar:
    st.header("⚙️ Settings")
    or_key = st.text_input("OpenRouter API key", type="password")
    project_id = st.number_input("Tournament / Project ID", min_value=1, value=32821, step=1)
    n_questions = st.number_input("How many questions to score (from CSV)", min_value=1, value=10, step=1)
    run = st.button("▶️ Run scoring", type="primary", use_container_width=True)

# =========================
# Main run
# =========================
if run:
    if not or_key:
        st.error("OpenRouter API key requise.")
        st.stop()

    # 1) Download project ZIP → question_data.csv
    with st.status("Downloading project data…", expanded=False) as status:
        url = f"{BASE}/api/projects/{int(project_id)}/download-data/"
        headers = dict(UA_DLZIP)
        headers["Authorization"] = f"Token {METACULUS_TOKEN}"
        params = {"include_comments": "false", "include_scores": "false"}

        r = requests.get(url, headers=headers, params=params, timeout=90)
        st.write(f"[GET] {r.url} → {r.status_code} {r.headers.get('content-type')}")
        if r.status_code != 200:
            preview = (r.text or "")[:300].replace("\n", " ")
            status.update(label="Download failed", state="error")
            st.error(f"Downloading refused. Aperçu: {preview}")
            st.stop()

        zf = zipfile.ZipFile(BytesIO(r.content))
        names = zf.namelist()
        target = next((n for n in names if n.lower().endswith("question_data.csv")), None)
        if not target:
            status.update(label="CSV missing", state="error")
            st.error(f"'question_data.csv' introuvable dans l’archive. Fichiers présents: {names}")
            st.stop()

        data = zf.read(target)
        status.update(label="CSV extracted", state="complete")

    # 2) Parse CSV rows → post_id / qid / title / url
    rows = parse_question_csv_rows(data)
    if not rows:
        st.error("Aucun enregistrement exploitable (Post ID manquant).")
        st.stop()

    rows_sel = rows[: int(n_questions)]
    st.success(f"{len(rows_sel)} question(s) sélectionnée(s) (sur {len(rows)} présentes dans le CSV).")
    df_preview = pd.DataFrame(rows_sel)
    with st.expander("Selected questions (from CSV)"):
        st.dataframe(df_preview, use_container_width=True, height=240)

    # 3) Fetch comments + score via OpenRouter
    MAX_COMMENTS_PER_QUESTION = 200  # demandé minimalisme UI → constante
    cache_scores: Dict[str, Dict[str, Any]] = {}
    out_rows: List[Dict[str, Any]] = []

    prog = st.progress(0.0, text="Scoring in progress…")
    for i, item in enumerate(rows_sel, 1):
        pid = int(item["post_id"])
        qid = item.get("question_id")
        title = item.get("title") or (f"Question {qid}" if qid else f"Post {pid}")
        qurl  = item.get("url")   or (f"{BASE}/questions/{qid}/" if qid else f"{BASE}/posts/{pid}/")

        st.info(f"[{i}/{len(rows_sel)}] Fetching comments for Post {pid}…")
        comments = fetch_comments_for_post(pid, max_comments=MAX_COMMENTS_PER_QUESTION, page_limit=100)
        st.write(f"→ {len(comments)} comment(s) fetched")

        for c in comments:
            text = (c.get("text") or "").strip()
            if not text:
                continue
            key = hashlib.sha256(text.encode("utf-8")).hexdigest()
            if key in cache_scores:
                resp = cache_scores[key]
            else:
                msgs = build_messages_for_comment(title, qurl, text, c.get("id"),
                                                  (c.get("author") or {}).get("id"), c.get("vote_score"))
                try:
                    resp = call_openrouter(msgs, or_key, model=DEFAULT_MODEL, max_tokens=220, temperature=0.0, retries=3)
                except Exception as e:
                    st.warning(f"OpenRouter error on comment {c.get('id')}: {e}")
                    resp = {}
                cache_scores[key] = resp

            try:
                score = int(max(1, min(5, round(float(resp.get("score", 3))))))
            except Exception:
                score = 3

            flags = resp.get("flags") or {}
            ev    = resp.get("evidence_urls") or []
            a     = c.get("author") or {}

            out_rows.append({
                "poster_id": a.get("id"),
                "poster_username": a.get("username") or a.get("name") or "",
                "comment_id": c.get("id"),
                "market_id": qid or pid,    # conserve qid si dispo, sinon pid
                "post_id": pid,
                "ai_score": score,
                "rationale": resp.get("rationale", ""),
                "flags": json.dumps(flags, ensure_ascii=False),
                "evidence_urls": ";".join(ev),
                "comment_text": text,
                "question_title": title,
                "question_url": qurl,
            })

        prog.progress(i / len(rows_sel))

    if not out_rows:
        st.warning("Aucun commentaire scoré.")
        st.stop()

    # 4) Show & download
    df = pd.DataFrame(out_rows)
    st.success(f"✅ Done — {len(df)} commentaires scorés.")
    st.dataframe(df, use_container_width=True, height=420)

    csv_bytes = df.to_csv(index=False).encode("utf-8")
    st.download_button(
        "⬇️ Download scores (CSV)",
        data=csv_bytes,
        file_name=f"metaculus_project_{int(project_id)}_comment_scores.csv",
        mime="text/csv",
        use_container_width=True,
        type="primary",
    )

    # Aggregations (optionnel mais utile)
    with st.expander("Aggregations"):
        by_post = (
            df.groupby(["post_id","market_id","question_title","question_url"])
              .agg(n_comments=("ai_score","size"),
                   avg_score=("ai_score","mean"),
                   p_low=("ai_score", lambda x: (x<=2).mean()),
                   p_high=("ai_score", lambda x: (x>=4).mean()))
              .reset_index()
        )
        by_author = (
            df.groupby(["poster_id","poster_username"])
              .agg(n_comments=("ai_score","size"),
                   avg_score=("ai_score","mean"),
                   p_low=("ai_score", lambda x: (x<=2).mean()),
                   p_high=("ai_score", lambda x: (x>=4).mean()))
              .reset_index()
        )
        st.subheader("By post")
        st.dataframe(by_post, use_container_width=True)
        st.download_button("Download by post (CSV)", by_post.to_csv(index=False).encode("utf-8"),
                           file_name=f"metaculus_project_{int(project_id)}_by_post.csv", mime="text/csv")
        st.subheader("By commenter")
        st.dataframe(by_author, use_container_width=True)
        st.download_button("Download by commenter (CSV)", by_author.to_csv(index=False).encode("utf-8"),
                           file_name=f"metaculus_project_{int(project_id)}_by_commenter.csv", mime="text/csv")

else:
    st.info("Entrez votre **OpenRouter API key**, l’**ID du tournoi/projet**, le **nombre de questions**, puis cliquez sur **Run scoring**.")
