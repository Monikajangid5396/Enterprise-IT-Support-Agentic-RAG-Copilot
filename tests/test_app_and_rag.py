"""Automated backend, ingestion, retrieval, and E2E RAG test suite.

Run offline unit checks:
    .venv\\Scripts\\python.exe tests/test_app_and_rag.py --offline

Run full end-to-end tests against a running backend (default: http://127.0.0.1:8082):
    .venv\\Scripts\\python.exe tests/test_app_and_rag.py --e2e --base-url http://127.0.0.1:8082
"""

import argparse
import json
import sys
import tempfile
import urllib.error
import urllib.request
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.core.config import get_settings


def http_request(
    url: str,
    method: str = "GET",
    data: bytes | None = None,
    headers: dict[str, str] | None = None,
    timeout: int = 90,
) -> tuple[int, str]:
    req = urllib.request.Request(url, data=data, headers=headers or {}, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, resp.read().decode("utf-8", errors="replace")
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read().decode("utf-8", errors="replace")


def run_offline_checks() -> None:
    import app.main  # noqa: F401
    from app.api.routes import health
    from app.rag.vectorstore import EMBEDDING_DIMENSION, FASTEMBED_MODEL, get_embeddings, get_fastembed_namespace
    from app.services.ingestion import chunk_documents, load_file

    settings = get_settings()
    assert settings.embedding_model == FASTEMBED_MODEL, f"Unexpected model: {settings.embedding_model}"
    assert get_fastembed_namespace().endswith("-fastembed")

    forbidden = ("torch", "sentence_transformers", "langchain_huggingface", "transformers")
    loaded = [m for m in sys.modules if any(m == f or m.startswith(f + ".") for f in forbidden)]
    assert not loaded, f"Forbidden dependencies loaded: {loaded}"

    assert health()["status"] == "ok"

    emb = get_embeddings()
    qvec = emb.embed_query("How do I connect to the company VPN?")
    dvecs = emb.embed_documents(["NovaSecure VPN setup guide."])
    assert len(qvec) == EMBEDDING_DIMENSION == 384
    assert len(dvecs) == 1 and len(dvecs[0]) == 384

    with tempfile.TemporaryDirectory() as tmp:
        sample = Path(tmp) / "synthetic_policy.md"
        sample.write_text("# Synthetic Policy\nUse badge PRN-FL3-BADGE on Floor 3.", encoding="utf-8")
        docs = load_file(sample)
        chunks = chunk_documents(docs)
        assert len(docs) == 1 and len(chunks) >= 1

    print("[PASS] Offline checks: imports, no torch/HF, FastEmbed 384-dim, ingestion/chunking, health.")


def run_e2e_checks(base_url: str) -> None:
    settings = get_settings()
    if not settings.admin_api_key:
        raise RuntimeError("ADMIN_API_KEY must be set in environment/.env for E2E ingest test.")

    code, health_body = http_request(f"{base_url}/api/health", timeout=10)
    assert code == 200, f"Health failed: {code} {health_body}"
    assert json.loads(health_body)["status"] == "ok"

    # Invalid chat payloads
    for bad_q in ["", "   "]:
        c_bad, _ = http_request(
            f"{base_url}/api/chat",
            method="POST",
            data=json.dumps({"question": bad_q}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        assert c_bad == 422, f"Expected 422 for {bad_q!r}, got {c_bad}"

    # Auth & upload validation checks
    boundary = "----E2ETestBoundary987"
    synthetic_text = (
        "# Synthetic NovaRetail Badge Printer Runbook\n\n"
        "For Floor 3 badge printing issues, send jobs to queue PRN-FL3-BADGE-99.\n"
        "Guest Wi-Fi SSID is NovaGuest-TestNet and requires sponsor approval every Monday.\n"
    ).encode("utf-8")
    mp_body = (
        f"--{boundary}\r\n"
        'Content-Disposition: form-data; name="file"; filename="synthetic_e2e_runbook.md"\r\n'
        "Content-Type: text/markdown\r\n\r\n"
    ).encode("utf-8") + synthetic_text + f"\r\n--{boundary}--\r\n".encode("utf-8")

    c_no_auth, _ = http_request(
        f"{base_url}/api/ingest",
        method="POST",
        data=mp_body,
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
    )
    assert c_no_auth == 401, f"Expected 401 without admin key, got {c_no_auth}"

    c_bad_auth, _ = http_request(
        f"{base_url}/api/ingest",
        method="POST",
        data=mp_body,
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}", "X-Admin-Key": "invalid-secret"},
    )
    assert c_bad_auth == 401, f"Expected 401 with wrong admin key, got {c_bad_auth}"

    # Valid admin ingest
    c_ok, b_ok = http_request(
        f"{base_url}/api/ingest",
        method="POST",
        data=mp_body,
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}", "X-Admin-Key": settings.admin_api_key},
        timeout=120,
    )
    assert c_ok == 200, f"Ingest failed: {c_ok} {b_ok}"
    ingest_data = json.loads(b_ok)
    assert ingest_data["chunks"] >= 1 and ingest_data["ids_created"] >= 1
    print(f"[PASS] Ingested synthetic doc: {ingest_data}")

    # Ask question tied to ingested synthetic doc
    c_kb, b_kb = http_request(
        f"{base_url}/api/chat",
        method="POST",
        data=json.dumps({"question": "Which print queue do Floor 3 badge printers use?"}).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        timeout=90,
    )
    assert c_kb == 200, f"KB chat failed: {c_kb} {b_kb}"
    kb_data = json.loads(b_kb)
    assert kb_data["source_used"] == "private_kb", f"Expected private_kb, got {kb_data}"
    normalized_answer = kb_data["answer"].replace("\u2011", "-").replace("\u2013", "-").replace("\u2014", "-")
    assert "PRN-FL3-BADGE-99" in normalized_answer, f"Expected retrieved queue ID in answer: {kb_data['answer']}"
    assert len(kb_data.get("citations", [])) >= 1
    print(f"[PASS] Retrieved & answered synthetic policy via private_kb: trace={kb_data['trace']}")

    # Ask unrelated fictional company policy question (must not fabricate company policy)
    c_unrel, b_unrel = http_request(
        f"{base_url}/api/chat",
        method="POST",
        data=json.dumps({"question": "What is NovaRetail's Mars colony relocation stipend policy?"}).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        timeout=90,
    )
    assert c_unrel == 200, f"Unrelated chat failed: {c_unrel} {b_unrel}"
    unrel_data = json.loads(b_unrel)
    assert unrel_data["source_used"] != "private_kb", f"Should not claim private_kb for unknown policy: {unrel_data}"
    print(f"[PASS] Unrelated unknown policy handled safely: source={unrel_data['source_used']}, trace={unrel_data['trace']}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--e2e", action="store_true")
    parser.add_argument("--base-url", default="http://127.0.0.1:8082")
    args = parser.parse_args()

    if not args.offline and not args.e2e:
        args.offline = True
    if args.offline:
        run_offline_checks()
    if args.e2e:
        run_e2e_checks(args.base_url.rstrip("/"))
