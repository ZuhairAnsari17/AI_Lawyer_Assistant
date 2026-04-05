"""
data_refresh_agent.py — Automated legal data refresh
Checks official government sources weekly/monthly for updated PDFs.
Downloads only changed files and triggers DVC rebuild for affected domains.

Usage:
  python data_refresh_agent.py          # run once immediately
  python data_refresh_agent.py --schedule  # run on schedule (weekly/monthly)
"""
import hashlib, json, logging, os, subprocess, sys
from datetime import datetime
from pathlib import Path
import requests

logger = logging.getLogger("data_refresh")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

CHECKSUMS_FILE = Path("artifacts/checksums.json")
DATA_DIR       = Path("artifacts/data")

# Sources to monitor — (domain, filename, url, frequency)
SOURCES = [
    # Monthly — Acts change rarely
    ("bns_criminal_law",       "The Bharatiya Nyaya Sanhita, 2023.pdf",
     "https://legislative.gov.in/sites/default/files/A2023-45.pdf", "monthly"),
    ("bnss_procedure",         "The Bharatiya Nagarik Suraksha Sanhita, 2023.pdf",
     "https://legislative.gov.in/sites/default/files/A2023-46.pdf", "monthly"),
    ("sakshya_evidence",       "The Bharatiya Sakshya Bill, 2023.pdf",
     "https://legislative.gov.in/sites/default/files/A2023-47.pdf", "monthly"),
    ("consumer_law",           "Consumer_Protection_Act_2019.pdf",
     "https://consumeraffairs.nic.in/sites/default/files/CP_Act_2019.pdf", "monthly"),
    ("negotiable_instruments", "Negotiable_Instruments_Act_1881.pdf",
     "https://legislative.gov.in/sites/default/files/A1881-26.pdf", "monthly"),
    ("domestic_violence",      "PWDVA_2005.pdf",
     "https://wcd.nic.in/sites/default/files/DomesticViolenceAct.pdf", "monthly"),
    ("rti",                    "RTI_Act_2005.pdf",
     "https://rti.gov.in/rti-act.pdf", "monthly"),
    ("contract_law",           "Indian_Contract_Act_1872.pdf",
     "https://legislative.gov.in/sites/default/files/A1872-09.pdf", "quarterly"),
    ("property_law",           "Transfer_of_Property_Act_1882.pdf",
     "https://legislative.gov.in/sites/default/files/A1882-04.pdf", "quarterly"),
]


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_checksums() -> dict:
    if CHECKSUMS_FILE.exists():
        with open(CHECKSUMS_FILE) as f:
            return json.load(f)
    return {}


def _save_checksums(checksums: dict):
    CHECKSUMS_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(CHECKSUMS_FILE, "w") as f:
        json.dump(checksums, f, indent=2)


def _download(url: str, dest: Path, timeout: int = 60) -> bool:
    """Download file with retries. Returns True if successful."""
    headers = {"User-Agent": "AILawyer-DataRefreshAgent/1.0 (legal research system)"}
    for attempt in range(3):
        try:
            response = requests.get(url, headers=headers, timeout=timeout, stream=True)
            response.raise_for_status()
            dest.parent.mkdir(parents=True, exist_ok=True)
            with open(dest, "wb") as f:
                for chunk in response.iter_content(65536):
                    f.write(chunk)
            logger.info("Downloaded: %s -> %s", url, dest.name)
            return True
        except requests.exceptions.HTTPError as e:
            if e.response.status_code in (403, 404):
                logger.warning("HTTP %d for %s — skipping", e.response.status_code, url)
                return False
            logger.warning("Attempt %d failed for %s: %s", attempt+1, url, e)
        except Exception as e:
            logger.warning("Attempt %d failed for %s: %s", attempt+1, url, e)
        if attempt < 2:
            import time; time.sleep(5 * (attempt + 1))
    return False


def _trigger_rebuild(domains: list):
    """Run DVC repro for affected domains."""
    if not domains:
        return
    logger.info("Triggering rebuild for domains: %s", domains)
    try:
        result = subprocess.run(
            ["dvc", "repro", "--force"],
            capture_output=True, text=True, timeout=1800
        )
        if result.returncode == 0:
            logger.info("DVC rebuild completed successfully")
        else:
            logger.error("DVC rebuild failed:\n%s", result.stderr)
    except FileNotFoundError:
        logger.warning("DVC not found — run 'python main.py' manually to rebuild")
    except Exception as exc:
        logger.error("Rebuild error: %s", exc)


def _notify(changed: list, failed: list):
    """Send notification — extend with email/Slack as needed."""
    if not changed and not failed:
        logger.info("No changes detected — no notification needed")
        return

    message_lines = [
        f"AI Lawyer Data Refresh — {datetime.now().strftime('%Y-%m-%d %H:%M')}",
        f"Changed: {len(changed)} domain(s) rebuilt",
        f"Failed:  {len(failed)} source(s) unreachable",
    ]
    if changed:
        message_lines.append("Updated domains: " + ", ".join(changed))
    if failed:
        message_lines.append("Failed sources: " + ", ".join(failed))

    msg = "\n".join(message_lines)
    logger.info("Notification:\n%s", msg)

    # Slack webhook (optional — set SLACK_WEBHOOK_URL in .env)
    slack_url = os.environ.get("SLACK_WEBHOOK_URL")
    if slack_url:
        try:
            requests.post(slack_url, json={"text": msg}, timeout=10)
            logger.info("Slack notification sent")
        except Exception as exc:
            logger.warning("Slack notification failed: %s", exc)


def run_refresh(frequency_filter: str = None):
    """
    Check all sources, download changed files, trigger rebuild.
    frequency_filter: 'monthly' | 'quarterly' | None (all)
    """
    checksums = _load_checksums()
    changed_domains = []
    failed_sources  = []

    for domain, filename, url, frequency in SOURCES:
        if frequency_filter and frequency != frequency_filter:
            continue

        dest = DATA_DIR / filename
        logger.info("Checking: %s (%s)", filename, frequency)

        # Check Last-Modified header first (avoids full download)
        try:
            head = requests.head(url, timeout=15,
                                 headers={"User-Agent": "AILawyer-DataRefreshAgent/1.0"})
            last_modified = head.headers.get("Last-Modified", "")
            stored_lm     = checksums.get(filename, {}).get("last_modified", "")
            if last_modified and last_modified == stored_lm and dest.exists():
                logger.info("  No change (Last-Modified unchanged): %s", filename)
                continue
        except Exception:
            pass  # Fall through to checksum comparison

        # Download
        tmp = dest.with_suffix(".tmp")
        if not _download(url, tmp):
            failed_sources.append(filename)
            checksums.setdefault(filename, {})["fail_count"] = \
                checksums.get(filename, {}).get("fail_count", 0) + 1
            continue

        # Compare checksum
        new_hash = _sha256(tmp)
        old_hash = checksums.get(filename, {}).get("sha256", "")

        if new_hash == old_hash and dest.exists():
            logger.info("  No change (checksum identical): %s", filename)
            tmp.unlink()
        else:
            # Replace old file
            tmp.replace(dest)
            checksums[filename] = {
                "sha256": new_hash,
                "last_modified": last_modified if "last_modified" in dir() else "",
                "updated_at": datetime.now().isoformat(),
                "domain": domain,
                "fail_count": 0,
            }
            logger.info("  Updated: %s (hash changed)", filename)
            if domain not in changed_domains:
                changed_domains.append(domain)

    _save_checksums(checksums)
    _trigger_rebuild(changed_domains)
    _notify(changed_domains, failed_sources)
    return changed_domains, failed_sources


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="AI Lawyer data refresh agent")
    parser.add_argument("--schedule", action="store_true", help="Run on schedule")
    parser.add_argument("--frequency", choices=["monthly","quarterly","all"],
                        default="all", help="Which sources to check")
    args = parser.parse_args()

    if args.schedule:
        try:
            from apscheduler.schedulers.blocking import BlockingScheduler
            scheduler = BlockingScheduler()
            scheduler.add_job(lambda: run_refresh("monthly"),   "cron", day_of_week="mon", hour=2)
            scheduler.add_job(lambda: run_refresh("quarterly"), "cron", month="1,4,7,10", day=1, hour=3)
            logger.info("Scheduler started — monthly (Mondays 2am) + quarterly (1st of Jan/Apr/Jul/Oct 3am)")
            scheduler.start()
        except ImportError:
            logger.error("APScheduler not installed. Run: pip install apscheduler")
            sys.exit(1)
    else:
        freq = None if args.frequency == "all" else args.frequency
        changed, failed = run_refresh(freq)
        logger.info("Done. Changed: %d  Failed: %d", len(changed), len(failed))
