# src/agents/data_collector.py
import os
import json
import time
import logging
import datetime as dt
from typing import Dict, List, Optional
import requests
from dotenv import load_dotenv

load_dotenv()

class DataCollectorAgent:
    """
    Fetches Google Play reviews via AppFollow v2 and stores per-day JSON files at data/raw/YYYY-MM-DD.json.

    Notes:
      - Authentication: X-AppFollow-API-Token header
      - Endpoint: GET /api/v2/reviews
      - Required: ext_id (app bundle/package name, e.g., 'in.swiggy.android')
      - Pagination: page + per_page (≤100)
      - Date filtering: from and to parameters (YYYY-MM-DD format)
    """

    def __init__(
        self,
        api_token: str,
        ext_id: str,
        store: str = "gp",
        out_dir: str = "data/raw",
        base_url: str = None,
        per_page: int = 100,
        request_timeout: int = 30,
        max_retries: int = 3,
        sleep_between_pages: float = 0.2,
    ):
        self.api_token = api_token
        self.ext_id = ext_id
        self.store = store
        self.out_dir = out_dir
        self.base_url = base_url or "https://api.appfollow.io/api/v2/reviews"
        self.per_page = max(1, min(per_page, 100))
        self.request_timeout = request_timeout
        self.max_retries = max_retries
        self.sleep_between_pages = sleep_between_pages
        os.makedirs(self.out_dir, exist_ok=True)

        self.session = requests.Session()
        self.session.headers.update({
            "X-AppFollow-API-Token": self.api_token,
            "Accept": "application/json",
            "Content-Type": "application/json",
        })

        logging.basicConfig(
            level=logging.INFO,
            format="%(asctime)s [%(levelname)s] %(message)s",
        )

    def _request(self, params: Dict) -> Dict:
        """GET with retries/backoff."""
        backoff = 1.0
        for attempt in range(1, self.max_retries + 1):
            try:
                r = self.session.get(self.base_url, params=params, timeout=self.request_timeout)
                if r.status_code == 429:
                    # Rate limited: honor Retry-After if present
                    retry_after = float(r.headers.get("Retry-After", backoff))
                    logging.warning(f"429 Too Many Requests. Sleeping {retry_after}s...")
                    time.sleep(retry_after)
                    continue
                
                if r.status_code >= 400:
                    try:
                        error_detail = r.json()
                        logging.error(f"API Error {r.status_code}: {error_detail}")
                    except:
                        logging.error(f"API Error {r.status_code}: {r.text[:500]}")
                
                r.raise_for_status()
                return r.json() if r.content else {}
            except requests.RequestException as e:
                logging.warning(f"Request attempt {attempt} failed: {e}")
                if attempt == self.max_retries:
                    raise
                time.sleep(backoff)
                backoff = min(backoff * 2, 30)
        return {}

    def _fetch_page(self, page: int, date_from: str = None, date_to: str = None) -> List[Dict]:
        """Fetch a single page of reviews."""
        params = {
            "ext_id": self.ext_id,  # GP = bundle/package (e.g., 'in.swiggy.android')
            "per_page": self.per_page,
            "page": page,
        }
        
        
        if date_from:
            params["from"] = date_from
        if date_to:
            params["to"] = date_to
            
        data = self._request(params=params)
        
        
        reviews_data = data.get("reviews", {})
        if isinstance(reviews_data, dict):
            reviews = reviews_data.get("list", [])
        elif isinstance(reviews_data, list):
            reviews = reviews_data
        else:
            reviews = []
        
        logging.debug(f"Fetched {len(reviews)} reviews from page {page}")
        return reviews

    def collect_day(self, day: dt.date) -> List[Dict]:
        """
        Collect all reviews for a specific calendar day (by store 'date') and write JSON file.
        Uses API date filtering with 'from' and 'to' parameters.
        """
        target = day.strftime("%Y-%m-%d")
        logging.info(f"Collecting reviews for {target} (ext_id={self.ext_id})")

        all_for_day: List[Dict] = []
        page = 1
        while True:
            page_reviews = self._fetch_page(page=page, date_from=target, date_to=target)
            if not page_reviews:
                break

            all_for_day.extend(page_reviews)

            # If less than per_page returned we reached last page.
            if len(page_reviews) < self.per_page:
                break

            page += 1
            if self.sleep_between_pages:
                time.sleep(self.sleep_between_pages)

        out_path = os.path.join(self.out_dir, f"{target}.json")
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(all_for_day, f, ensure_ascii=False, indent=2)

        return all_for_day

    def collect_range(self, start_date: str, end_date: Optional[str] = None):
        """
        Collect day-by-day from start_date to end_date (inclusive). Dates as 'YYYY-MM-DD'.
        """
        start = dt.datetime.strptime(start_date, "%Y-%m-%d").date()
        end = (
            dt.datetime.strptime(end_date, "%Y-%m-%d").date()
            if end_date
            else dt.date.today()
        )
        cur = start
        while cur <= end:
            self.collect_day(cur)
            cur += dt.timedelta(days=1)

