import re
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from playwright.sync_api import TimeoutError as PlaywrightTimeoutError
from playwright.sync_api import sync_playwright


def _looks_like_selector(target: str) -> bool:
    if not target:
        return False
    lowered = target.lower().strip()
    return lowered.startswith("css=") or lowered.startswith("xpath=") or lowered.startswith("//")


@dataclass
class BrowserConfig:
    headless: bool = True
    slow_mo: int = 0
    action_timeout_ms: int = 8000
    nav_timeout_ms: int = 15000
    max_elements: int = 40
    text_limit: int = 3500


class BrowserController:
    def __init__(self, config: BrowserConfig) -> None:
        self.config = config
        self._pw = None
        self._browser = None
        self._context = None
        self.page = None

    def start(self) -> None:
        self._pw = sync_playwright().start()
        self._browser = self._pw.chromium.launch(
            headless=self.config.headless, slow_mo=self.config.slow_mo
        )
        self._context = self._browser.new_context(
            viewport={"width": 1280, "height": 800}
        )
        self.page = self._context.new_page()
        self.page.set_default_timeout(self.config.action_timeout_ms)
        self.page.set_default_navigation_timeout(self.config.nav_timeout_ms)

    def close(self) -> None:
        if self._context:
            self._context.close()
        if self._browser:
            self._browser.close()
        if self._pw:
            self._pw.stop()

    def open_url(self, url: str) -> None:
        target = url.strip()
        if target and "://" not in target:
            target = "https://" + target
        self.page.goto(target, wait_until="domcontentloaded")

    def click(self, target: str) -> None:
        locator = self._resolve_click_target(target)
        try:
            locator.first.click()
        except PlaywrightTimeoutError:
            if self._dismiss_overlays():
                locator.first.click()
                return
            raise

    def type(self, field: str, text: str, submit: bool = False) -> None:
        locator = self._resolve_input_target(field)
        try:
            locator.first.click()
        except PlaywrightTimeoutError:
            if self._dismiss_overlays():
                locator.first.click()
            else:
                raise
        locator.first.fill(text)
        if submit:
            locator.first.press("Enter")

    def wait(self, seconds: Optional[float] = None, target: Optional[str] = None) -> None:
        if target:
            locator = self._resolve_click_target(target)
            locator.first.wait_for()
            return
        if seconds:
            time.sleep(seconds)

    def scroll(self, direction: str = "down", amount: int = 800) -> None:
        if abs(amount) < 100:
            amount = 800
        delta = amount if direction == "down" else -amount
        self.page.mouse.wheel(0, delta)

    def extract_text(self, target: str) -> str:
        if target.strip().lower() in ("page", "body", "visible"):
            return self._get_visible_text()
        if _looks_like_selector(target):
            selector = target.replace("css=", "").strip()
            return self.page.locator(selector).first.inner_text()
        return self.page.get_by_text(target, exact=False).first.inner_text()

    def extract_links(self, limit: int = 20, query: Optional[str] = None) -> List[Dict[str, str]]:
        query_lower = query.lower().strip() if query else ""
        links = self.page.evaluate(
            """
(maxItems) => {
  const isVisible = (el) => {
    const style = window.getComputedStyle(el);
    if (style.display === 'none' || style.visibility === 'hidden') return false;
    const rect = el.getBoundingClientRect();
    return rect.width > 0 && rect.height > 0;
  };
  const textOf = (el) => {
    const txt = (el.innerText || '').trim();
    if (txt) return txt;
    return (el.getAttribute('aria-label') || '').trim();
  };
  const items = [];
  const seen = new Set();
  const vacancyPatterns = ['/vacancy/', '/job/', '/position/', '/career/'];
  for (const a of Array.from(document.querySelectorAll('a[href]'))) {
    if (!isVisible(a)) continue;
    const href = (a.getAttribute('href') || '').trim();
    if (!href || href.startsWith('#')) continue;
    const text = textOf(a).slice(0, 160);
    const key = text + '|' + href;
    if (seen.has(key)) continue;
    seen.add(key);
    const lowerHref = href.toLowerCase();
    const isVacancy = vacancyPatterns.some((p) => lowerHref.includes(p));
    items.push({ text, href, isVacancy });
    if (items.length >= maxItems) break;
  }
  return items;
}
""",
            400,
        )
        def sort_key(item: Dict[str, str]) -> tuple:
            text = item.get("text") or ""
            is_vacancy = bool(item.get("isVacancy"))
            return (0 if is_vacancy else 1, -len(text))

        if query_lower:
            tokens = re.findall(r"[0-9A-Za-z\u0400-\u04FF]+", query_lower)
            tokens = [t for t in tokens if len(t) >= 3]
            phrase = query_lower.strip()
            filtered = []
            for item in links:
                text = (item.get("text") or "").lower()
                href = (item.get("href") or "").lower()
                if phrase and (phrase in text or phrase in href):
                    filtered.append(item)
                    continue
                for token in tokens:
                    if token in text or token in href:
                        filtered.append(item)
                        break
            if filtered:
                ranked = sorted(filtered, key=sort_key)
                if len(ranked) < limit:
                    seen_keys = {(i.get("text"), i.get("href")) for i in filtered}
                    extras = [
                        item
                        for item in links
                        if (item.get("text"), item.get("href")) not in seen_keys
                    ]
                    ranked.extend(sorted(extras, key=sort_key))
                return ranked[:limit]
        return sorted(links, key=sort_key)[:limit]

    def find_input(self, keywords: List[str]) -> Dict[str, Any]:
        cleaned = [k.strip() for k in keywords if k and k.strip()]
        candidates = self.page.evaluate(
            """
(keywords) => {
  const isVisible = (el) => {
    const style = window.getComputedStyle(el);
    if (style.display === 'none' || style.visibility === 'hidden') return false;
    const rect = el.getBoundingClientRect();
    return rect.width > 0 && rect.height > 0;
  };
  const textOf = (el) => (el && (el.innerText || '')).trim();
  const escapeCss = (value) => {
    if (window.CSS && CSS.escape) return CSS.escape(value);
    return value.replace(/["'\\\\]/g, '\\\\$&');
  };
  const matchScore = (field, keyword) => {
    if (!field) return 0;
    const f = field.toLowerCase();
    const k = keyword.toLowerCase();
    return f.includes(k) ? 1 : 0;
  };
  const inputs = Array.from(document.querySelectorAll('input, textarea, [contenteditable="true"]'));
  const results = [];
  for (const el of inputs) {
    if (!isVisible(el)) continue;
    const tag = (el.tagName || '').toLowerCase();
    if (tag === 'input') {
      const type = (el.getAttribute('type') || '').toLowerCase();
      const allowed = ['', 'text', 'search'];
      if (!allowed.includes(type)) continue;
    }
    const placeholder = (el.getAttribute('placeholder') || '').trim();
    const aria = (el.getAttribute('aria-label') || '').trim();
    const title = (el.getAttribute('title') || '').trim();
    const name = (el.getAttribute('name') || '').trim();
    const id = (el.getAttribute('id') || '').trim();
    let label = '';
    if (id) {
      const lbl = document.querySelector(`label[for="${escapeCss(id)}"]`);
      if (lbl) label = textOf(lbl);
    }
    if (!label) {
      const parentLabel = el.closest('label');
      if (parentLabel) label = textOf(parentLabel);
    }
    let score = 0;
    for (const kw of keywords) {
      score += matchScore(label, kw) * 5;
      score += matchScore(placeholder, kw) * 4;
      score += matchScore(aria, kw) * 3;
      score += matchScore(title, kw) * 3;
      score += matchScore(name, kw);
      score += matchScore(id, kw);
    }
    results.push({
      label,
      placeholder,
      aria,
      title,
      name,
      id,
      score
    });
  }
  results.sort((a, b) => b.score - a.score);
  return results.slice(0, 5);
}
""",
            cleaned,
        )
        if not candidates:
            return {"field": "", "strategy": "none", "candidates": []}
        contact_tokens = [
            "email",
            "e-mail",
            "mail",
            "phone",
            "tel",
            "login",
            "password",
            "\u0442\u0435\u043b\u0435\u0444\u043e\u043d",
            "\u0442\u0435\u043b",
            "\u043f\u043e\u0447\u0442",
            "\u043b\u043e\u0433\u0438\u043d",
            "\u043f\u0430\u0440\u043e\u043b\u044c",
        ]
        filtered = []
        for candidate in candidates:
            blob = " ".join(
                str(candidate.get(key, "") or "")
                for key in ("label", "placeholder", "aria", "title", "name", "id")
            ).lower()
            if any(token in blob for token in contact_tokens):
                continue
            filtered.append(candidate)
        candidates = filtered or candidates
        best = candidates[0]
        if best.get("score", 0) <= 0:
            return {"field": "", "strategy": "none", "candidates": candidates}
        field = ""
        strategy = "none"
        def _escape_css(value: str) -> str:
            return value.replace("\\", "\\\\").replace("'", "\\'")
        if best.get("label"):
            field = best["label"]
            strategy = "label"
        elif best.get("placeholder"):
            field = best["placeholder"]
            strategy = "placeholder"
        elif best.get("aria"):
            field = best["aria"]
            strategy = "aria"
        elif best.get("title"):
            escaped = _escape_css(best["title"])
            field = (
                "css=input[title='{0}'], textarea[title='{0}'], "
                "[contenteditable='true'][title='{0}']".format(escaped)
            )
            strategy = "css"
        elif best.get("name"):
            field = f"css=input[name='{_escape_css(best['name'])}']"
            strategy = "css"
        elif best.get("id"):
            field = f"css=#{_escape_css(best['id'])}"
            strategy = "css"
        return {"field": field, "strategy": strategy, "candidates": candidates}

    def screenshot(self, path: str) -> None:
        self.page.screenshot(path=path, full_page=True)

    def _dismiss_overlays(self) -> bool:
        dismissed = False
        try:
            self.page.keyboard.press("Escape")
            dismissed = True
        except Exception:
            pass
        labels = [
            "Accept",
            "I agree",
            "Agree",
            "OK",
            "Ok",
            "Okay",
            "Got it",
            "Close",
            "Dismiss",
            "Continue",
            "Allow",
            "Yes",
            "No thanks",
            "Not now",
            "Skip",
            "\u041f\u043e\u043d\u044f\u0442\u043d\u043e",
            "\u0417\u0430\u043a\u0440\u044b\u0442\u044c",
            "\u041f\u0440\u0438\u043d\u044f\u0442\u044c",
            "\u0421\u043e\u0433\u043b\u0430\u0441\u0435\u043d",
            "\u0421\u043e\u0433\u043b\u0430\u0441\u043d\u0430",
            "\u0425\u043e\u0440\u043e\u0448\u043e",
            "\u041d\u0435 \u0441\u0435\u0439\u0447\u0430\u0441",
            "\u041e\u0442\u043c\u0435\u043d\u0430",
        ]
        for label in labels:
            try:
                locator = self.page.get_by_role("button", name=label, exact=False)
                locator.first.wait_for(state="visible", timeout=600)
                locator.first.click(timeout=1200)
                dismissed = True
            except PlaywrightTimeoutError:
                continue
            except Exception:
                continue
        return dismissed

    def get_observation(self) -> Dict[str, Any]:
        payload = self.page.evaluate(
            """
() => {
  const isVisible = (el) => {
    const style = window.getComputedStyle(el);
    if (style.display === 'none' || style.visibility === 'hidden') return false;
    const rect = el.getBoundingClientRect();
    return rect.width > 0 && rect.height > 0;
  };
  const pickText = (el) => {
    const txt = (el.innerText || '').trim();
    if (txt) return txt;
    return (el.getAttribute('aria-label') || '').trim();
  };
  const elements = Array.from(
    document.querySelectorAll('a, button, input, textarea, select, [role="button"], [role="link"]')
  )
    .filter(isVisible)
    .slice(0, 80)
    .map((el) => ({
      tag: el.tagName.toLowerCase(),
      role: el.getAttribute('role') || '',
      text: pickText(el).slice(0, 120),
      aria: (el.getAttribute('aria-label') || '').slice(0, 120),
      placeholder: (el.getAttribute('placeholder') || '').slice(0, 120),
      name: (el.getAttribute('name') || '').slice(0, 120),
      id: (el.getAttribute('id') || '').slice(0, 120),
      type: (el.getAttribute('type') || '').slice(0, 60),
      href: (el.getAttribute('href') || '').slice(0, 200)
    }));
  const bodyText = (document.body && document.body.innerText) ? document.body.innerText : '';
  return {
    url: location.href,
    title: document.title,
    text: bodyText.slice(0, 20000),
    elements
  };
}
"""
        )
        payload["text"] = payload.get("text", "")[: self.config.text_limit]
        payload["elements"] = payload.get("elements", [])[: self.config.max_elements]
        return payload

    def _resolve_click_target(self, target: str):
        if not target:
            raise ValueError("click target is empty")
        if _looks_like_selector(target):
            selector = target.replace("css=", "").strip()
            return self.page.locator(selector)
        candidates = [
            self.page.get_by_role("button", name=target, exact=False),
            self.page.get_by_role("link", name=target, exact=False),
            self.page.get_by_text(target, exact=False),
        ]
        return self._pick_first_available(candidates)

    def _resolve_input_target(self, field: str):
        if not field:
            raise ValueError("field is empty")
        if _looks_like_selector(field):
            selector = field.replace("css=", "").strip()
            return self.page.locator(selector)
        candidates = [
            self.page.get_by_label(field, exact=False),
            self.page.get_by_placeholder(field, exact=False),
            self.page.get_by_role("textbox", name=field, exact=False),
            # Generic fallback: avoid site-specific selectors.
            self.page.locator("input[type='search'], input[type='text'], textarea"),
        ]
        return self._pick_first_available(candidates)

    def _pick_first_available(self, candidates):
        for locator in candidates:
            try:
                locator.first.wait_for(state="visible", timeout=500)
                return locator
            except PlaywrightTimeoutError:
                continue
        return candidates[-1]

    def _get_visible_text(self) -> str:
        text = self.page.evaluate(
            """
() => {
  const body = document.body;
  if (!body) return '';
  return body.innerText || '';
}
"""
        )
        return (text or "")[: self.config.text_limit]
