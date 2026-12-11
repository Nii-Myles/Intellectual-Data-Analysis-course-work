"""End-to-end check in a real browser (development tool, needs requirements-dev.txt).

Usage: python -m scripts.browser_check
Starts the app on a spare port, opens the three pages in Microsoft Edge, operates
every control, compares the screen with independent aggregations of the source
files and saves one screenshot per page to reports/screenshots/.
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
import tempfile
import time
import urllib.request

import pandas as pd
from playwright.sync_api import sync_playwright

from src.data_loader import PROJECT_ROOT, locate

PORT = "5012"
URL = f"http://127.0.0.1:{PORT}"
SHOTS = PROJECT_ROOT / "reports" / "screenshots"
RESULTS: list[tuple[bool, str]] = []


def expected() -> dict:
    """Plain aggregations of the raw files, independent of src/task*.py."""
    cards = pd.read_parquet(locate("incidents"), columns=["Создан", "Критичность", "Вердикт"])
    local = cards["Создан"].dt.tz_convert("Europe/Moscow")
    scores = pd.read_parquet(locate("predictions"), columns=["y", "true_incident_proba"])
    positive = scores[scores["y"] == 1]["true_incident_proba"]
    return {
        "total": len(cards),
        "critical": int((cards["Критичность"] == "Критическая").sum()),
        "since_2025": int((local >= pd.Timestamp("2025-01-01", tz="Europe/Moscow")).sum()),
        "false_alarm": int((cards["Вердикт"] == "False Positive").sum()),
        "positives": len(positive),
        "fn_default": int((positive < 0.18).sum()),
        "fn_high": int((positive < 0.19).sum()),
        "fn_all": len(positive) - int((positive >= 1).sum()),
    }


def digits(text: str) -> str:
    return "".join(c for c in text if c.isdigit())


def check(name: str, condition: bool, detail: str = "") -> None:
    RESULTS.append((bool(condition), name))
    print(f"[{'PASS' if condition else 'FAIL'}] {name} {detail}")


def kpi(page, index: int) -> str:
    return page.locator(".kpi-value").nth(index).inner_text()


def wait_kpi(page, index: int, wanted: str, timeout: float = 20) -> str:
    end = time.time() + timeout
    while time.time() < end:
        if digits(kpi(page, index)) == wanted:
            break
        time.sleep(0.3)
    return kpi(page, index)


def choose(page, label: str, option: str, multiple: bool = False) -> None:
    page.locator(".taipy-selector").filter(has_text=label).get_by_role("combobox").click()
    page.get_by_role("option", name=option, exact=True).click()
    if multiple:
        page.keyboard.press("Escape")


def plot_text(page, index: int) -> str:
    return page.locator(".js-plotly-plot").nth(index).inner_text()


def check_fits(page, name: str) -> None:
    """The whole page is on one screen: no page scroll and no inner scrollbars."""
    time.sleep(1)
    size = page.evaluate("""() => {
        const d = document.scrollingElement;
        const inner = [...document.querySelectorAll("main *, .MuiContainer-root *")].filter(e => {
            const s = getComputedStyle(e);
            return /(auto|scroll)/.test(s.overflowY + s.overflowX) && e.offsetParent &&
                   (e.scrollHeight > e.clientHeight + 2 || e.scrollWidth > e.clientWidth + 2);
        }).map(e => String(e.className).slice(0, 60));
        return {w: d.scrollWidth, h: d.scrollHeight, vw: innerWidth, vh: innerHeight, inner};
    }""")
    check(f"{name}: fits {size['vw']}x{size['vh']}",
          size["w"] <= size["vw"] and size["h"] <= size["vh"] and not size["inner"], str(size))


def open_page(page, tab: str, plots: int) -> None:
    page.get_by_role("tab", name=tab).click()
    page.wait_for_function(
        f"document.querySelectorAll('.js-plotly-plot .main-svg').length >= {plots}", timeout=60000)
    time.sleep(3)


def run(page) -> None:
    want = expected()
    page.goto(f"{URL}/soc_cards")
    page.wait_for_selector(".js-plotly-plot .main-svg", timeout=60000)
    time.sleep(3)

    # ---- page 1
    check("p1: 5 charts", page.locator(".js-plotly-plot").count() == 5)
    check("p1: hourly chart drawn", "Когда приходят карточки" in plot_text(page, 1))
    check_fits(page, "p1")
    check("p1: total cards", digits(kpi(page, 0)) == str(want["total"]), kpi(page, 0))
    page.screenshot(path=str(SHOTS / "task1_soc_cards.png"), full_page=True)

    choose(page, "Критичность (пусто = все)", "Критическая", multiple=True)
    value = wait_kpi(page, 0, str(want["critical"]))
    check("p1: severity filter", digits(value) == str(want["critical"]), value)
    page.get_by_role("button", name="Сбросить").click()
    value = wait_kpi(page, 0, str(want["total"]))
    check("p1: reset after severity", digits(value) == str(want["total"]), value)

    choose(page, "Вердикт (пусто = все)", "Ложная тревога", multiple=True)
    value = wait_kpi(page, 0, str(want["false_alarm"]))
    check("p1: verdict filter", digits(value) == str(want["false_alarm"]), value)
    page.get_by_role("button", name="Сбросить").click()
    wait_kpi(page, 0, str(want["total"]))

    page.get_by_role("textbox", name="С даты").click()
    page.keyboard.press("Control+a")
    page.keyboard.type("01012025", delay=80)
    page.keyboard.press("Tab")
    time.sleep(1)
    page.get_by_role("button", name="Применить период").click()
    value = wait_kpi(page, 0, str(want["since_2025"]))
    check("p1: date filter (inclusive, МСК)", digits(value) == str(want["since_2025"]),
          f"{value} expected {want['since_2025']}")
    page.get_by_role("button", name="Сбросить").click()
    value = wait_kpi(page, 0, str(want["total"]))
    check("p1: reset after date", digits(value) == str(want["total"]), value)

    # ---- page 2
    open_page(page, "Инференс модели", 4)
    wanted = f"{want['fn_default']}{want['positives']}"
    check_fits(page, "p2")
    check("p2: missed incidents at 0.18", digits(kpi(page, 1)) == wanted, kpi(page, 1))
    page.screenshot(path=str(SHOTS / "task2_model.png"), full_page=True)
    gains_before = plot_text(page, 1)
    slider = page.get_by_role("slider").first
    slider.focus()
    page.keyboard.press("ArrowRight")
    value = wait_kpi(page, 1, f"{want['fn_high']}{want['positives']}")
    check("p2: slider 0.19", digits(value) == f"{want['fn_high']}{want['positives']}", value)
    check("p2: matrix title follows threshold", "0,19" in plot_text(page, 0))
    check("p2: gains curve unchanged by threshold", plot_text(page, 1) == gains_before)
    page.keyboard.press("End")
    value = wait_kpi(page, 1, f"{want['fn_all']}{want['positives']}")
    check("p2: threshold 1.0", digits(value) == f"{want['fn_all']}{want['positives']}", value)
    page.get_by_role("button", name="Сбросить").click()
    value = wait_kpi(page, 1, wanted)
    check("p2: reset", digits(value) == wanted, value)
    before = kpi(page, 1)
    choose(page, "Критичность (пусто = все)", "Высокая", multiple=True)
    time.sleep(3)
    check("p2: severity filter changes KPI", kpi(page, 1) != before, kpi(page, 1))
    page.get_by_role("button", name="Сбросить").click()
    wait_kpi(page, 1, wanted)
    choose(page, "Критичность (пусто = все)", "Критическая", multiple=True)
    time.sleep(4)
    check("p2: empty population shows 'Нет данных'", "Нет данных" in kpi(page, 0), kpi(page, 0))
    page.get_by_role("button", name="Сбросить").click()
    wait_kpi(page, 1, wanted)

    time.sleep(3)  # charts redraw after the KPIs
    check("p2: 5 charts", page.locator(".js-plotly-plot").count() == 5)
    check("p2: cheapest threshold at k=10", "дешевле всего: 0,25" in plot_text(page, 4))
    check("p2: risk bands table", "Уровень риска модели" in page.locator("body").inner_text())
    cost_slider = page.get_by_role("slider").nth(1)
    cost_slider.focus()
    page.keyboard.press("Home")
    time.sleep(4)
    check("p2: cost slider updates chart", "дешевле всего: 0,65" in plot_text(page, 4))
    page.get_by_role("button", name="Сбросить").click()
    time.sleep(4)
    check("p2: reset restores cost ratio", "дешевле всего: 0,25" in plot_text(page, 4))

    # ---- page 3
    open_page(page, "SHAP · команда 9", 3)
    body = page.locator("body")
    check_fits(page, "p3")
    page.locator(".taipy-selector").filter(has_text="Карточка команды 9").get_by_role("combobox").click()
    options = " ".join(page.get_by_role("option").all_inner_texts())
    page.keyboard.press("Escape")
    check("p3: eight cards listed", all(
        str(i) in options for i in
        (522884, 520015, 526940, 521241, 523455, 524095, 528237, 519646)), options)
    check("p3: default card is FN 520015", "520015" in plot_text(page, 0))
    check("p3: audit mark shown", "SHAP проверен" in body.inner_text())
    page.screenshot(path=str(SHOTS / "task3_shap.png"), full_page=True)

    def pick(card: str) -> str:
        choose(page, "Карточка команды 9", card)
        time.sleep(4)
        return body.inner_text()

    shown = pick("528237 · TP — инцидент найден")
    check("p3: card selector updates waterfall", "528237" in plot_text(page, 0))
    check("p3: card selector updates verdict", "частично подтверждается исходными данными" in shown)
    check("p3: verdict of a remaining card", "vctip.exe" in pick("524095 · TN — тревоги нет, верно"))
    shown = pick("523455 · TN — тревоги нет, верно")
    check("p3: registry name is masked",
          "параметр (<имя>)" in shown and not re.search(r"параметр \((?!<имя>)", shown))
    # Long card values must not push any card off the screen.
    for card in ("521241 · FP — ложная тревога", "519646 · TP — инцидент найден",
                 "526940 · FP — ложная тревога", "522884 · FN — инцидент пропущен"):
        pick(card)
        check_fits(page, f"p3 card {card.split()[0]}")
    page.get_by_text("Сравнить со всеми 320").click()
    time.sleep(3)
    check("p3: comparison adds 320 series", "320 карточек" in plot_text(page, 1))
    choose(page, "Группа исхода (правый график)", "FN")
    time.sleep(3)
    legend = plot_text(page, 2)
    check("p3: outcome filter", "FN" in legend and "TP:" not in legend)
    page.get_by_role("button", name="Сбросить").click()
    time.sleep(4)
    check("p3: reset", "520015" in plot_text(page, 0) and "320 карточек" not in plot_text(page, 1)
          and "TP:" in plot_text(page, 2))

def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    SHOTS.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, SOC_NO_BROWSER="1", SOC_PORT=PORT, PYTHONIOENCODING="utf-8")
    with tempfile.TemporaryFile("w+", encoding="utf-8") as log:
        app = subprocess.Popen([sys.executable, "app.py"], cwd=PROJECT_ROOT, env=env,
                               stdout=log, stderr=subprocess.STDOUT)
        try:
            deadline = time.time() + 180
            while True:
                try:
                    urllib.request.urlopen(URL, timeout=2)
                    break
                except OSError:
                    if time.time() > deadline or app.poll() is not None:
                        raise SystemExit("The application did not start.")
                    time.sleep(1)
            with sync_playwright() as playwright:
                browser = playwright.chromium.launch(channel="msedge", headless=True)
                page = browser.new_page(viewport={"width": 1920, "height": 950})
                problems: list[str] = []
                page.on("console", lambda m: problems.append(m.text) if m.type == "error" else None)
                page.on("pageerror", lambda e: problems.append(str(e)))
                try:
                    run(page)
                except Exception:
                    page.screenshot(path=os.path.join(tempfile.gettempdir(), "soc_failure.png"))
                    raise
                check("no browser errors", not problems, str(problems[:5]))
                browser.close()
        finally:
            app.terminate()
            app.wait(20)
            log.seek(0)
            server_log = log.read()
            check("no server errors", "Traceback" not in server_log and "WARNING" not in server_log,
                  server_log[-1500:] if "Traceback" in server_log or "WARNING" in server_log else "")
    failed = sum(not ok for ok, _ in RESULTS)
    print(f"\n{len(RESULTS) - failed} passed, {failed} failed")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
