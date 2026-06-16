"""
QA Agent for Cyber Range — v14 (Ollama · ultralight: llama3.2:1b, no vision)
===========================================================================

Building on v10 (local Ollama brain), this optimises the full flow of the lab
levels: locate a node in the diagram, open its console and operate it.

What's new:
  * NODE_SELECTOR: tags the diagram nodes as clickable elements so the agent
    picks them BY THEIR LABEL (text) and right-clicks reliably, instead of
    guessing coordinates. (If the nodes are canvas, leave it "" and the agent
    will use vision + click_xy.)
  * Terminal OUTPUT reading: if the web console uses xterm.js with DOM
    rendering, the agent reads the output directly from the text (no vision).
  * Console wait: after sending a command, waits CONSOLE_WAIT_MS for the output
    to appear before deciding the next step.
  * MANUAL HANDOVER: in "confirm" mode, the `g` key hands control to YOU to do a
    step by hand (typically right-click the node → "Open GUI"). The agent waits
    for you to press Enter, switches to the console you opened and carries on.

Target flow:
  diagram → right-click the node → "Open GUI" → (new tab) console →
  click to focus → type commands → key Enter → read output → switch_tab("main").

REQUIREMENTS
    Ollama running + model (recommended: llama3.2:1b)
    pip install playwright ollama
Start Chrome with --remote-debugging-port=9222 and log in before running.
"""

from __future__ import annotations

import re
import json
import time
import base64
import datetime
from dataclasses import dataclass, field, asdict
from pathlib import Path

from playwright.sync_api import sync_playwright, Page, TimeoutError as PWTimeout
from ollama import Client as OllamaClient


# ──────────────────────────────────────────────────────────────────────────
# 1. CONFIGURATION
# ──────────────────────────────────────────────────────────────────────────

class Config:
    CDP_URL = "http://localhost:9222"
    BASE_URL = "https://ngsoc-hands-on-training-platform.eurodyn.com"
    START_URL = BASE_URL + "/training-run/resume/193"   # your current training-run URL

    # --- Local brain (Ollama) ---
    OLLAMA_HOST = "http://localhost:11434"
    # LIGHT mode (text, no vision): fast and low-memory. You do the visual step
    # (locating the diagram node) YOURSELF with the manual handover (key g).
    MODEL = "llama3.2:1b"          # very light, fast text model (alternatives: qwen2.5:1.5b, qwen2.5:3b)
    TEMPERATURE = 0.2
    NUM_CTX = 4096                 # small model + short prompt; 4096 is plenty
    VISION = False                  # True only if a module needs to READ pixels (e.g. a
                                    # canvas console); then use a light VLM (qwen3-vl:4b)

    EXECUTION_MODE = "confirm"      # "confirm" | "auto" | "dry_run"

    LEVEL_INDICATOR = ".level-title"   # h1 with the module title (confirmed by inspection)
    FINISHED_TEXT = ""

    # --- Diagram / console ---
    NODE_SELECTOR = ""              # OPTIONAL. Only if you want the agent to click the
                                    # diagram nodes itself (e.g.
                                    # ".node, g.node, [data-node-id]"). Leave it "" if YOU
                                    # open the console with the manual handover (key g).
    CONSOLE_WAIT_MS = 1200          # extra wait after a command so the output appears

    TIMEOUT_MS = 15_000
    MAX_LEVELS = 50
    MAX_STEPS_PER_LEVEL = 24

    STEP_DELAY_MS = 1400
    HIGHLIGHT = True
    OVERLAY = True

    OUTPUT_DIR = Path("qa_results")


SYSTEM_PROMPT = """\
You are a QA agent that works through and solves the levels of a cyber range
OWNED BY THE USER, in a controlled and authorised test environment.

Each turn you receive (maybe) a SCREENSHOT of the active tab, the page TEXT
(including the terminal OUTPUT if any), the interactive ELEMENTS (with "id" and
box x,y,w,h and centre cx,cy in pixels; the diagram nodes appear here with their
label), some HINTS (canvas/svg/terminal and the list of TABS) and the HISTORY.

Return ONE single action as JSON and NOTHING ELSE:

  {"reasoning":"<brief>","action":"<...>","id":<id or null>,
   "x":<px or null>,"y":<px or null>,"value":"<text/key/url/tab or null>",
   "button":"<left|right or null>"}

Actions: click(id[,button]) / dblclick(id) / hover(id) / click_xy(x,y[,button]) /
fill(id,value) / type(value) / key(value) / press(id,value) / select(id,value) /
goto(value) / switch_tab(value) / done / give_up.

FLOW TO REACH A CONSOLE (topology lab):
  1) Locate the target NODE in the diagram by its LABEL (the text the task asks
     for) among the ELEMENTS. If it has no id, use click_xy looking at the screenshot.
  2) RIGHT-click the node: click with "button":"right".
  3) In the menu that appears, click the "Open GUI" option (or whichever opens the console).
  4) If a new tab opens, you will already be on it.
  5) Click the console to focus it, then type(command) and key("Enter").
  6) Read the terminal OUTPUT in the text; chain the commands you need.
  7) If you must submit an answer, switch_tab("main") and fill/submit there.

Sometimes the USER will open the console manually and leave you already inside its
tab; if you find yourself in a console, simply carry on operating it.
The level is passed when the level number/title (on the main tab) changes.
One single step per turn."""


class QuitRequested(Exception):
    pass


# ──────────────────────────────────────────────────────────────────────────
# 2. RESULTS
# ──────────────────────────────────────────────────────────────────────────

@dataclass
class LevelResult:
    index: int
    level_id: str
    passed: bool
    steps: int
    seconds: float
    last_reasoning: str = ""
    screenshot: str | None = None


@dataclass
class Report:
    started: str
    results: list[LevelResult] = field(default_factory=list)

    def add(self, r: LevelResult):
        self.results.append(r)
        status = "OK  " if r.passed else "FAIL"
        print(f"  [{status}] {r.level_id} — {r.steps} steps, {r.seconds:.1f}s")

    def save(self, path: Path):
        passed = sum(1 for r in self.results if r.passed)
        path.write_text(json.dumps({
            "started": self.started, "total": len(self.results),
            "passed": passed, "failed": len(self.results) - passed,
            "results": [asdict(r) for r in self.results],
        }, indent=2, ensure_ascii=False))
        print(f"\nReport saved to {path}  ({passed}/{len(self.results)} passed)")


# ──────────────────────────────────────────────────────────────────────────
# 3. AGENT
# ──────────────────────────────────────────────────────────────────────────

class CyberRangeAgent:
    def __init__(self, page: Page, cfg=Config):
        self.main_page = page
        self.page = page
        self.cfg = cfg
        self.mode = cfg.EXECUTION_MODE
        cfg.OUTPUT_DIR.mkdir(exist_ok=True)
        self.report = Report(started=datetime.datetime.now().isoformat())
        self.client = OllamaClient(host=cfg.OLLAMA_HOST)
        self._new_pages: list[Page] = []
        page.context.on("page", lambda p: self._new_pages.append(p))

    def _settle(self):
        try:
            self.page.wait_for_load_state("domcontentloaded", timeout=4000)
        except Exception:
            pass
        time.sleep(0.4)

    def _has_terminal(self) -> bool:
        try:
            return self.page.locator(".xterm, .terminal, [class*=term]").count() > 0
        except Exception:
            return False

    # --- tabs ---
    def _switch_to_new_page(self):
        if not self._new_pages:
            return
        new = self._new_pages[-1]
        self._new_pages.clear()
        new.set_default_timeout(self.cfg.TIMEOUT_MS)
        self.page = new
        self._settle()
        try:
            new.bring_to_front()
        except Exception:
            pass
        print("    → switched to the new tab/console.")

    def _list_tabs(self) -> list[dict]:
        out = []
        for i, p in enumerate(self.main_page.context.pages):
            try:
                out.append({"i": i, "title": (p.title() or "")[:50],
                            "url": p.url[:80],
                            "active": p == self.page, "main": p == self.main_page})
            except Exception:
                pass
        return out

    def _switch_tab(self, value):
        pages = self.main_page.context.pages
        target = None
        if value in (None, "", "main"):
            target = self.main_page
        elif str(value).isdigit() and int(value) < len(pages):
            target = pages[int(value)]
        else:
            v = str(value).lower()
            for p in pages:
                try:
                    if v in (p.url + " " + (p.title() or "")).lower():
                        target = p
                        break
                except Exception:
                    pass
        if target:
            self.page = target
            self._settle()
            try:
                target.bring_to_front()
            except Exception:
                pass
            print(f"    → switched to tab: {target.url[:60]}")

    # --- level indicator ---
    def _wait_indicator(self, timeout=None):
        # The app is a SPA (Angular): wait for the level title to render.
        try:
            self.main_page.wait_for_selector(
                self.cfg.LEVEL_INDICATOR,
                timeout=timeout or self.cfg.TIMEOUT_MS)
        except Exception:
            pass

    def _indicator(self) -> str | None:
        loc = self.main_page.locator(self.cfg.LEVEL_INDICATOR)
        if loc.count() > 0:
            try:
                return loc.first.inner_text().strip()
            except Exception:
                return None
        return None

    def _finished(self) -> bool:
        if not self.cfg.FINISHED_TEXT:
            return False
        if self.cfg.FINISHED_TEXT.lower() in (self._indicator() or "").lower():
            return True
        return self.main_page.locator(f"text={self.cfg.FINISHED_TEXT}").count() > 0

    @staticmethod
    def _selector_for(action: dict) -> str | None:
        return f'[data-agent-id="{action.get("id")}"]' if action.get("id") is not None else None

    # --- visual aids ---
    def _overlay(self, text: str):
        if not self.cfg.OVERLAY:
            return
        try:
            self.page.evaluate("""(msg) => {
              let b = document.getElementById('__agent_overlay');
              if (!b) {
                b = document.createElement('div'); b.id='__agent_overlay';
                b.style.cssText='position:fixed;bottom:16px;left:16px;z-index:2147483647;'+
                  'max-width:440px;padding:12px 16px;background:rgba(18,18,28,.93);color:#fff;'+
                  'font:13px/1.45 system-ui,-apple-system,sans-serif;border-radius:10px;'+
                  'border-left:4px solid #5cc8ff;box-shadow:0 6px 24px rgba(0,0,0,.45);'+
                  'pointer-events:none;white-space:pre-wrap;';
                document.body.appendChild(b);
              }
              b.textContent = msg;
            }""", text)
        except Exception:
            pass

    def _highlight(self, action: dict):
        if not self.cfg.HIGHLIGHT:
            return
        sel = self._selector_for(action)
        try:
            if sel:
                self.page.locator(sel).first.scroll_into_view_if_needed(timeout=2000)
                self.page.evaluate("""(s)=>{const el=document.querySelector(s);if(!el)return;
                  const p=el.style.outline;el.style.outline='3px solid #ff3b6b';
                  el.style.outlineOffset='2px';setTimeout(()=>{el.style.outline=p;},1100);}""", sel)
            elif action.get("x") is not None and action.get("y") is not None:
                self.page.evaluate("""([x,y])=>{const d=document.createElement('div');
                  d.style.cssText='position:fixed;left:'+(x-12)+'px;top:'+(y-12)+'px;width:24px;'+
                  'height:24px;border:3px solid #ff3b6b;border-radius:50%;z-index:2147483647;'+
                  'pointer-events:none;';document.body.appendChild(d);setTimeout(()=>d.remove(),1100);}""",
                  [action["x"], action["y"]])
        except Exception:
            pass

    def _pause(self):
        time.sleep(self.cfg.STEP_DELAY_MS / 1000)

    # --- PERCEIVE ---
    def perceive(self) -> tuple[str, list[dict], dict]:
        # Selector of clickable elements + diagram nodes (if configured).
        base = "a,button,input,textarea,select,[role=button]"
        extra = self.cfg.NODE_SELECTOR.strip()
        full_sel = base + ("," + extra if extra else "")
        self.page.evaluate("""(sel) => {
            document.querySelectorAll(sel).forEach((el,i)=>el.setAttribute('data-agent-id',i));
        }""", full_sel)
        elements = self.page.evaluate("""() => {
            const out=[];
            document.querySelectorAll('[data-agent-id]').forEach(el=>{
              const r=el.getBoundingClientRect(); if(r.width===0&&r.height===0)return;
              out.push({id:Number(el.getAttribute('data-agent-id')),tag:el.tagName.toLowerCase(),
                type:el.getAttribute('type')||'',name:el.getAttribute('name')||'',
                placeholder:el.getAttribute('placeholder')||'',
                text:(el.innerText||el.value||'').trim().slice(0,80),
                x:Math.round(r.x),y:Math.round(r.y),w:Math.round(r.width),h:Math.round(r.height),
                cx:Math.round(r.x+r.width/2),cy:Math.round(r.y+r.height/2)});
            });
            return out;
        }""")
        hints = self.page.evaluate("""() => ({
            has_canvas:!!document.querySelector('canvas'),
            has_svg:!!document.querySelector('svg'),
            has_terminal:!!document.querySelector('.xterm,.terminal,[class*=term]'),
            vw:window.innerWidth, vh:window.innerHeight
        })""")
        hints["tabs"] = self._list_tabs()
        statement = self.page.evaluate("""() => {
            const o=document.getElementById('__agent_overlay');
            const prev=o?o.style.display:null; if(o)o.style.display='none';
            const t=document.body.innerText.slice(0,3500); if(o)o.style.display=prev; return t;
        }""")
        # Terminal output (if xterm DOM render): pass it separately and clearly.
        term_text = self.page.evaluate("""() => {
            const t=document.querySelector('.xterm-rows, .xterm, .terminal');
            return t ? (t.innerText||'').slice(-1800) : '';
        }""")
        if term_text and term_text.strip():
            statement += "\n\n=== TERMINAL OUTPUT ===\n" + term_text
        return statement, elements, hints

    # --- REASON (Ollama) ---
    def think(self, statement, elements, hints, history) -> dict:
        text = (
            f"HINTS: {json.dumps(hints, ensure_ascii=False)}\n\n"
            f"PAGE / TASK:\n{statement}\n\n"
            f"ELEMENTS:\n{json.dumps(elements, ensure_ascii=False)}\n\n"
            f"HISTORY:\n{json.dumps(history[-10:], ensure_ascii=False)}\n\n"
            "Return only the JSON of the next action."
        )
        user_msg: dict = {"role": "user", "content": text}
        if self.cfg.VISION:
            try:
                shot = self.page.screenshot()
                user_msg["images"] = [base64.b64encode(shot).decode()]
            except Exception:
                pass
        resp = self.client.chat(
            model=self.cfg.MODEL,
            messages=[{"role": "system", "content": SYSTEM_PROMPT}, user_msg],
            format="json",
            options={"temperature": self.cfg.TEMPERATURE, "num_ctx": self.cfg.NUM_CTX},
        )
        try:
            out = resp["message"]["content"]
        except Exception:
            out = resp.message.content
        return self._parse_action(out)

    @staticmethod
    def _parse_action(text: str) -> dict:
        text = re.sub(r"^```(json)?|```$", "", text.strip(), flags=re.MULTILINE).strip()
        m = re.search(r"\{.*\}", text, re.DOTALL)
        return json.loads(m.group(0)) if m else {"action": "give_up",
                                                 "reasoning": "unparseable response"}

    # --- ACT ---
    def act(self, action: dict):
        a = action.get("action")
        sel = self._selector_for(action)
        val = action.get("value")
        button = action.get("button") or "left"
        x, y = action.get("x"), action.get("y")
        if a == "click":
            self.page.click(sel, button=button)
        elif a == "dblclick":
            self.page.dblclick(sel)
        elif a == "hover":
            self.page.hover(sel)
        elif a == "click_xy":
            self.page.mouse.click(x, y, button=button)
        elif a == "fill":
            self.page.fill(sel, val or "")
        elif a == "type":
            self.page.keyboard.type(val or "")
        elif a == "key":
            self.page.keyboard.press(val or "Enter")
        elif a == "press":
            self.page.press(sel, val or "Enter")
        elif a == "select":
            self.page.select_option(sel, val)
        elif a == "goto":
            self.page.goto(val)
        elif a == "switch_tab":
            self._switch_tab(val)

    # --- CONFIRMATION ---
    def _confirm(self, action: dict) -> str:
        print("      [Enter]=run  s=skip  v=change value  g=manual step  a=automatic  q=quit")
        while True:
            resp = input("      > ").strip().lower()
            if resp == "":
                return "run"
            if resp == "s":
                return "skip"
            if resp == "q":
                raise QuitRequested()
            if resp == "a":
                self.mode = "auto"
                print("      (automatic mode enabled)")
                return "run"
            if resp == "v":
                action["value"] = input("      new value: ")
                print(f"      value changed to: {action['value']!r}")
                continue
            if resp == "g":
                return "manual"
            print("      option not recognised.")

    # --- manual handover (the user opens the console) ---
    def _manual_handoff(self):
        print("\n  >>> MANUAL STEP <<<")
        print("  Do it yourself in the browser: right-click the diagram node → 'Open GUI'.")
        print("  When the console is open in its tab, come back here and press Enter.")
        input("  [Enter for the agent to continue] ")
        if self._new_pages:
            self._switch_to_new_page()
        else:
            pages = self.main_page.context.pages
            if len(pages) > 1:
                self.page = pages[-1]
                self._settle()
                try:
                    self.page.bring_to_front()
                except Exception:
                    pass
                print(f"    → using the most recent tab: {self.page.url[:60]}")
        print("  Taking back control.\n")

    # --- per-level loop ---
    def solve_level(self, index: int) -> LevelResult:
        self.page = self.main_page
        start_ind = self._indicator()
        level_id = start_ind or f"level-{index}"
        if start_ind is None:
            print(f"  WARNING: LEVEL_INDICATOR ('{self.cfg.LEVEL_INDICATOR}') not found. "
                  f"Current page: {self.main_page.url}")
        t0 = time.time()
        history: list[dict] = []
        last_reasoning = ""
        passed = False

        def advanced() -> bool:
            cur = self._indicator()
            return bool(cur and start_ind and cur != start_ind)

        for step in range(1, self.cfg.MAX_STEPS_PER_LEVEL + 1):
            if advanced():
                passed = True
                break
            statement, elements, hints = self.perceive()
            try:
                action = self.think(statement, elements, hints, history)
            except Exception as e:
                action = {"action": "give_up", "reasoning": f"model error: {e}"}

            last_reasoning = action.get("reasoning", "")
            tgt = (f"id={action.get('id')}" if action.get("id") is not None
                   else f"({action.get('x')},{action.get('y')})" if action.get("x") is not None
                   else (f"tab={action.get('value')}" if action.get("action") == "switch_tab" else ""))
            line = (f"{action.get('action')} {tgt}"
                    f"{'  btn=' + action['button'] if action.get('button') else ''}"
                    f"{'  value=' + repr(action.get('value')) if action.get('value') and action.get('action') != 'switch_tab' else ''}")
            self._overlay(f"{level_id} · step {step}\nAction: {line}\nReason: {last_reasoning}")
            print(f"    step {step}: {line}")
            print(f"      reason: {last_reasoning[:90]}")
            self._highlight(action)

            if action.get("action") in ("done", "give_up"):
                passed = advanced()
                break

            if self.mode == "dry_run":
                print("      (dry-run: not executed; stopping on this level)")
                break
            if self.mode == "confirm":
                decision = self._confirm(action)
                if decision == "skip":
                    history.append({"skipped": action})
                    continue
                if decision == "manual":
                    self._manual_handoff()
                    history.append({"manual": "the user opened the console / did a manual step"})
                    continue
            else:
                self._pause()

            try:
                self.act(action)
                if action.get("action") != "switch_tab":
                    self._switch_to_new_page()
                self._settle()
                # If we're in a console and just typed, let the output come through.
                if action.get("action") in ("type", "key") and self._has_terminal():
                    time.sleep(self.cfg.CONSOLE_WAIT_MS / 1000)
            except Exception as e:
                history.append({"attempt": action, "error": str(e)})
                continue
            history.append(action)
            if advanced():
                passed = True
                break

        self._overlay(f"{level_id}: {'PASSED ✅' if passed else 'not passed ❌'}")
        shot = None
        if not passed and self.mode != "dry_run":
            shot = str(self.cfg.OUTPUT_DIR / f"fail_{index}.png")
            try:
                self.page.screenshot(path=shot)
            except Exception:
                shot = None

        return LevelResult(index, level_id, passed, len(history),
                           time.time() - t0, last_reasoning, shot)

    # --- main loop ---
    def run(self):
        try:
            self.main_page.bring_to_front()
        except Exception:
            pass
        self.main_page.goto(self.cfg.START_URL)
        self._wait_indicator()
        seen: set[str] = set()
        try:
            for i in range(1, self.cfg.MAX_LEVELS + 1):
                self.main_page.wait_for_load_state("domcontentloaded")
                self._wait_indicator()
                if self._finished():
                    print("Cyber range completed.")
                    break
                ind = self._indicator()
                if ind and ind in seen:
                    print(f"The indicator '{ind}' is repeating; stopping.")
                    break
                if ind:
                    seen.add(ind)
                print(f"\n── {ind or f'Level {i}'} ──")
                result = self.solve_level(i)
                self.report.add(result)
                if self.mode == "dry_run":
                    print("  (dry-run: single preview; done)")
                    break
                if not result.passed:
                    print("  No progress detected; stopping for review.")
                    break
        except QuitRequested:
            print("\nExit requested by the user.")
        self.report.save(self.cfg.OUTPUT_DIR / "report_qa.json")


# ──────────────────────────────────────────────────────────────────────────
# 4. CONNECTION
# ──────────────────────────────────────────────────────────────────────────

def main():
    try:
        OllamaClient(host=Config.OLLAMA_HOST).list()
    except Exception as e:
        raise SystemExit(f"Cannot connect to Ollama at {Config.OLLAMA_HOST}. "
                         f"Is it running and the model downloaded? ({e})")

    with sync_playwright() as p:
        browser = p.chromium.connect_over_cdp(Config.CDP_URL)
        context = browser.contexts[0] if browser.contexts else browser.new_context()
        page = context.pages[0] if context.pages else context.new_page()
        page.set_default_timeout(Config.TIMEOUT_MS)
        try:
            CyberRangeAgent(page).run()
        finally:
            pass   # we don't close your browser


if __name__ == "__main__":
    main()
