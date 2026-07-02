# QA Agent for Cyber Range (v14 · Ollama · ultralight)

An agent that works through and solves the levels of **your** web cyber range,
reasoning level by level, operating **on your own already-logged-in browser** and
letting you **watch it, validate it and take over** live. The brain runs **100%
locally with Ollama**: no API key, no credits and no per-call cost.

This version ships in **ultralight mode by default**: a very small text model
(`llama3.2:1b`) with **no vision**, aimed at modest machines (even without a GPU).
You handle the visual part (locating the diagram node) with the **manual
handover** (key `g`).

> Files: `cyber_range_agent_v14_en.py` · `requirements.txt`

---

## 1. How it works

For each level the agent repeats a **perceive → reason → act** cycle:

1. **Perceive** the active tab: task text, interactive elements (with a stable
   `id`), diagram nodes, terminal output and, **if you enable vision**, a screenshot.
2. **Reason**: it sends that state to a local model served by **Ollama**, which
   decides the **next action** and returns it as JSON.
3. **Act**: it executes that action in the browser and starts again.

The code is the *harness*; the reasoning comes from the local model.

> **Why ultralight mode:** the steps the agent does on its own (reading the task,
> filling in answers, typing commands) are **text**. The truly visual part you do
> yourself with `g`. So by default it runs **without vision**, with a small model:
> much faster and lighter.

> **Capability floor:** a 1B model is fast but reasons poorly. It is fine for
> simple "read and answer" modules; on long command chains it is less reliable.
> If you need more accuracy and your machine allows it, move up to a larger model
> (`qwen2.5:3b`) or use vision with a light VLM (`qwen3-vl:4b`).

---

## 2. Requirements and installation

- **Python 3.10+**.
- **Python dependencies:** `pip install -r requirements.txt`
  (in *attach* mode you don't need `playwright install chromium`).
- **Ollama installed, running and with a model downloaded** (see section 3).

No API key is required.

---

## 3. Set up Ollama (step by step)

### 3.1 Install and start

- **macOS / Windows:** download the app from `https://ollama.com/download`.
- **Linux:** `curl -fsSL https://ollama.com/install.sh | sh`

Check it responds: `curl http://localhost:11434` should say `Ollama is running`.
If not, start it with `ollama serve`.

### 3.2 Download the model

**Ultralight (default), text without vision:**
```
ollama pull llama3.2:1b
```
Slightly more capable alternatives if your machine allows: `qwen2.5:1.5b`,
`qwen2.5:3b`. And only if a module needs to **read pixels** (a canvas console),
a light VLM: `qwen3-vl:4b`.

Confirm the exact name with `ollama list`.

### 3.3 Connect it to the agent

In `cyber_range_agent_v14_en.py`, inside `Config` (already set like this):

```python
OLLAMA_HOST = "http://localhost:11434"
MODEL = "llama3.2:1b"   # EXACTLY the name from "ollama list"
VISION = False          # True only if you need to read pixels (with a VLM)
NUM_CTX = 4096          # small model + short prompt: 4096 is plenty
```

**The rules that trip people up most:** `MODEL` must match `ollama list`
character for character; and `VISION = True` only with a vision-capable model.

---

## 4. Configure the rest of the script

| Setting | What it is |
| --- | --- |
| `START_URL` | The training-run URL where the levels live. |
| `LEVEL_INDICATOR` | Selector of the stable element whose text identifies the level/module (on this CRCZP platform it is `.level-title`). Do **not** use `text=...`. |
| `NODE_SELECTOR` | **OPTIONAL.** Only if the agent clicks the diagram nodes itself. With the manual handover (`g`) leave it `""`. |
| `VISION` | `False` (light) or `True` (needs a vision-capable model). |
| `NUM_CTX` | Ollama context window. If you see "exceeds the available context", raise it. |
| `CONSOLE_WAIT_MS` | Wait after sending a command so the output appears. |
| `FINISHED_TEXT` | (Optional) phrase on the final screen. `""` if you don't have one. |
| `EXECUTION_MODE` | `"confirm"` (recommended), `"auto"` or `"dry_run"`. |
| `TEMPERATURE` / `STEP_DELAY_MS` | Randomness / pause between steps in `auto`. |

---

## 5. Start Chrome and launch the agent

### 5.1 Chrome with debugging + login

Launch Chrome with the debugging port and a separate profile:

- **macOS:** `/Applications/Google\ Chrome.app/Contents/MacOS/Google\ Chrome --remote-debugging-port=9222 --user-data-dir="$HOME/chrome-qa"`
- **Windows:** `"C:\Program Files\Google\Chrome\Application\chrome.exe" --remote-debugging-port=9222 --user-data-dir="C:\chrome-qa"`
- **Linux:** `google-chrome --remote-debugging-port=9222 --user-data-dir="$HOME/chrome-qa"`

**Important:** that Chrome uses a clean, separate profile. **Log in to your cyber
range BY HAND in that window** (otherwise the agent ends up on the login screen).
Leave the training-run tab in front. Check the port at
`http://localhost:9222/json/version`.

### 5.2 Start-up order

1. Ollama running + model downloaded (`llama3.2:1b`).
2. Chrome with debugging + **logged in in that window**.
3. `python cyber_range_agent_v14_en.py`

---

## 6. Modes and MANUAL HANDOVER

**Modes** (`EXECUTION_MODE`): `confirm` (step by step), `auto` (on its own),
`dry_run` (preview and stop).

**Keys in `confirm` mode:**

| Key | Action |
| --- | --- |
| `Enter` | run the proposed action |
| `s` | skip this action |
| `v` | change the value it is about to type (command, answer…) |
| `g` | **manual step / handover** (you do it) |
| `a` | switch to automatic |
| `q` | quit (saving the report) |

**Manual handover (`g`)** — for the diagram:

1. When it reaches the diagram part, press **`g`**.
2. The agent stops and asks you to open the node's console by hand.
3. The console opens in its new tab.
4. Go back to the terminal and press **Enter**: the agent **switches to that tab**
   and takes back control, now operating the console.

With this handover, **`NODE_SELECTOR` is optional** (leave it `""`).

---

## 7. How it detects that a level is passed

It stores the text of `LEVEL_INDICATOR` at the start of the level and, after each
action, reads it again. **When that text changes** (to the next module's title),
it marks the level passed. If you see `WARNING: LEVEL_INDICATOR ... not found`
with the page URL, check that you are logged in in that window and that the
selector is correct.

---

## 8. Lab levels (diagram → console)

1. Press `g`, open the node's console yourself and let the agent take over in the
   new tab.
2. In the console: **click** to focus → `type` commands → `key` Enter → read the
   output → `switch_tab("main")` to submit the answer.

**If the terminal output is not read** (the console paints on canvas, not the
DOM): enable `VISION = True` and use a light VLM (`qwen3-vl:4b`).

---

## 9. Actions the agent can use

`click(id[,button])` · `dblclick(id)` · `hover(id)` · `click_xy(x,y[,button])` ·
`fill(id,value)` · `type(value)` · `key(value)` · `press(id,value)` ·
`select(id,value)` · `goto(value)` · `switch_tab(value)` · `done` · `give_up`

---

## 10. Results and stopping

In `qa_results/`: `report_qa.json` (passed/failed, steps, times) and
`fail_N.png` for each level not passed.

**To stop:** in `confirm`, `q` (clean, saves the report); in any mode, `Ctrl+C`
(or close the terminal). Don't close Chrome to stop it.

---

## 11. Screenshot

![Screenshot](./screenshot.png)

---

## 12. Common problems

| Symptom | Cause / fix |
| --- | --- |
| `Cannot connect to Ollama...` | Ollama not running, or `MODEL` not downloaded. |
| "model not found" | `MODEL` doesn't match `ollama list`. |
| `WARNING: LEVEL_INDICATOR ... not found` + login URL | You are not logged in in the debugging Chrome window. |
| `exceeds the available context` | Raise `NUM_CTX`. |
| Very slow | Probably CPU with no GPU; use a smaller model and `VISION=False`. |
| Proposes wrong actions | The 1B model is limited; move up to `qwen2.5:3b` if your machine allows. |
| Marks everything as failed | Wrong `LEVEL_INDICATOR`. |
| Gets stuck on the diagram | Use the manual handover `g`. |
| Doesn't read terminal output | If it's canvas, enable vision with a light VLM. |

---

## 13. Scope reminder

A tool for **your own** cyber range, in a controlled and authorised environment.
The agent acts within your session and delegates the reasoning to the local
model, which applies its own judgement at each step.
