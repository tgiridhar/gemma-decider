"""Architecture, prompt-layout and offline-pipeline diagrams as SVG (sized for a ~900 px README column).

Run: python3 docs/diagrams/make_diagrams.py
"""
import pathlib
from xml.sax.saxutils import escape

OUT = pathlib.Path(__file__).resolve().parent.parent / "img"
SANS = "-apple-system, 'Helvetica Neue', Helvetica, Arial, sans-serif"
MONO = "'SF Mono', Menlo, Consolas, 'Liberation Mono', monospace"

INK, INK2, INK3, RULE = "#1a1a1a", "#5c5c5c", "#8c8c8c", "#d9d9d9"
PANEL = "#f7f7f7"
BLUE, BLUE_BG = "#1f6fd1", "#eef4fc"
AQUA, AQUA_BG = "#00876c", "#e9f6f2"
VIOLET, VIOLET_BG = "#5b3fd6", "#f1eefc"
CACHED = "#b9cdea"
Q_SEG, MSG_SEG, TAIL_SEG = "#f8b183", "#f47230", "#b5490f"   # question, message/query, tail


class Svg:
    def __init__(self, w, h):
        self.w, self.h, self.body = w, h, []

    def __call__(self, s):
        self.body.append(s)

    def rect(self, x, y, w, h, fill, stroke="none", sw=1, r=8):
        self(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}"/>')

    def text(self, x, y, s, size=12, color=INK, weight=400, anchor="start", mono=False):
        fam = MONO if mono else SANS
        self(f'<text x="{x}" y="{y}" font-family="{fam}" font-size="{size}" fill="{color}" font-weight="{weight}" '
             f'text-anchor="{anchor}" xml:space="preserve">{escape(s)}</text>')

    def arrow(self, x1, y1, x2, y2, color=INK3, sw=1.4):
        self(f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{color}" stroke-width="{sw}" marker-end="url(#ah)"/>')

    def save(self, name):
        head = (f'<svg xmlns="http://www.w3.org/2000/svg" width="{self.w}" height="{self.h}" viewBox="0 0 {self.w} {self.h}">'
                f'<defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">'
                f'<path d="M0,1 L9,5 L0,9 z" fill="{INK3}"/></marker>'
                f'<filter id="sh" x="-5%" y="-5%" width="110%" height="120%"><feDropShadow dx="0" dy="1" stdDeviation="1.2" flood-opacity="0.10"/></filter></defs>'
                f'<rect width="100%" height="100%" fill="#ffffff"/>')
        (OUT / f"{name}.svg").write_text(head + "\n".join(self.body) + "</svg>\n")
        print("wrote", OUT / f"{name}.svg")


def panel(s, x, y, w, h, color, bg, title, sub):
    s('<g filter="url(#sh)">')
    s.rect(x, y, w, h, bg, color, 1.4, 12)
    s("</g>")
    s.text(x + 16, y + 26, title, 15, color, 700)
    s.text(x + 16, y + 44, sub, 11, INK2)


def tile(s, x, y, w, h, title, lines, accent=None):
    s.rect(x, y, w, h, "#ffffff", RULE, 1, 7)
    if accent:
        s.rect(x, y, 4, h, accent, r=2)
    s.text(x + 14, y + 19, title, 12.5, INK, 600)
    for i, line in enumerate(lines):
        s.text(x + 14, y + 36 + 15 * i, line, 11, INK2)


def architecture():
    s = Svg(960, 560)
    # client
    panel(s, 16, 16, 184, 372, INK3, PANEL, "Client", "search front end")
    s.text(32, 88, "POST /decide", 11.5, INK, 700, mono=True)
    for i, line in enumerate(['{"message":', '  "taco shells",', ' "questions": [', '  {"menu": "router",', '   "text": ""}', '  … up to 20 ]}']):
        s.text(32, 108 + 15 * i, line, 10.5, INK2, mono=True)
    s.text(32, 232, "200 OK", 11.5, INK, 700, mono=True)
    for i, line in enumerate(['{"answers": [', ' {"menu": "router",', '  "answer": "A",', '  "probs": [.91,.06,.03]', ' }]}']):
        s.text(32, 252 + 15 * i, line, 10.5, INK2, mono=True)

    # gateway
    gx, gw = 236, 300
    panel(s, gx, 16, gw, 372, BLUE, BLUE_BG, "Rust gateway", "axum · tokio · tokenizers · ~230 lines")
    steps = [("Tokenize in Rust", "message once, each question once"),
             ("Build token-id prompts", "cached menu ids + question + query + tail"),
             ("Route by menu set", "same menus → same engine → warm cache"),
             ("One call per customer request", "N prompts · max_tokens 1 · 26 logprobs"),
             ("Calibrate", "softmax over the menu's n options ÷ T")]
    for i, (t, d) in enumerate(steps):
        y = 68 + 63 * i
        s.rect(gx + 12, y, gw - 24, 52, "#ffffff", RULE, 1, 7)
        s(f'<circle cx="{gx + 32}" cy="{y + 26}" r="10" fill="{BLUE}"/>')
        s.text(gx + 32, y + 30, str(i + 1), 11, "#ffffff", 700, "middle")
        s.text(gx + 52, y + 22, t, 12.5, INK, 600)
        s.text(gx + 52, y + 39, d, 11, INK2)

    # vLLM
    vx, vw = 592, 352
    panel(s, vx, 16, vw, 372, AQUA, AQUA_BG, "vLLM 0.35", "one engine per GPU · serve1_final.sh")
    tile(s, vx + 12, 68, vw - 24, 50, "4 API server processes", ["parse token ids · no tokenizer · access log off"], AQUA)
    s.arrow(vx + vw / 2, 118, vx + vw / 2, 132)
    tile(s, vx + 12, 134, vw - 24, 82, "EngineCore · one scheduler thread",
         ["continuous batching · ≤ 8,192 tokens per step", "prefix cache in 128-token blocks", "menus computed once, then reused"], AQUA)
    s.arrow(vx + vw / 2, 216, vx + vw / 2, 230)
    s.rect(vx + 12, 232, vw - 24, 144, VIOLET_BG, VIOLET, 1.2, 7)
    s.text(vx + 26, 253, "H100 80 GB", 12.5, VIOLET, 700)
    for i, line in enumerate(["Gemma 4 26B-A4B (MoE, ~4B active per token)", "LoRA merged into weights · FP8 · 24.7 GiB",
                              "CUDA graphs for every step ≤ 8,192 tokens", "KV cache ≈ 190k tokens",
                              "output: 1 token → logprobs of 26 letters"]):
        s.text(vx + 26, 274 + 19 * i, line, 11, INK2)

    # wires
    s.arrow(200, 150, gx - 3, 150)
    s.arrow(gx, 250, 203, 250)
    s.arrow(gx + gw, 150, vx - 3, 150)
    s.text((gx + gw + vx) / 2, 142, "token ids", 10, INK3, anchor="middle")
    s.arrow(vx, 250, gx + gw + 3, 250)
    s.text((gx + gw + vx) / 2, 242, "logprobs", 10, INK3, anchor="middle")

    # scale-out
    s.rect(16, 408, 928, 136, PANEL, RULE, 1, 12)
    s.text(32, 434, "Scaling out", 13, INK, 700)
    for i, line in enumerate(["One engine per GPU behind one gateway. A customer's questions",
                              "never split across engines, and a menu set keeps landing on the",
                              "engine whose prefix cache holds it. Two engines sharing one GPU",
                              "under MPS added no capacity once the GPU was the bottleneck."]):
        s.text(32, 456 + 18 * i, line, 11.5, INK2)
    bx = 560
    s.rect(bx, 452, 110, 52, BLUE_BG, BLUE, 1.4, 8)
    s.text(bx + 55, 483, "gateway", 12, BLUE, 700, "middle")
    for i, lab in enumerate(["GPU 1 · vLLM", "GPU 2 · vLLM", "GPU N · vLLM"]):
        y = 428 + 36 * i
        s.rect(bx + 190, y, 150, 26, AQUA_BG, AQUA, 1.2, 6)
        s.text(bx + 265, y + 17, lab, 11, AQUA, 700, "middle")
        s.arrow(bx + 110, 478, bx + 187, y + 13)
    s.save("architecture")


def prompt_layout():
    rows = [
        ("Chat-template baseline", "20 q · banking messages", "system + options menu", "pad → 128-token block",
         [(14, Q_SEG, "question"), (11, MSG_SEG, "message"), (12, TAIL_SEG, "chat tail")], "~740", "30 / 45"),
        ("A20", "20 q · question sent", "system + options menu", "pad → 128-token block",
         [(14, Q_SEG, "question"), (3, MSG_SEG, ""), (4, TAIL_SEG, "")], "~430", "80 / 90"),
        ("B20", "20 q · question cached", "system + menu + question", "pad → 128-token block",
         [(3, Q_SEG, ""), (3, MSG_SEG, ""), (4, TAIL_SEG, "")], "~205", "100 / 100–110"),
        ("B1", "1 q · search router", "system + menu + question", "pad → 128-token block",
         [(3, Q_SEG, ""), (3, MSG_SEG, ""), (4, TAIL_SEG, "")], "~10", "2,000 / ~2,450"),
    ]
    s = Svg(960, 112 + 70 * len(rows) + 56)
    cx, cw, gx, unit = 176, 196, 400, 5.6
    tx, rx = 672, 772
    s.text(cx, 28, "CACHED, not to scale", 10.5, INK3, 600)
    s.text(gx, 28, "COMPUTED per question, to scale", 10.5, INK3, 600)
    s.text(tx, 28, "TOKENS / REQ", 10.5, INK3, 600)
    s.text(rx, 28, "REQ/S AT P95 ≤ 100 / ≤ 125 MS", 10.5, INK3, 600)
    lx = gx
    for col, lab in [(Q_SEG, "question (or “Query:” label)"), (MSG_SEG, "message / query"), (TAIL_SEG, "answer tail")]:
        s.rect(lx, 44, 11, 11, col, r=2)
        s.text(lx + 16, 54, lab, 10.5, INK2)
        lx += 16 + len(lab) * 5.6 + 18
    for i, (name, sub, c1, c2, segs, per_req, rps) in enumerate(rows):
        y = 82 + 70 * i
        s.text(16, y + 22, name, 13.5, INK, 700)
        s.text(16, y + 40, sub, 11, INK2)
        s.rect(cx, y + 4, cw, 46, CACHED, r=5)
        s.text(cx + 12, y + 23, c1, 11.5, INK, 600)
        s.text(cx + 12, y + 40, c2, 10.5, INK2)
        x = gx
        for n, col, lab in segs:
            w = n * unit
            s.rect(x, y + 4, w - 2, 46, col, r=3)
            if lab:
                s.text(x + 7, y + 31, lab, 10.5, "#ffffff" if col != Q_SEG else INK, 600)
            x += w
        total = sum(n for n, _, _ in segs)
        s.text(x + 8, y + 31, f"{total} tok", 11, INK2)
        s.text(tx, y + 32, per_req, 14, INK, 700)
        s.text(rx, y + 32, rps, 14, INK, 700)
        if i < len(rows) - 1:
            s(f'<line x1="16" y1="{y + 62}" x2="944" y2="{y + 62}" stroke="#eeeeee"/>')
    y = 82 + 70 * len(rows) + 12
    s.text(16, y, "The answer is the next-token distribution over option letters after the tail “Answer: (”.", 11, INK2)
    s.text(16, y + 17, "A20, B20 and B1 use the plain format and grocery queries (mean 3.2 tokens); the adapter must be retrained before their answers mean anything.", 11, INK2)
    s.text(16, y + 34, "Baseline per-question cost is the 37 tokens measured from vLLM's cache counters; its load test added a 6-token reference to each message.", 11, INK2)
    s.save("prompt_layout")


def pipeline():
    s = Svg(960, 132)
    s.text(16, 22, "OFFLINE, NOT IN THE REQUEST PATH", 10.5, INK3, 600)
    steps = [("Train LoRA", ["A100 80 GB · 1 epoch", "87.0% held-out accuracy"]),
             ("Store adapter only", ["release adapter-v1, 149 MB", "base weights never stored"]),
             ("Merge", ["merge_lora.py: W += B·A", "fp32, local disk only"]),
             ("Build menus", ["prep_*.py: menu → token ids", "padded to 128 tokens"]),
             ("Serve", ["vLLM FP8 + gateway", "warm-up fills the cache"])]
    w, gap = 168, 22
    for i, (t, lines) in enumerate(steps):
        x = 16 + i * (w + gap)
        tile(s, x, 36, w, 78, t, lines, BLUE if i < 4 else AQUA)
        if i:
            s.arrow(x - gap + 3, 75, x - 3, 75)
    s.save("pipeline")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    architecture()
    prompt_layout()
    pipeline()
