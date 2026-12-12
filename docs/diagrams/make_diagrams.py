"""Draws the architecture and prompt-layout diagrams as SVG, then renders PNGs with rsvg-convert.

Run: python3 docs/diagrams/make_diagrams.py   (needs rsvg-convert: brew install librsvg)
"""
import pathlib
import subprocess
from xml.sax.saxutils import escape

OUT = pathlib.Path(__file__).resolve().parent.parent / "img"
FONT = "Helvetica Neue, Helvetica, Arial, sans-serif"
MONO = "SF Mono, Menlo, Andale Mono, monospace"

INK, INK2, INK3 = "#191919", "#555555", "#8a8a8a"
LINE = "#c9c9c9"
SURFACE = "#ffffff"
GW, GW_BG = "#257de0", "#eaf2fc"        # gateway: blue
VL, VL_BG = "#00a383", "#e6f6f2"        # vLLM: aqua
GPU, GPU_BG = "#6a4ce2", "#efecfc"      # GPU: violet
CL_BG = "#f4f4f4"                       # client / neutral
CACHED, COMPUTED = "#9dbbe6", "#f47230"  # prompt parts


class Svg:
    def __init__(self, w, h):
        self.w, self.h, self.parts = w, h, []

    def add(self, s):
        self.parts.append(s)

    def rect(self, x, y, w, h, fill, stroke="none", sw=1.5, r=10, dash=None):
        d = f' stroke-dasharray="{dash}"' if dash else ""
        self.add(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}"{d}/>')

    def text(self, x, y, s, size=15, color=INK, weight=400, anchor="start", mono=False, italic=False):
        fam = MONO if mono else FONT
        st = ' font-style="italic"' if italic else ""
        self.add(f'<text x="{x}" y="{y}" font-family="{fam}" font-size="{size}" fill="{color}" font-weight="{weight}" text-anchor="{anchor}" xml:space="preserve"{st}>{escape(s)}</text>')

    def arrow(self, x1, y1, x2, y2, color=INK2, sw=2, dash=None):
        d = f' stroke-dasharray="{dash}"' if dash else ""
        self.add(f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{color}" stroke-width="{sw}" marker-end="url(#ah)"{d}/>')

    def save(self, name, scale=2):
        svg = (f'<svg xmlns="http://www.w3.org/2000/svg" width="{self.w}" height="{self.h}" viewBox="0 0 {self.w} {self.h}">'
               f'<defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">'
               f'<path d="M0,0 L10,5 L0,10 z" fill="{INK2}"/></marker></defs>'
               f'<rect width="100%" height="100%" fill="{SURFACE}"/>' + "".join(self.parts) + "</svg>")
        (OUT / f"{name}.svg").write_text(svg)
        subprocess.run(["rsvg-convert", "-z", str(scale), "-o", str(OUT / f"{name}.png"), str(OUT / f"{name}.svg")], check=True)
        print("wrote", OUT / f"{name}.png")


def card(s, x, y, w, h, color, bg, title, subtitle=None):
    s.rect(x, y, w, h, bg, color, sw=2, r=14)
    s.text(x + 20, y + 34, title, 20, color, 700)
    if subtitle:
        s.text(x + 20, y + 56, subtitle, 13.5, INK2)


def step(s, x, y, w, n, title, detail, color):
    s.rect(x, y, w, 64, SURFACE, LINE, sw=1, r=8)
    s.add(f'<circle cx="{x + 22}" cy="{y + 32}" r="13" fill="{color}"/>')
    s.text(x + 22, y + 37, str(n), 14, SURFACE, 700, "middle")
    s.text(x + 46, y + 27, title, 15, INK, 600)
    s.text(x + 46, y + 48, detail, 12.5, INK2)


def architecture():
    s = Svg(1640, 1010)
    s.text(40, 52, "Gemma 4 decider: serving architecture", 26, INK, 700)
    s.text(40, 80, "One H100 · Rust gateway + vLLM 0.35 · merged LoRA in FP8 · one forward pass per question, no text generation", 15, INK2)

    # client
    card(s, 40, 130, 300, 470, INK3, CL_BG, "Client", "search front end / app")
    s.text(60, 220, "POST /decide", 14, INK, 600, mono=True)
    for i, line in enumerate(['{"message": "taco shells",', ' "questions": [', '   {"menu": "router",', '    "text": ""}, … up to 20', ' ]}']):
        s.text(60, 246 + 21 * i, line, 12.5, INK2, mono=True)
    s.text(60, 380, "Response", 14, INK, 600)
    for i, line in enumerate(['{"answers": [', '  {"menu": "router",', '   "answer": "A",', '   "probs": [0.91, 0.06, 0.03]}', ' ], "engine": 0}']):
        s.text(60, 406 + 21 * i, line, 12.5, INK2, mono=True)

    # gateway
    gx, gw = 400, 480
    card(s, gx, 130, gw, 470, GW, GW_BG, "Rust gateway", "axum + tokio · one ~230-line binary · decider-gateway")
    steps = [
        ("Tokenize in-process", "HF tokenizers crate; message once, each question once"),
        ("Assemble token-id prompts", "cached menu prefix ids ++ question ++ query ++ tail"),
        ("Pick ONE engine", "hash(menu set) → home engine; spill if overloaded"),
        ("ONE batched call per request", "/v1/completions, max_tokens 1, 26 letter logprobs"),
        ("Calibrated answer", "softmax over the menu's n options ÷ temperature"),
    ]
    for i, (t, d) in enumerate(steps):
        step(s, gx + 20, 200 + 76 * i, gw - 40, i + 1, t, d, GW)

    # vLLM
    vx, vw = 1030, 570
    card(s, vx, 130, vw, 470, VL, VL_BG, "vLLM server (one per GPU)", "serve1_final.sh")
    s.rect(vx + 20, 195, vw - 40, 70, SURFACE, LINE, sw=1, r=8)
    s.text(vx + 40, 222, "API server processes × 4", 15, INK, 600)
    s.text(vx + 40, 244, "parse JSON of token ids · no tokenization · access log off", 12.5, INK2)
    s.arrow(vx + vw / 2, 265, vx + vw / 2, 290)
    s.text(vx + vw / 2 + 10, 283, "ZMQ", 11.5, INK3)
    s.rect(vx + 20, 292, vw - 40, 110, SURFACE, LINE, sw=1, r=8)
    s.text(vx + 40, 319, "EngineCore: scheduler loop (1 CPU thread)", 15, INK, 600)
    for i, line in enumerate(["continuous batching · chunked prefill · ≤ 8,192 tokens per step",
                              "prefix cache: 128-token blocks, menus computed once, then reused",
                              "max 256 sequences · max-model-len 4,096"]):
        s.text(vx + 40, 343 + 21 * i, line, 12.5, INK2)
    s.arrow(vx + vw / 2, 402, vx + vw / 2, 428)
    s.rect(vx + 20, 430, vw - 40, 150, GPU_BG, GPU, sw=2, r=8)
    s.text(vx + 40, 458, "GPU: NVIDIA H100 80 GB", 15, GPU, 700)
    for i, line in enumerate(["Gemma 4 26B-A4B (MoE, ~4B active) + LoRA merged into weights",
                              "FP8 weights (online quantization), 24.7 GiB",
                              "CUDA graphs for every step size up to 8,192 tokens",
                              "KV cache ≈ 190k tokens",
                              "output: logprobs of the 26 option letters, 1 token"]):
        s.text(vx + 40, 482 + 21 * i, line, 12.5, INK2)

    # request / response arrows
    s.arrow(340, 300, gx - 4, 300)
    s.text(370, 290, "HTTP", 12, INK3, anchor="middle")
    s.arrow(gx - 4, 440, 344, 440)
    s.arrow(gx + gw, 300, vx - 4, 300)
    s.text((gx + gw + vx) / 2, 268, "N token-id prompts", 12, INK2, anchor="middle")
    s.text((gx + gw + vx) / 2, 286, "in one request", 12, INK2, anchor="middle")
    s.arrow(vx - 4, 440, gx + gw + 4, 440)
    s.text((gx + gw + vx) / 2, 430, "letter logprobs", 12, INK2, anchor="middle")

    # scale out
    y = 640
    s.rect(40, y, 1560, 130, CL_BG, LINE, sw=1, r=14)
    s.text(60, y + 34, "Scaling out", 18, INK, 700)
    s.text(60, y + 60, "One engine per GPU, all behind the same gateway (--backends a,b,c). A customer's questions never split across engines,", 13.5, INK2)
    s.text(60, y + 80, "and the same menu set keeps landing on the engine whose prefix cache already holds it.", 13.5, INK2)
    s.text(60, y + 108, "Two engines sharing one GPU (MPS) gave no gain once the GPU was the bottleneck.", 13.5, INK2, italic=True)
    bx = 1080
    s.rect(bx, y + 30, 130, 70, GW_BG, GW, sw=2, r=8)
    s.text(bx + 65, y + 71, "gateway", 14, GW, 700, "middle")
    for i in range(3):
        ey = y + 14 + 36 * i
        s.rect(bx + 220, ey, 170, 28, VL_BG, VL, sw=1.5, r=6)
        s.text(bx + 305, ey + 19, f"GPU {i + 1} · vLLM" if i < 2 else "GPU N · vLLM", 12.5, VL, 700, "middle")
        s.arrow(bx + 130, y + 65, bx + 216, ey + 14, sw=1.5)

    # offline pipeline
    y = 810
    s.text(40, y, "Offline (not in the request path)", 18, INK, 700)
    boxes = [("Train LoRA", "A100 80 GB, Colab\n1 epoch · 87.0% acc"),
             ("Adapter", "GitHub release adapter-v1\n+ Google Drive"),
             ("merge_lora.py", "base from Hugging Face\nW += B·A, local disk only"),
             ("prep_gateway.py / prep_plain.py", "menu prefixes → token ids\npadded to 128-token blocks"),
             ("Serve", "FP8 engine + gateway\nwarm-up fills the cache")]
    bw, gap = 280, 40
    for i, (t, d) in enumerate(boxes):
        x = 40 + i * (bw + gap)
        s.rect(x, y + 20, bw, 92, SURFACE, LINE, sw=1.5, r=10)
        s.text(x + 16, y + 48, t, 14.5, INK, 700)
        for j, line in enumerate(d.split("\n")):
            s.text(x + 16, y + 72 + 20 * j, line, 12.5, INK2)
        if i:
            s.arrow(x - gap + 4, y + 66, x - 4, y + 66)
    s.text(40, 990, "Status 2026-12-12 · details in docs/architecture.md", 12, INK3)
    s.save("architecture")


def prompt_layout():
    rows = [
        ("Chat-template baseline", "20 questions · banking messages", "pad → 128", 37,
         ["question ~14", "message ~19", "chat tail ~12"], "~740", "30 / 45"),
        ("A20", "20 questions · question text per request", "pad → 128", 21,
         ["Q: question ~14", "query ~3", "tail 4"], "~430", "80 / 90"),
        ("B20", "20 questions · question cached", "+ question, pad → 128", 10,
         ["Query: ~3 + 3", "tail 4"], "~205", "100 / 100–110"),
        ("B1", "1 question · search router", "+ question, pad → 128", 10,
         ["Query: ~3 + 3", "tail 4"], "~10", "2,000 / ~2,450"),
    ]
    s = Svg(1700, 300 + 130 * len(rows))
    s.text(40, 52, "Prompt layout: what is cached and what is computed per request", 26, INK, 700)
    s.text(40, 80, "Each question is one prompt. Only the orange part is new work for the GPU; it sets throughput. One H100, one engine.", 15, INK2)

    cx, cw, unit = 330, 420, 10.5        # cached block is schematic; computed width is to scale (px per token)
    hx = cx + cw + 30 + 37 * unit + 95
    s.text(cx, 132, "CACHED (identical across requests, 128–1,152 tokens; not to scale)", 12.5, INK3, 600)
    s.text(cx + cw + 30, 132, "COMPUTED per question (to scale)", 12.5, INK3, 600)
    s.text(hx, 132, "tokens / request", 12.5, INK3, 600)
    s.text(hx + 160, 132, "max req/s at p95 ≤ 100 / ≤ 125 ms", 12.5, INK3, 600)

    for i, (name, sub, cached_note, comp, segs, per_req, rps) in enumerate(rows):
        y = 160 + 130 * i
        s.text(40, y + 34, name, 19, INK, 700)
        s.text(40, y + 58, sub, 13, INK2)
        s.rect(cx, y + 4, cw, 80, CACHED, r=6)
        s.text(cx + 14, y + 37, "bos + system + options menu", 13.5, INK, 600)
        s.text(cx + 14, y + 58, cached_note, 12.5, INK)
        x = cx + cw + 30
        s.text(x - 15, y + 48, "+", 18, INK3, 700, "middle")
        total = comp * unit
        s.rect(x, y + 4, total, 80, COMPUTED, r=6)
        # segment labels inside the computed bar
        for j, seg in enumerate(segs):
            s.text(x + 10, y + 26 + 21 * j, seg, 12.5, SURFACE, 600)
        s.text(x + total + 10, y + 48, f"{comp} tok", 13, INK2)
        s.text(hx, y + 48, per_req, 18, INK, 700)
        s.text(hx + 160, y + 48, rps, 18, INK, 700)
        if i < len(rows) - 1:
            s.add(f'<line x1="40" y1="{y + 108}" x2="1600" y2="{y + 108}" stroke="#ececec" stroke-width="1"/>')

    y = 160 + 130 * len(rows) + 10
    s.text(40, y + 20, "The answer is read from the next-token logprobs of the option letters after the tail \"Answer: (\".", 13.5, INK2)
    s.text(40, y + 42, "Plain-format rows (A20, B20, B1) are speed only: the adapter was trained on the chat template and must be retrained for this format.", 13.5, INK2)
    s.text(40, y + 64, "Queries: grocery search terms, mean 3.2 tokens. Baseline messages carried a random reference number to defeat caching (~19 tokens).", 13.5, INK2)
    s.save("prompt_layout")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    architecture()
    prompt_layout()
