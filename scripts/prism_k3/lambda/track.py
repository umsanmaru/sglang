#!/usr/bin/env python3
"""Lambda의 K3 로딩 log를 10초마다 읽어 track.html로 다시 쓴다. 사용: track.py <tag>"""
import subprocess, sys, re, time, html, os

TAG = sys.argv[1] if len(sys.argv) > 1 else "exp12gb_v6"
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "track.html")
NL = 92  # MoE layer 1..92
REMOTE = (
    "cd ~/k3; T=%s; echo NOW $(date +%%s); echo START $(cat start_$T); "
    "tmux has-session -t k3real 2>/dev/null && echo ALIVE 1 || echo ALIVE 0; "
    "grep -a -o 'shards: *[0-9]*%% Completed | [0-9/]* \\[[0-9:]*<[0-9:?]*, *[0-9.]*s/it' k3_full_$T.log | tail -1 | sed 's/^/SHARD /'; "
    "grep -a -o '\\[20[0-9-]* [0-9:]* TP0\\] \\[prism\\] layer [0-9]*[: ].*' k3_full_$T.log | cut -c1-200 | sed 's/^/L /'; "
    "grep -a -E 'Traceback \\(most|out of memory|Not enough memory|fired up|Load weight end|gen throughput' k3_full_$T.log | tail -8 | cut -c1-230 | sed 's/^/EV /'; "
    "tail -1 mem_$T.log | sed 's/^/MEM /'; "
    "awk '{if($2>m)m=$2} END{print \"PEAK\", m}' mem_$T.log"
) % TAG


def fetch():
    r = subprocess.run(
        ["ssh", "-i", os.path.expanduser("~/.ssh/lambda"), "-o", "ConnectTimeout=15",
         "ubuntu@" + os.environ["K3_HOST"], REMOTE], capture_output=True, text=True, timeout=60)
    return r.stdout


def render(txt):
    now = start = 0; alive = "?"; shard = ""; mem = []; peak = ""; ev = []
    L = {}  # layer -> dict
    for line in txt.splitlines():
        k, _, v = line.partition(" ")
        if k == "NOW": now = int(v)
        elif k == "START": start = int(v)
        elif k == "ALIVE": alive = v
        elif k == "SHARD": shard = v
        elif k == "MEM": mem = v.split()
        elif k == "PEAK": peak = v
        elif k == "EV": ev.append(v)
        elif k == "L":
            m = re.match(r"\[\S+ (\S+) TP0\] \[prism\] layer (\d+)(.*)", v)
            if not m: continue
            ts, n, rest = m.group(1), int(m.group(2)), m.group(3)
            d = L.setdefault(n, {})
            if "registering in background" in rest:
                d["loaded"] = ts
            r2 = re.search(r"registered \(hot=(\w+) cold=(\w+).*?prepare ([\d.]+)s cold_load ([\d.]+)s register ([\d.]+)s", rest)
            if r2:
                d.update(done=ts, hot=r2.group(1), cold=r2.group(2), prep=float(r2.group(3)),
                         cl=float(r2.group(4)), reg=float(r2.group(5)))
    sm = re.search(r"(\d+)% Completed \| (\d+)/(\d+) \[([\d:]+)<([\d:?]+), *([\d.]+)s/it", shard)
    sp, sd, st, sel, seta, srate = (sm.groups() if sm else ("0", "0", "96", "-", "-", "-"))
    nload = sum(1 for d in L.values() if "loaded" in d or "done" in d)
    ndone = sum(1 for d in L.values() if "done" in d)
    el = now - start
    state = "실행 중" if alive == "1" else "종료됨"
    if any("fired up" in e for e in ev): state = "서버 준비 완료"
    if any(("Traceback" in e or "out of memory" in e or "Not enough memory" in e) for e in ev): state = "실패"
    cells = []
    for n in range(1, NL + 1):
        d = L.get(n, {})
        if "done" in d:
            cls = "done"; tip = f"layer {n}\n읽기 끝 {d.get('loaded','-')}\n등록 끝 {d['done']}\nprepare {d['prep']}s / cold 적재 {d['cl']}s / GPU 등록 {d['reg']}s\nhot={d['hot']} cold={d['cold']}"
            sub = f"{d['prep']+d['cl']+d['reg']:.0f}s"
        elif "loaded" in d:
            cls = "work"; tip = f"layer {n}\n읽기 끝 {d['loaded']}\n등록 대기/진행 중"; sub = "…"
        else:
            cls = "wait"; tip = f"layer {n}\n아직 읽는 중"; sub = ""
        cells.append(f'<div class="c {cls}" title="{html.escape(tip)}"><b>{n}</b><i>{sub}</i></div>')
    done = [d for d in L.values() if "done" in d]
    avg = (sum(d["prep"] + d["cl"] + d["reg"] for d in done) / len(done)) if done else 0
    last8 = sorted((n for n, d in L.items() if "done" in d))[-8:]
    rows = "".join(
        f"<tr><td>{n}</td><td>{L[n].get('loaded','-')}</td><td>{L[n]['done']}</td><td>{L[n]['prep']}</td>"
        f"<td>{L[n]['cl']}</td><td>{L[n]['reg']}</td><td>{L[n]['hot']}</td></tr>" for n in reversed(last8))
    g = lambda i: f"{int(mem[i])/1024:.1f}" if len(mem) > i else "-"
    pk = f"{int(peak)/1024:.1f}" if peak.isdigit() else "-"
    evh = "".join(f"<div>{html.escape(e)}</div>" for e in ev) or "<div>(없음)</div>"
    return f"""<!doctype html><html lang="ko"><head><meta charset="utf-8"><meta http-equiv="refresh" content="5">
<title>K3 로딩 진행 — {TAG}</title><style>
body{{font:14px -apple-system,sans-serif;background:#14161a;color:#e6e6e6;margin:24px;max-width:1100px}}
h1{{font-size:18px;margin:0 0 4px}} .sub{{color:#9aa;margin-bottom:18px}}
.k{{display:grid;grid-template-columns:repeat(5,1fr);gap:10px;margin-bottom:18px}}
.k div{{background:#1e2127;border-radius:8px;padding:10px 12px}} .k span{{display:block;color:#9aa;font-size:12px}} .k b{{font-size:18px}}
.bar{{height:22px;background:#262a31;border-radius:6px;overflow:hidden;margin:4px 0 16px;position:relative}}
.bar > div{{height:100%}} .bar em{{position:absolute;left:10px;top:2px;font-style:normal;font-size:13px}}
.g{{display:grid;grid-template-columns:repeat(23,1fr);gap:4px;margin:6px 0 10px}}
.c{{border-radius:5px;padding:4px 0;text-align:center;font-size:11px;line-height:1.25}} .c b{{display:block}} .c i{{font-style:normal;opacity:.8;font-size:10px;display:block;height:12px}}
.wait{{background:#262a31;color:#778}} .work{{background:#b7791f;color:#fff}} .done{{background:#2f855a;color:#fff}}
.lg span{{display:inline-block;width:11px;height:11px;border-radius:3px;margin:0 5px 0 14px;vertical-align:-1px}}
table{{border-collapse:collapse;margin-top:6px}} td,th{{padding:4px 12px;border-bottom:1px solid #2a2e36;text-align:right}} th{{color:#9aa;font-weight:500}}
.ev{{background:#1e2127;border-radius:8px;padding:10px 12px;font:12px ui-monospace,monospace;white-space:pre-wrap;word-break:break-all}}
h2{{font-size:14px;margin:20px 0 4px;color:#cbd}}</style></head><body>
<h1>Kimi-K3 로딩 진행 — {TAG}</h1>
<div class="sub">상태: <b>{state}</b> · 시작 후 {el//60}분 {el%60}초 · 갱신 {time.strftime('%H:%M:%S')} (10초마다 수집, 5초마다 새로 고침)</div>
<div class="k"><div><span>host 사용</span><b>{g(1)} GiB</b></div><div><span>host peak</span><b>{pk} GiB</b></div>
<div><span>page cache</span><b>{g(2)} GiB</b></div><div><span>GPU 0 (rank 0)</span><b>{g(4)} GiB</b></div><div><span>GPU 1 (rank 1)</span><b>{g(5)} GiB</b></div></div>
<h2>1. shard 읽기 (disk/page cache → 모델 tensor)</h2>
<div class="bar"><div style="width:{sp}%;background:#3182ce"></div><em>{sd}/{st} shard · {sp}% · 경과 {sel} · 남음 {seta} · {srate} s/shard</em></div>
<h2>2. layer 등록 (tensor → hot: GPU 0 / warm: pinned host / cold: kt-kernel host)</h2>
<div class="bar"><div style="width:{ndone*100/NL:.1f}%;background:#2f855a"></div><em>등록 끝 {ndone}/{NL} · 읽기 끝 {nload}/{NL} · layer당 평균 {avg:.1f}s</em></div>
<div class="lg"><span class="wait" style="margin-left:0"></span>읽는 중<span class="work"></span>읽기 끝, 등록 대기/진행<span class="done"></span>등록 끝 (숫자: 그 layer의 등록 시간)</div>
<div class="g">{''.join(cells)}</div>
<h2>최근 등록된 layer</h2>
<table><tr><th>layer</th><th>읽기 끝</th><th>등록 끝</th><th>prepare (s)</th><th>cold 적재 (s)</th><th>GPU 등록 (s)</th><th>hot</th></tr>{rows}</table>
<h2>주요 log</h2><div class="ev">{evh}</div>
</body></html>"""


while True:
    try:
        page = render(fetch())
        tmp = OUT + ".tmp"
        open(tmp, "w").write(page)
        os.replace(tmp, OUT)
    except Exception as e:  # ssh 일시 실패는 넘어간다
        print("err", e, flush=True)
    time.sleep(10)
