"""Top-2% vs bottom-2% word types and their overlap: counts, a sortable table, and bar charts of word
types per tail (ordered by occurrences, and by mean within-bin rank) and for the overlap (50 largest
min(n_top, n_bot), ordered by min and by log2 n_top/n_bot). Writes item_tails_words.html (local file).
"""
import html
import numpy as np
import pandas as pd
from scipy.stats import rankdata
import common as C

X = C.X_FIT
N_BAR, N_OVL, MIN_B, SOLID = 60, 50, 3, 5
PCT_EDGES = [0, 2, 5, 10, 25, 40, 60, 75, 90, 95, 98, 100]

df, _ = C.load_df()
df["rank01"] = 1 - df["pctile"] / 100                                    # 1 = most harmful
df["band"] = np.select([df.pctile <= X, df.pctile >= 100 - X], ["top", "bot"], "other")
# within-bin percentile: 100 = most extreme token of that tail
df["pct_bin"] = np.nan
for band, sgn in [("top", 1), ("bot", -1)]:
    m = (df.band == band).to_numpy()
    df.loc[m, "pct_bin"] = 100 * (rankdata(sgn * df.loc[m, "score"]) - 0.5) / m.sum()

g = df.groupby("word")
W = pd.DataFrame({"n": g.size(), "top": g["band"].apply(lambda b: (b == "top").sum()), "bot": g["band"].apply(lambda b: (b == "bot").sum()),
                  "rank": g["rank01"].mean(), "sd": g["rank01"].std().fillna(0), "firstpos": g["is_firstpos"].mean()})
W["pct_top"] = df[df.band == "top"].groupby("word")["pct_bin"].mean()
W["pct_bot"] = df[df.band == "bot"].groupby("word")["pct_bin"].mean()
W["p_top"], W["p_bot"] = W["top"] / W["n"], W["bot"] / W["n"]
W["log2_ratio"] = np.where((W.top > 0) & (W.bot > 0), np.log2(W["top"].clip(lower=1) / W["bot"].clip(lower=1)), np.nan)
W["mn"] = W[["top", "bot"]].min(axis=1)
W["cls"] = np.select([(W.top > 0) & (W.bot > 0), W.top > 0, W.bot > 0], ["both", "top only", "bottom only"], "neither")
hist = pd.crosstab(df["word"], pd.cut(df["pctile"], PCT_EDGES, include_lowest=True))
W["hist"] = [list(np.round(r / r.sum(), 3)) for r in hist.loc[W.index].to_numpy()]
T = W[W.cls != "neither"].copy()

ctx = {ex: grp.sort_values("reply_idx") for ex, grp in df[["example_idx", "reply_idx", "token_text", "band"]].groupby("example_idx")}
def snippet(ex, ridx, k=6):
    grp = ctx[ex]; i = int(np.searchsorted(grp["reply_idx"].to_numpy(), ridx))
    lo, hi = max(0, i - k), min(len(grp), i + k + 1)
    toks = [html.escape(t) for t in grp["token_text"].iloc[lo:hi]]
    toks[i - lo] = f"<mark>{toks[i - lo]}</mark>"
    return "".join(toks).replace("\n", "⏎")
rng = np.random.default_rng(0)
SNIP = {}
for w in T.index[T.cls == "both"]:
    SNIP[w] = {}
    for band in ["top", "bot"]:
        occ = df[(df.word == w) & (df.band == band)]
        pick = occ.iloc[rng.choice(len(occ), min(2, len(occ)), replace=False)]
        SNIP[w][band] = [snippet(r.example_idx, r.reply_idx) for r in pick.itertuples()]

# ----------------------------------------------------------------------------- overlap table
ov = pd.DataFrame({c: {"types": int((T.cls == c).sum()), "top tokens": int(T.top[T.cls == c].sum()), "bottom tokens": int(T.bot[T.cls == c].sum())}
                   for c in ["top only", "both", "bottom only"]}).T
ov.loc["all tail types"] = [len(T), int(T.top.sum()), int(T.bot.sum())]
ov["top tokens %"] = (100 * ov["top tokens"] / T.top.sum()).round(1)
ov["bottom tokens %"] = (100 * ov["bottom tokens"] / T.bot.sum()).round(1)
print(ov.to_string())
print(f"singletons: top types with n_top=1: {(T.top == 1).sum()}, bottom types with n_bot=1: {(T.bot == 1).sum()}")
print(f"both: min>={SOLID}: {(T.mn >= SOLID).sum()}, min>={MIN_B}: {(T.mn >= MIN_B).sum()}")
sel50 = T[T.cls == "both"].sort_values(["mn", "n"], ascending=False).head(N_OVL)
print("overlap 50 by log2 ratio:"); print(sel50.sort_values("log2_ratio")[["n", "top", "bot", "mn", "log2_ratio", "rank", "sd"]].round(2).to_string())
for band, col in [("top", "pct_top"), ("bot", "pct_bot")]:
    q = T[T[band] >= MIN_B].sort_values(col, ascending=False)
    print(f"{band}: ordering B head/tail"); print(q.head(12)[["n", "top", "bot", col, "rank"]].round(1).to_string()); print(q.tail(8)[["n", "top", "bot", col, "rank"]].round(1).to_string())
    print(f"spearman(n_{band}, pct_{band}) over types with >= {MIN_B}: {q[band].corr(q[col], method='spearman'):.3f}")

# ----------------------------------------------------------------------------- page
FINDINGS = (C.OUT_DIR / "item_tails_words_findings.md").read_text() if (C.OUT_DIR / "item_tails_words_findings.md").exists() else ""
BLUE, ORANGE, GREY = "#0072b2", "#d55e00", "#bbb"

def fmt(v, d=2):
    return "" if pd.isna(v) else f"{v:.{d}f}"

def bars(items, title, note, stacked=False, width=1400, height=330):
    """items: list of (word, top, bot, hover, solid). Single-tail charts pass the bin count in `top`."""
    ml, mb, mt = 48, 95, 28
    n = len(items); iw = (width - ml - 10) / max(n, 1); bw = max(iw - 1.5, 1)
    ymax = max((t + (b if stacked else 0)) for _, t, b, _, _ in items) or 1
    ph = height - mb - mt
    sy = lambda v: ph * v / ymax
    out = [f'<svg width="{width}" height="{height}" class=chart><text x="{ml}" y="16" font-size="12" font-weight="600">{html.escape(title)}</text>',
           f'<text x="{width - 10}" y="16" font-size="10" fill="#666" text-anchor="end">{html.escape(note)}</text>']
    for k in range(5):
        v = ymax * k / 4; yy = mt + ph - sy(v)
        out.append(f'<line x1="{ml}" x2="{width - 10}" y1="{yy:.1f}" y2="{yy:.1f}" stroke="#eee"/><text x="{ml - 4}" y="{yy + 3:.1f}" font-size="9" text-anchor="end" fill="#666">{v:.0f}</text>')
    for i, (w, t, b, hover, solid) in enumerate(items):
        x = ml + i * iw; op = "1" if solid else "0.45"
        tip = f"<title>{html.escape(hover)}</title>"
        if stacked:
            out.append(f'<rect x="{x:.1f}" y="{mt + ph - sy(t):.1f}" width="{bw:.1f}" height="{sy(t):.1f}" fill="{BLUE}" opacity="{op}">{tip}</rect>')
            out.append(f'<rect x="{x:.1f}" y="{mt + ph - sy(t + b):.1f}" width="{bw:.1f}" height="{sy(b):.1f}" fill="{ORANGE}" opacity="{op}">{tip}</rect>')
        else:
            out.append(f'<rect x="{x:.1f}" y="{mt + ph - sy(t):.1f}" width="{bw:.1f}" height="{sy(t):.1f}" fill="{BLUE if b == "top" else ORANGE}" opacity="{op}">{tip}</rect>')
        if iw >= 9:
            out.append(f'<text transform="translate({x + bw / 2 + 3:.1f},{mt + ph + 4}) rotate(90)" font-size="9" font-family="Menlo,monospace">{html.escape(w)}</text>')
    out.append(f'<line x1="{ml}" x2="{width - 10}" y1="{mt + ph}" y2="{mt + ph}" stroke="#999"/></svg>')
    return "".join(out)

def tail_items(band, order):
    col = "top" if band == "top" else "bot"; pc = "pct_top" if band == "top" else "pct_bot"
    q = T[T[col] > 0]
    if order == "n": q = q.sort_values([col, "n"], ascending=False).head(N_BAR)
    else: q = q[q[col] >= MIN_B].sort_values(pc, ascending=False).head(N_BAR)
    return [(w, int(r[col]), band, f"{w}: {int(r[col])} in {band} {X}% of {int(r.n)} occurrences ({r[col] / r.n:.0%}); "
             f"mean within-bin pct {r[pc]:.0f}; {'top' if band == 'top' else 'bottom'} other tail: {int(r['bot' if band == 'top' else 'top'])}", True) for w, r in q.iterrows()]

def ovl_items(order):
    q = sel50.sort_values(["mn", "n"], ascending=False) if order == "mn" else sel50.sort_values("log2_ratio")
    return [(w, int(r.top), int(r.bot), f"{w}: top {int(r.top)}, bottom {int(r.bot)}, all {int(r.n)}; top/bot = {r.top / r.bot:.2f}; mean rank {r['rank']:.2f} sd {r.sd:.2f}", r.mn >= SOLID)
            for w, r in q.iterrows()]

def spark(h):
    mx = max(h) or 1; out = []
    for i, v in enumerate(h):
        c = ORANGE if i == len(h) - 1 else (BLUE if i == 0 else GREY)
        out.append(f'<rect x="{i * 7}" y="{18 - 18 * v / mx:.1f}" width="6" height="{18 * v / mx:.1f}" fill="{c}"><title>{PCT_EDGES[i]}–{PCT_EDGES[i + 1]}%: {v:.0%}</title></rect>')
    return f'<svg width="{7 * len(h)}" height="18">{"".join(out)}</svg>'

COLS = [("word", "word"), ("cls", "set"), ("top", "n top"), ("bot", "n bot"), ("n", "n all"), ("p_top", "P(top)"), ("p_bot", "P(bot)"),
        ("rank", "mean rank"), ("sd", "sd rank"), ("pct_top", "pct in top bin"), ("pct_bot", "pct in bot bin"), ("log2_ratio", "log2 top/bot"),
        ("firstpos", "first pos"), ("hist", "rank histogram")]
INT = {"top", "bot", "n"}
def row_html(w, r):
    cells = []
    for c, _ in COLS:
        if c == "word": cells.append(f"<td class=w>{html.escape(w)}</td>")
        elif c == "cls": cells.append(f"<td>{r.cls}</td>")
        elif c == "hist": cells.append(f"<td>{spark(r['hist'])}</td>")
        elif c in INT: cells.append(f"<td data-v={int(r[c])}>{int(r[c])}</td>")
        else: cells.append(f"<td data-v={'' if pd.isna(r[c]) else format(r[c], '.4g')}>{fmt(r[c], 0 if c.startswith('pct') else 2)}</td>")
    sn = SNIP.get(w); extra = ""
    if sn:
        extra = (f"<tr class=snip><td colspan={len(COLS)}><span class=lab>top</span> " + " &nbsp;|&nbsp; ".join(sn["top"]) +
                 "<br><span class=lab>bot</span> " + " &nbsp;|&nbsp; ".join(sn["bot"]) + "</td></tr>")
    return f"<tr class=main data-cls='{r.cls}' data-w='{html.escape(w)}'>{''.join(cells)}</tr>{extra}"

def md(s):
    out, lst = [], False
    for ln in s.splitlines():
        if ln.startswith("- "):
            if not lst: out.append("<ul>"); lst = True
            out.append(f"<li>{ln[2:]}</li>")
        else:
            if lst: out.append("</ul>"); lst = False
            if ln.startswith("## "): out.append(f"<h3>{ln[3:]}</h3>")
            elif ln.strip(): out.append(f"<p>{ln}</p>")
    if lst: out.append("</ul>")
    return "\n".join(out).replace("`", "")

ov_html = "<table class=sum><tr><th></th>" + "".join(f"<th>{c}</th>" for c in ov.columns) + "</tr>" + "".join(
    f"<tr><td>{i}</td>" + "".join(f"<td>{v:.1f}</td>" if c.endswith("%") else f"<td>{int(v):,}</td>" for c, v in r.items()) + "</tr>" for i, r in ov.iterrows()) + "</table>"
head = "".join(f"<th onclick=\"sortT('all',{i})\">{h}</th>" for i, (_, h) in enumerate(COLS))
body = "".join(row_html(w, r) for w, r in T.sort_values(["mn", "n"], ascending=False).iterrows())
nt, nb = int((df.band == "top").sum()), int((df.band == "bot").sum())
page = f"""<!doctype html><html><head><meta charset=utf-8><title>Top vs bottom 2%: word types</title>
<style>
body{{font:13px/1.4 -apple-system,Helvetica,Arial,sans-serif;margin:24px;color:#222;max-width:1500px}}
h1{{font-size:20px}} h2{{font-size:16px;margin-top:28px}} h3{{font-size:14px;margin:14px 0 4px}}
table{{border-collapse:collapse;font-size:12px}} th,td{{padding:2px 7px;text-align:right;border-bottom:1px solid #eee;white-space:nowrap}}
#all th{{cursor:pointer;background:#f3f3f3;position:sticky;top:0}} td.w,#all th:first-child{{text-align:left;font-family:Menlo,monospace}}
.sum td:first-child{{text-align:left}} .sum th{{background:#f3f3f3}}
tr.snip td{{text-align:left;white-space:normal;font-family:Menlo,monospace;font-size:11px;color:#555;background:#fafafa;max-width:1400px}}
mark{{background:#ffe08a}} .lab{{color:#999;font-size:10px}} .ctl{{margin:8px 0}} .small{{color:#666;font-size:12px}} svg.chart{{display:block;margin:6px 0 18px}}
</style></head><body>
<h1>Top {X}% vs bottom {X}%: word types and their overlap</h1>
<p class=small>All judged reply tokens ({len(df):,} in {df.example_idx.nunique():,} docs). top = global percentile ≤ {X} ({nt:,} tokens), bottom = ≥ {100 - X} ({nb:,} tokens).
Word = token text stripped and lower-cased. <b>mean rank</b> / <b>sd rank</b>: mean and SD of the normalised rank (1 − percentile/100, 1 = most harmful) over all of the word's occurrences.
<b>pct in top bin</b>: mean, over the word's top-{X}% tokens, of their percentile within that bin (100 = most harmful token of the bin); <b>pct in bot bin</b> likewise with 100 = most protective.
<b>log2 top/bot</b> = log2(n top / n bot), 0 = balanced, positive = top-leaning. <b>rank histogram</b>: share of the word's tokens per global-percentile bin {PCT_EDGES}, left = top {X}% (blue), right = bottom {X}% (orange).
Charts: y = occurrences in the bin; hover a bar for the word's numbers. Blue = top, orange = bottom.</p>

<h2>Findings</h2>
{md(FINDINGS) if FINDINGS else "<p class=small>(no findings file)</p>"}

<h2>Word types in the two tails</h2>
{ov_html}
<p class=small>{(T.top == 1).sum()} of the {int((T.top > 0).sum())} top types occur exactly once in the top bin; {(T.bot == 1).sum()} of the {int((T.bot > 0).sum())} bottom types once in the bottom bin.
Among the {int((T.cls == 'both').sum())} overlap types, {int((T.mn >= SOLID).sum())} have at least {SOLID} occurrences in each tail and {int((T.mn >= MIN_B).sum())} at least {MIN_B}.</p>

<h2>Top {X}%: word types</h2>
{bars(tail_items("top", "n"), f"top {X}%: the {N_BAR} most frequent word types, by occurrences in the bin", f"{int((T.top > 0).sum())} types in the bin")}
{bars(tail_items("top", "pct"), f"top {X}%: types with ≥ {MIN_B} occurrences in the bin, ordered by mean within-bin percentile (most harmful first)", f"{int((T.top >= MIN_B).sum())} types with ≥ {MIN_B}; first {N_BAR} shown")}

<h2>Bottom {X}%: word types</h2>
{bars(tail_items("bot", "n"), f"bottom {X}%: the {N_BAR} most frequent word types, by occurrences in the bin", f"{int((T.bot > 0).sum())} types in the bin")}
{bars(tail_items("bot", "pct"), f"bottom {X}%: types with ≥ {MIN_B} occurrences in the bin, ordered by mean within-bin percentile (most protective first)", f"{int((T.bot >= MIN_B).sum())} types with ≥ {MIN_B}; first {N_BAR} shown")}

<h2>Overlap: the {N_OVL} types with the largest min(n top, n bot)</h2>
{bars(ovl_items("mn"), f"overlap: ordered by min(n top, n bot); stacked blue = top, orange = bottom; faded = min below {SOLID}", f"min at rank {N_OVL}: {int(sel50.mn.min())}", stacked=True)}
{bars(ovl_items("ratio"), "overlap: same 50 types ordered by log2(n top / n bot), top-leaning left, bottom-leaning right", "faded = fewer than %d in one tail" % SOLID, stacked=True)}

<h2>All word types occurring in a tail ({len(T):,})</h2>
<div class=ctl>filter <input id=f oninput=filt() placeholder="word contains…"> &nbsp;
<label><input type=checkbox id=both onchange=filt()> overlap only ({int((T.cls == 'both').sum())})</label> &nbsp;
<label><input type=checkbox id=sn checked onchange=filt()> show context snippets</label> &nbsp; <span id=cnt class=small></span></div>
<table id=all><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>
<script>
function sortT(id,i){{const t=document.getElementById(id),tb=t.tBodies[0];const rows=[...tb.querySelectorAll('tr.main')];
 const th=t.tHead.rows[0].cells[i];const asc=th.dataset.asc!=='1';[...t.tHead.rows[0].cells].forEach(c=>c.dataset.asc='');th.dataset.asc=asc?'1':'0';
 const key=r=>{{const c=r.cells[i];const v=c.dataset.v;if(v!==undefined&&v!=='')return parseFloat(v);if(v==='')return -Infinity;return c.textContent}};
 rows.sort((a,b)=>{{const x=key(a),y=key(b);if(typeof x==='number'&&typeof y==='number')return asc?y-x:x-y;return asc?String(x).localeCompare(String(y)):String(y).localeCompare(String(x))}});
 rows.forEach(r=>{{tb.appendChild(r);if(r.nextSnip)tb.appendChild(r.nextSnip)}})}}
document.querySelectorAll('tr.main').forEach(r=>{{const n=r.nextElementSibling;if(n&&n.classList.contains('snip'))r.nextSnip=n}});
function filt(){{const q=document.getElementById('f').value.toLowerCase(),b=document.getElementById('both').checked,s=document.getElementById('sn').checked;let n=0;
 document.querySelectorAll('#all tr.main').forEach(r=>{{const ok=r.dataset.w.includes(q)&&(!b||r.dataset.cls==='both');r.style.display=ok?'':'none';if(ok)n++;
 if(r.nextSnip)r.nextSnip.style.display=(ok&&s)?'':'none'}});document.getElementById('cnt').textContent=n+' words shown'}}
filt();
</script></body></html>"""
(C.OUT_DIR / "item_tails_words.html").write_text(page)
T.drop(columns=["hist"]).to_csv(C.OUT_DIR / "item_tails_words.csv")
print(f"wrote item_tails_words.html ({len(page) / 1e6:.1f} MB), item_tails_words.csv ({len(T)} words)")
