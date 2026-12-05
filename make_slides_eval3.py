"""Build the Evaluation 3 deck (slides/PAA_Eval3_DDSP.pptx) and the screen-recording script (slides/PAA_Eval3_script.md).
Theme and layout are read from the Eval 1 deck (slides/PAA_Eval1_DDSP_v4.pptx), which is only read, never modified; the v5 deck
is not touched. Every number is read from a CSV / log in this folder or from RESULTS.md (generated from them by make_results.py).
The listening result on slide 8 is filled in from demo/blind/trials.csv once answers are written there; otherwise the slide
shows a marked placeholder (red, in square brackets); with --no-listening it says that listening results are not yet collected.
One trial per pair and one listener: the result is reported per pair, without a significance test.
Needs python-pptx.  Run:  python make_slides_eval3.py [--no-listening]"""
import csv, math, os, re, sys
from pptx import Presentation
from pptx.util import Inches, Pt, Emu
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.enum.shapes import MSO_SHAPE

SRC, OUT, NARR = "slides/PAA_Eval1_DDSP_v4.pptx", "slides/PAA_Eval3_DDSP.pptx", os.path.join("slides", "PAA_Eval3_script.md")
DK, TEAL, ORANGE, LIGHT, GREY, TXT = (RGBColor(0x0B, 0x3C, 0x49), RGBColor(0x0E, 0x7C, 0x86), RGBColor(0xE0, 0x7A, 0x1F),
                                      RGBColor(0xF1, 0xF5, 0xF7), RGBColor(0x55, 0x60, 0x6E), RGBColor(0x1F, 0x29, 0x33))
WHITE, PALE_OR, PALE_TE = RGBColor(0xFF, 0xFF, 0xFF), RGBColor(0xFD, 0xEB, 0xD8), RGBColor(0xDD, 0xEF, 0xF0)
MAIN = ("8", "100", "64000")
NO_LISTEN = "--no-listening" in sys.argv
f = float


# ---------------------------------------------------------------- data
def rows(path):
    return list(csv.DictReader(open(path)))


def one(rs, **kv):
    hit = [r for r in rs if all(r[k] == v for k, v in kv.items())]
    assert len(hit) == 1, (kv, len(hit))
    return hit[0]


RES = open("RESULTS.md").read()


def md_table(heading):
    """Rows (dicts) of the first markdown table after the line starting with `heading` in RESULTS.md."""
    seg = RES[RES.index(heading):].splitlines()[1:]
    lines = []
    for l in seg:
        if l.startswith("|"):
            lines.append(l)
        elif lines:
            break
    head = [c.strip() for c in lines[0].strip("|").split("|")]
    return [dict(zip(head, [c.strip() for c in l.strip("|").split("|")])) for l in lines[2:]]


def grab(pattern, text=RES):
    m = re.search(pattern, text)
    assert m, pattern
    return m.group(1)


B8 = dict(B="8", K="100", T="64000")
# Eval 1 baseline and Eval 2 kernel
BASE = rows("baseline_faithful_results.csv")
e1_eager, e1_comp = one(BASE, impl="faithful_eager", **B8), one(BASE, impl="faithful_angular_compile", **B8)
RS = rows("runs_summary.csv")
e2_v1, e2_comp = one(RS, impl="fused", **B8), one(RS, impl="faithful_angular_compile", **B8)
# Eval 3 forward benchmark (median of 3 runs)
V2S = rows("v2_summary.csv")
comp, compg, v1, v2, v2fs = [one(V2S, impl=i, **B8) for i in
                             ("faithful_angular_compile", "faithful_angular_compile_graphs", "v1", "v2", "v2_fastsin")]
spd = f(comp["ms_med"]) / f(v2["ms_med"])
mem = f(comp["peak_extra_MB"]) / f(v2["peak_extra_MB"])
enr = f(comp["mJ_med"]) / f(v2["mJ_med"])
# TF original on the GPU (medians of 3 runs, RESULTS section 23)
TF = [r for r in md_table("## 23.") if r["(B,K,T)"] == "(8,100,64000)"]
tf_fwd = min(TF, key=lambda r: f(r["forward ms"]))
tf_step = min(TF, key=lambda r: f(r["train step ms"]))
# training step (forward + backward), RESULTS 21.2
GR = [r for r in md_table("### 21.2") if r["(B,K,T)"] == "(8,100,64000)"]
g_comp, g_v2 = [next(r for r in GR if r["impl"] == i) for i in ("faithful_angular_compile", "v2")]
# Nsight Compute
NCU = rows("ncu_summary.csv")
inst = lambda r: int(r["executed_instructions"].split()[0].replace(",", ""))
pctv = lambda s: f(s.split()[0])
nc0, nc1, nc3 = [one(NCU, impl="compile", kernel_id=k) for k in ("0", "1", "3")]
ncv2 = next(r for r in NCU if r["impl"] == "v2" and "v2_kernel" in r["kernel"])
issue_v2 = grab(r"v2's kernel: DRAM \d+%, issue slots ([\d.]+)% busy")
# number formats in the real kernel
PK = rows("precision_kernels_results.csv")
pk = {m: one(PK, impl=m + "_kernel", **B8) for m in ("f32", "f64", "i40_u32")}
# tests
t_fwd = open("test_v2_log.txt").read()
t_grd = open("test_grad_v2_log.txt").read()
fwd_v2 = grab(r"\n  v2 +(\d+/\d+) passed", t_fwd)
fwd_fp32 = grab(r"\n  angular fp32 +(\d+/\d+) passed", t_fwd)
grd_v2 = grab(r"\n  v2 +(\d+/\d+) passed", t_grd)
grd_fp32 = grab(r"\n  angular fp32 +(\d+/\d+) passed", t_grd)
tf_match = grab(r"TF fp64 vs port fp64 fed TF's frequency envelope : max_abs=(\S+)")
# error over time
etl = open("error_time_log.txt").read()
et = {k: grab(re.escape(k) + r".*?last 1 s:\s+(\S+) dB", etl) for k in ("faithful_eager", "faithful_angular_compile", "v2 (integer phase)")}
cross = grab(r"first window at or above 0 dB: ([\d.]+) s")
# end-to-end training (RESULTS 24.5 reading, computed by make_results.py from e2e_results.csv)
share = re.search(r"Synthesizer share of the step: v2 ([\d.]+-[\d.]+)%; torch.compile ([\d.]+-[\d.]+)%.*?the eager port ([\d.]+-[\d.]+)%", RES, re.S).groups()
whole = re.search(r"best torch.compile variant: ([\d.]+x-[\d.]+x) faster; vs the eager port \(default\s+path\): ([\d.]+x-[\d.]+x)", RES).groups()
E2E = rows("e2e_results.csv")
BD = {(r["variant"], r["region"]): f(r["gpu_ms_per_step"]) for r in rows("e2e_breakdown.csv")}
dec_pct = 100 * BD[("v2", "decoder")] / BD[("v2", "all_kernels")]
e2e_base = {r["variant"]: r for r in E2E if (r["B"], r["K"], r["secs"], r["sr"]) == ("16", "100", "4.0", "16000")}
mem_equal = grab(r"checked on every config \(all equal: (\w+)\)")
# real recording
DM = {(r["kind"], r["impl"]): r["value"] for r in rows("demo_results.csv") if r["name"] == "violin2"}
# blind set and (optional) listening answers
KEY = {r["trial"]: r for r in rows(os.path.join("demo", "blind", "KEY_do_not_open_before_listening.csv"))}
ANS = {r["trial"]: r["your_answer_X_is_A_or_B"].strip().upper() for r in rows(os.path.join("demo", "blind", "trials.csv"))}
answered = {t: a for t, a in ANS.items() if a in ("A", "B")}
correct = {t: a == KEY[t]["X_is"] for t, a in answered.items()}


x = lambda v, d=1: f"{v:.{d}f}x"
D = dict(spd=x(spd), mem=f"{mem:.0f}x", enr=x(enr), snr_v2=v2["snr_db"], snr_c=comp["snr_db"],
         ms_c=comp["ms_med"], ms_v2=v2["ms_med"], step=x(f(g_comp["step ms"]) / f(g_v2["step ms"])),
         tf_f=x(f(tf_fwd["forward ms"]) / f(v2["ms_med"]), 0), tf_s=x(f(tf_step["train step ms"]) / f(g_v2["step ms"])))


# ---------------------------------------------------------------- deck plumbing
prs = Presentation(SRC)
layout = prs.slides[3].slide_layout
for sp in layout.shapes:
    if sp.has_text_frame and "Evaluation 1" in sp.text_frame.text:
        for p in sp.text_frame.paragraphs:
            for r in p.runs:
                r.text = r.text.replace("Evaluation 1", "Evaluation 3")
sldIdLst = prs.slides._sldIdLst
for sldId in list(sldIdLst):
    prs.part.drop_rel(sldId.rId)
    sldIdLst.remove(sldId)


def text(slide, x0, y0, w, h, paras, size=14, color=TXT, anchor=MSO_ANCHOR.TOP):
    """paras: list of str or (str, dict(bold, color, size, bullet, italic, align, after))."""
    tb = slide.shapes.add_textbox(Inches(x0), Inches(y0), Inches(w), Inches(h))
    tf = tb.text_frame; tf.word_wrap = True; tf.vertical_anchor = anchor
    tf.margin_left = tf.margin_right = Inches(0.05); tf.margin_top = tf.margin_bottom = Inches(0.03)
    for i, item in enumerate(paras):
        s, o = (item, {}) if isinstance(item, str) else item
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.space_after = Pt(o.get("after", 4))
        if o.get("align") == "c": p.alignment = PP_ALIGN.CENTER
        r = p.add_run(); r.text = ("•  " if o.get("bullet") else "") + s
        r.font.size = Pt(o.get("size", size)); r.font.bold = o.get("bold", False); r.font.italic = o.get("italic", False)
        r.font.color.rgb = o.get("color", color)
    return tb


def box(slide, x0, y0, w, h, fill=LIGHT, line=None, shape=MSO_SHAPE.RECTANGLE):
    b = slide.shapes.add_shape(shape, Inches(x0), Inches(y0), Inches(w), Inches(h))
    b.fill.solid(); b.fill.fore_color.rgb = fill; b.shadow.inherit = False
    if line is None: b.line.fill.background()
    else: b.line.color.rgb = line; b.line.width = Pt(1.25)
    if shape == MSO_SHAPE.ROUNDED_RECTANGLE: b.adjustments[0] = 0.08
    return b


def card(slide, x0, y0, w, h, head, lines, size=14, fill=LIGHT):
    box(slide, x0, y0, w, h, fill)
    text(slide, x0 + 0.15, y0 + 0.08, w - 0.3, 0.4, [(head, dict(size=16, bold=True, color=DK))])
    text(slide, x0 + 0.15, y0 + 0.5, w - 0.3, h - 0.55, [(l, dict(bullet=True, after=5)) for l in lines], size=size)


def arrow(slide, x0, y0, w=0.35, h=0.3):
    a = slide.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, Inches(x0), Inches(y0), Inches(w), Inches(h))
    a.fill.solid(); a.fill.fore_color.rgb = TEAL; a.line.fill.background(); a.shadow.inherit = False


def table(slide, x0, y0, w, data, col_w=None, size=12, row_h=0.32, hl_rows=(), first_left=True):
    nr, nc = len(data), len(data[0])
    gt = slide.shapes.add_table(nr, nc, Inches(x0), Inches(y0), Inches(w), Inches(row_h * nr))
    t = gt.table
    tblPr = gt._element.graphic.graphicData.tbl.tblPr
    for a in ("bandRow", "firstRow"): tblPr.set(a, "0")
    if col_w:
        tot = sum(col_w)
        for i, cw in enumerate(col_w): t.columns[i].width = Emu(int(Inches(w) * cw / tot))
    for i in range(nr):
        t.rows[i].height = Inches(row_h)
        for j in range(nc):
            c = t.cell(i, j); c.text = str(data[i][j])
            c.margin_left = c.margin_right = Inches(0.06); c.margin_top = c.margin_bottom = Inches(0.02)
            c.vertical_anchor = MSO_ANCHOR.MIDDLE
            c.fill.solid()
            c.fill.fore_color.rgb = TEAL if i == 0 else (PALE_OR if i in hl_rows else (WHITE if i % 2 else LIGHT))
            for p in c.text_frame.paragraphs:
                p.alignment = PP_ALIGN.LEFT if (j == 0 and first_left) else PP_ALIGN.CENTER
                for r in p.runs:
                    r.font.size = Pt(size); r.font.bold = (i == 0) or (i in hl_rows)
                    r.font.color.rgb = WHITE if i == 0 else TXT
    return gt


def stat(slide, x0, y0, w, big, small, color=TEAL):
    text(slide, x0, y0, w, 0.75, [(big, dict(size=36, bold=True, color=color, align="c"))])
    text(slide, x0, y0 + 0.72, w, 0.5, [(small, dict(size=13, color=GREY, align="c"))])


def picture(slide, path, x0, y0, w=None, h=None):
    return slide.shapes.add_picture(path, Inches(x0), Inches(y0), Inches(w) if w else None, Inches(h) if h else None)


def source(slide, s):
    text(slide, 0.6, 6.68, 12.1, 0.3, [(s, dict(size=10, italic=True, color=GREY))])


NARRATION = []                                            # (slide number, title, text)


def speech(s):
    """Narration as it should be read aloud."""
    s = re.sub(r"(\d)x\b", r"\1 times", s)
    s = re.sub(r"(\d)-(\d)", r"\1 to \2", s)
    s = re.sub(r"(\d+)/(\d+)", r"\1 of \2", s)
    s = re.sub(r"(?<![\w.])-(\d)", r"minus \1", s)
    s = s.replace("2.220e-16", "about two times ten to the minus sixteen")
    return s


def new(n, title_s):
    narration = speech(SCRIPT[n])
    sl = prs.slides.add_slide(layout)
    for ph in list(sl.placeholders): ph._element.getparent().remove(ph._element)
    if title_s:
        text(sl, 0.6, 0.28, 12.2, 0.75, [(title_s, dict(size=28, bold=True, color=DK))])
    text(sl, 12.4, 7.05, 0.6, 0.3, [(str(n), dict(size=10, color=GREY, align="c"))])
    sl.notes_slide.notes_text_frame.text = narration
    NARRATION.append((n, title_s or "Title", narration))
    return sl


PLACEHOLDER = RGBColor(0xC0, 0x39, 0x2B)
if answered:
    n_ans, c_ans = len(answered), sum(correct.values())
    listen_line, listen_col = f"One listener (the author), one trial per pair: X identified in {c_ans} of {n_ans}.", DK
    listen_narr = (f"In the blind test one listener, the author, answered {n_ans} trials and identified X in {c_ans}, as listed per pair. "
                   "With one listener and one trial per pair, this result is an indication, not a statistical test.")
elif NO_LISTEN:
    listen_line, listen_col = "Listening results: not yet collected.", DK
    listen_narr = "Listening results have not been collected yet, so no claim about audibility is made."
else:
    listen_line, listen_col = ("[PLACEHOLDER: listening results. Filled in automatically after demo/blind/trials.csv is answered; "
                               "otherwise rebuild with --no-listening.]"), PLACEHOLDER
    listen_narr = "[PLACEHOLDER: one sentence on the listening results; generated after the blind test, or with --no-listening.]"

w0 = whole[0].replace("x-", " to ").replace("x", " times")
SCRIPT = {
1: ("This presentation describes a fused CUDA kernel for the harmonic synthesizer of DDSP, the Differentiable Digital Signal Processing "
    f"library. On the main test configuration the kernel is {D['spd']} faster than torch.compile, uses {D['mem']} less memory, and is more "
    "accurate than the original implementation, in both the forward and the backward pass. The presentation covers the problem and the "
    "earlier evaluations, related work, the method, the results, and the conclusions."),
2: ("The synthesizer produces each audio sample as a sum of up to one hundred sine waves, one for each harmonic of the pitch. "
    "DDSP computes this with tables of shape batch by time by harmonics. At the main configuration one such table occupies about "
    "two hundred megabytes, while the output occupies two. DDSP also accumulates the phase as a running sum in 32-bit floating point, "
    "so the error grows with the length of the clip. "
    f"Evaluation 1 measured the baseline: DDSP's default path takes {f(e1_eager['ms_median']):.1f} milliseconds with "
    f"{100 * f(e1_eager['rel_l2_err']):.0f} percent error, and torch.compile of the accurate path takes {f(e1_comp['ms_median']):.2f} milliseconds. "
    f"Evaluation 2 introduced a first fused kernel, {x(f(e2_comp['ms_med']) / f(e2_v1['ms_med']))} faster than torch.compile. "
    "The panel then requested a CUDA graph baseline, other number formats, more experiments with a clear narrative, a comparison with "
    "prior work, and a listening comparison. Evaluation 3 addresses each of these requests."),
3: ("Each component of this work exists in prior work. DDSP, by Engel and colleagues at ICLR 2020, defines the synthesizer and offers a "
    "chunked workaround for the phase problem. Savioja, Välimäki and Smith demonstrated sine synthesis on GPUs in 2010, and torchsynth "
    "generates synthesizer audio on GPUs at scale. Integer phase accumulators are standard in direct digital synthesis hardware. "
    "The torchaudio oscillator bank computes the phase in 64-bit floating point. FlashAttention and Mamba use fused kernels that recompute "
    "intermediate values in the backward pass. A targeted literature search did not find the combination presented here: a fused, "
    "differentiable kernel that reproduces DDSP's definition exactly, uses integer phase, has an exact backward pass, and is validated "
    "against the original TensorFlow code. The contribution is therefore a systems contribution: the combination, its exactness, "
    "and its measurement."),
4: ("The method rests on two properties of the signal. First, the phase of harmonic k is k times the phase of the fundamental, so one "
    "phase per sample is sufficient. Second, the pitch changes linearly within a frame, so the phase has a closed form inside each frame. "
    "Only one running total per frame is required, and a small scan kernel computes it. Each GPU thread then computes one audio sample: "
    "it evaluates the phase, advances through the harmonics by integer addition, stops at the Nyquist limit, and accumulates the sum in "
    "a register. The number format was selected by measurement. A 32-bit floating-point setup is fast but too inaccurate. A 64-bit setup "
    "is accurate but slow on this GPU. Integer phase runs at the speed of the 32-bit setup and is more accurate than 64-bit floating point. "
    "Integer addition is exact, and integer overflow removes only whole cycles, which do not change a sine. The backward pass recomputes "
    "the sines from the controls instead of storing a table."),
5: (f"At the main configuration, eight clips of four seconds with one hundred harmonics, v2 takes {v2['ms_med']} milliseconds and "
    f"torch.compile takes {comp['ms_med']}. v2 is {D['spd']} faster, uses {D['mem']} less memory and {D['enr']} less energy, and its error is "
    f"{D['snr_v2']} decibels below the signal, compared with {D['snr_c']} decibels for torch.compile. CUDA graphs do not change this result: "
    f"torch.compile with CUDA graphs takes {compg['ms_med']} milliseconds, because the time is spent on GPU work, not on kernel launches. "
    f"The original TensorFlow implementation with XLA is {D['tf_f']} slower than v2 in the forward pass. For a training step, forward and "
    f"backward, v2 is {D['step']} faster than torch.compile. Nsight Compute shows the cause. torch.compile's kernels transfer the tables at "
    f"{pctv(nc0['dram_throughput_pct']):.0f} and {pctv(nc1['dram_throughput_pct']):.0f} percent of the memory bandwidth, and its sine kernel "
    f"executes {inst(nc3) / 1e6:.0f} million instructions. v2 uses {pctv(ncv2['dram_throughput_pct']):.0f} percent of the memory bandwidth "
    f"and executes {inst(ncv2) / 1e6:.1f} million instructions. v2 is therefore limited by instruction issue, and further speed requires "
    "fewer instructions."),
6: ("[Pointer: indicate the orange, green and blue curves in turn.] The figure shows the error along a forty-second clip. "
    f"DDSP's default 32-bit path, in orange, drifts; after {cross} seconds its error equals the signal level. The accurate path used with "
    f"torch.compile, in green, drifts more slowly and reaches {et['faithful_angular_compile']} decibels at the end. v2, in blue, remains at "
    f"about {et['v2 (integer phase)']} decibels for the whole clip, because integer phase does not accumulate rounding error. "
    f"The test criteria were fixed before the tests were run. In the forward stress test v2 passes {fwd_v2} cases and the 32-bit path "
    f"passes {fwd_fp32}. For gradients v2 passes {grd_v2} cases and the 32-bit path passes {grd_fp32}. The PyTorch port itself matches the "
    f"original TensorFlow code to {tf_match}, the precision limit of 64-bit arithmetic."),
7: ("The synthesizer was then evaluated inside a complete DDSP-style training step. The step contains a decoder network with 4.27 million "
    "parameters, the synthesizer, DDSP's multi-scale spectral loss, the backward pass and the Adam optimizer. Only the synthesizer differs "
    "between the bars. Grey shows the rest of the step; colour shows the time added by the synthesizer. "
    f"With v2 the synthesizer accounts for {share[0]} percent of the step and adds no memory. With torch.compile it accounts for {share[1]} "
    f"percent, and with the plain port for {share[2]} percent; the plain port runs out of memory on the largest configurations. "
    f"The whole step is {w0} faster than the best torch.compile variant. This gain is modest because the decoder's forward pass alone "
    f"takes {dec_pct:.0f} percent of the step. v2 removes the cost of the synthesizer; the remaining time belongs to the model."),
8: (f"The method was also applied to a real violin recording of {DM[('seconds', '')]} seconds, a melody over a drone. The pitch was tracked, "
    "and the amplitudes and harmonic mix were learned by gradient descent through the synthesizer, once with v2 and once with torch.compile. "
    f"Both runs reach the same loss. The synthesizer's forward and backward pass takes {DM[('synth_ms', 'v2')]} milliseconds with v2 and "
    f"{DM[('synth_ms', 'compile')]} milliseconds with torch.compile, and peak memory falls from {f(DM[('peak_MB', 'compile')]):.0f} to "
    f"{f(DM[('peak_MB', 'v2')]):.0f} megabytes. When the learned controls are rendered, v2 is {DM[('render_snr_db', 'v2')]} decibels from "
    f"the 64-bit reference, while DDSP's default path is at {DM[('render_snr_db', 'ddsp_default_fp32')]} decibels, an error equal to the "
    "signal level. A blind ABX listening set was built to test audibility, with loudness matching and a fixed random order. " + listen_narr),
9: ("Three conclusions follow. First, the kernel is the fastest of the measured implementations and is exact: "
    f"{D['spd']} faster than torch.compile in the forward pass and {D['step']} faster in a training step, with results validated against DDSP. "
    "Second, for a periodic quantity such as phase, a fixed-point integer runs at the speed of 32-bit floating point and is more accurate "
    "than 64-bit floating point. Third, in a real training step v2 reduces the synthesizer's cost to a negligible share; the remaining time "
    "belongs to the model, so further gains must come from the model. Future work includes a kernel for DDSP's second component, the "
    "filtered-noise synthesizer; runs on more GPUs, starting with an NVIDIA T4; full DDSP training to convergence with a drop-in PyTorch "
    "module; a formal listening test with more listeners; and a paper, with DAFx 2027 as the target venue. This concludes the presentation."),
}


# ---------------------------------------------------------------- 1. title
sl = new(1, None)
text(sl, 0.6, 1.2, 12.2, 1.4, [("A Fused, Exact CUDA Kernel for the DDSP Harmonic Synthesizer", dict(size=32, bold=True, color=DK))])
text(sl, 0.6, 2.55, 12.0, 0.5, [("Evaluation 3: final results", dict(size=20, color=TEAL))])
stat(sl, 0.6, 3.45, 3.0, D["spd"], "faster than torch.compile")
stat(sl, 3.7, 3.45, 3.0, D["mem"], "less GPU memory")
stat(sl, 6.8, 3.45, 3.0, f"{D['snr_v2']} dB", f"SNR vs fp64 ({D['snr_c']} dB before)")
stat(sl, 9.9, 3.45, 3.0, D["step"], "faster training step")
text(sl, 0.6, 3.15, 12.2, 0.3, [("Main configuration: 8 clips x 4 s at 16 kHz, 100 harmonics, RTX 5070", dict(size=12, italic=True, color=GREY, align="c"))])
text(sl, 0.6, 5.2, 11.8, 1.3, [("Krishna Kartheek (Roll No. 2025701032), solo project", dict(size=16)),
                               ("Programming AI Accelerators, IIIT Hyderabad, 5 December 2026", dict(size=16)),
                               ("github.com/KingofSerengeti/paa-iiit-ddsp-harmonic-synth", dict(size=16, color=ORANGE, bold=True))])

# ---------------------------------------------------------------- 2. recap
sl = new(2, "Recap: problem, Evaluation 1 and Evaluation 2")
box(sl, 0.6, 1.2, 5.6, 3.55, LIGHT)
text(sl, 0.8, 1.3, 5.2, 0.4, [("The operator", dict(size=16, bold=True, color=DK))])
text(sl, 0.8, 1.8, 5.2, 0.6, [("y[t] = sum over k = 1..K of a_k(t) · sin(k · phi(t))", dict(size=17, bold=True, color=TEAL))])
text(sl, 0.8, 2.45, 5.2, 2.2, [
    ("K up to 100 harmonics; controls at 250 frames/s, audio at 16 kHz.", dict(bullet=True, after=8)),
    ("DDSP builds [batch, time, K] tables: 204.8 MB each at the main size, for a 2 MB output.", dict(bullet=True, after=8)),
    ("Phase is a running sum in fp32: the error grows with clip length.", dict(bullet=True, after=8))], size=14)
steps = [("Evaluation 1", f"Baseline measured. DDSP default: {f(e1_eager['ms_median']):.1f} ms, {100 * f(e1_eager['rel_l2_err']):.0f}% error. "
                          f"torch.compile (accurate path): {f(e1_comp['ms_median']):.2f} ms."),
         ("Evaluation 2", f"Fused kernel v1: {x(f(e2_comp['ms_med']) / f(e2_v1['ms_med']))} faster than torch.compile, "
                          f"{f(e2_comp['peak_extra_MB']) / f(e2_v1['peak_extra_MB']):.0f}x less memory."),
         ("Panel feedback", "CUDA-graph baseline; other number formats; more experiments and a story; prior work; a listening test."),
         ("Evaluation 3", "Integer-phase kernel v2, backward pass, validation against TensorFlow DDSP, Nsight Compute, "
                          "end-to-end training, real recording, blind listening set.")]
for i, (h, b) in enumerate(steps):
    y0 = 1.2 + i * 1.36
    box(sl, 6.5, y0, 6.25, 1.22, PALE_TE if i == 3 else LIGHT, shape=MSO_SHAPE.ROUNDED_RECTANGLE)
    text(sl, 6.65, y0 + 0.08, 6.0, 0.35, [(h, dict(size=15, bold=True, color=ORANGE if i == 2 else DK))])
    text(sl, 6.65, y0 + 0.43, 6.0, 0.8, [(b, dict(size=13))])
source(sl, "Sources: baseline_faithful_results.csv (Evaluation 1, (8,100,64000)); runs_summary.csv (Evaluation 2, median of 4 runs).")

# ---------------------------------------------------------------- 3. literature and novelty
sl = new(3, "Related literature and novelty")
table(sl, 0.6, 1.2, 12.15, [
    ["Known work", "What it gives", "What it leaves open"],
    ["DDSP (Engel et al., ICLR 2020)", "Harmonic synthesizer; angular_cumsum option for phase", "[B,T,K] tables; fp32 phase; no fused kernel"],
    ["GPU sine synthesis (Savioja et al., 2010); torchsynth (2021)", "Many oscillators in real time on GPUs", "Not DDSP's definition; no exact gradients"],
    ["Direct digital synthesis (DDS) hardware", "Integer phase accumulators", "Not differentiable; not on GPUs"],
    ["torchaudio oscillator_bank", "Phase cumsum in fp64", "Still a [B,T,K] table; fp64 is slow on GeForce GPUs"],
    ["FlashAttention (2022), Mamba (2023)", "Fused kernels that recompute in the backward pass", "Attention / scans, not oscillators"]],
    col_w=[3.6, 4.2, 4.35], size=13, row_h=0.5)
box(sl, 0.6, 4.4, 12.15, 2.15, PALE_TE, shape=MSO_SHAPE.ROUNDED_RECTANGLE)
text(sl, 0.8, 4.5, 11.8, 0.4, [("This work (not found in a targeted search)", dict(size=16, bold=True, color=DK))])
text(sl, 0.8, 4.95, 11.8, 1.6, [
    ("One fused, differentiable kernel that reproduces DDSP's definition (frames, interpolation, Nyquist rule).", dict(bullet=True, after=5)),
    ("Integer phase: as fast as an fp32 setup, more accurate than fp64; exact backward pass without any [B,T,K] table.", dict(bullet=True, after=5)),
    (f"Validated against the original TensorFlow DDSP (max difference {tf_match}); speed, memory, energy, accuracy and training measured.", dict(bullet=True, after=5))],
    size=14)
source(sl, "Search: targeted, not a systematic review. Contribution type: systems / engineering (combination, exactness, measurements).")

# ---------------------------------------------------------------- 4. method
sl = new(4, "Method: the integer-phase kernel (v2)")
lanes = [("DDSP / torch.compile", ORANGE, PALE_OR, ["Controls\n[B, F, K]", "Upsample to\n[B, T, K] tables\n(205 MB each)",
                                                    "fp32 running sum\nof phase over T", "sin, multiply,\nsum over K", "Audio\n[B, T]"]),
         ("v2 kernel", TEAL, PALE_TE, ["Controls\n[B, F, K]", "Frame scan:\nint64 phase per frame\n(48 fractional bits)",
                                       "1 thread per sample:\nuint32 phase per harmonic,\nskip above Nyquist", "Sum in a\nregister", "Audio\n[B, T]"])]
for li, (name, col, fill, stages) in enumerate(lanes):
    y0 = 1.2 + li * 1.45
    text(sl, 0.6, y0 + 0.35, 1.6, 0.6, [(name, dict(size=14, bold=True, color=col))])
    ws = [1.45, 2.3, 2.4, 1.85, 1.2]
    xx = 2.25
    for si, (s, w) in enumerate(zip(stages, ws)):
        b = box(sl, xx, y0, w, 1.15, fill if si not in (0, 4) else WHITE, line=col, shape=MSO_SHAPE.ROUNDED_RECTANGLE)
        text(sl, xx + 0.05, y0 + 0.05, w - 0.1, 1.05, [(l, dict(size=12, align="c", after=0)) for l in s.split("\n")], anchor=MSO_ANCHOR.MIDDLE)
        xx += w
        if si < 4:
            arrow(sl, xx + 0.04, y0 + 0.42); xx += 0.43
text(sl, 2.25, 4.1, 10.5, 0.3, [("[B,T,K] = batch x samples x harmonics; F = T / 64 frames. In v2 nothing of size [B,T,K] is ever stored.", dict(size=11, italic=True, color=GREY))])
table(sl, 0.6, 4.55, 6.6, [["Number format (kernel, main size)", "kernel ms", "SNR vs fp64"],
                           ["fp32 setup", pk["f32"]["ms_median"], f"{pk['f32']['snr_db']} dB"],
                           ["fp64 setup (v1, Evaluation 2)", pk["f64"]["ms_median"], f"{pk['f64']['snr_db']} dB"],
                           ["integer setup + uint32 phase (v2)", pk["i40_u32"]["ms_median"], f"{pk['i40_u32']['snr_db']} dB"]],
      col_w=[3.6, 1.4, 1.6], size=13, row_h=0.42, hl_rows=(3,))
card(sl, 7.45, 4.55, 5.3, 1.98, "Backward pass", [
    "Recomputes each sine from the controls; no table is stored.",
    "Gradients for pitch, amplitude and harmonic mix; bit-identical between runs."], size=13)
source(sl, "Sources: fused_v2.py, fused_v2_grad.py; precision_kernels_results.csv (kernel only, (8,100,64000), one run). Derivations: study guide sections 2-5.")

# ---------------------------------------------------------------- 5. results: synthesizer
sl = new(5, "Results 1: speed, memory, energy and their cause")
stat(sl, 0.6, 1.15, 3.0, D["spd"], "faster (forward)")
stat(sl, 3.65, 1.15, 3.0, D["mem"], "less extra memory")
stat(sl, 6.7, 1.15, 3.0, D["enr"], "less energy per call")
stat(sl, 9.75, 1.15, 3.0, D["step"], "faster training step")
table(sl, 0.6, 2.75, 7.1, [["Implementation (main size)", "ms", "MB", "mJ", "SNR dB"],
                           ["torch.compile (DDSP angular path)", comp["ms_med"], comp["peak_extra_MB"], f"{f(comp['mJ_med']):.1f}", comp["snr_db"]],
                           ["torch.compile + CUDA graphs", compg["ms_med"], compg["peak_extra_MB"], f"{f(compg['mJ_med']):.1f}", compg["snr_db"]],
                           ["TensorFlow DDSP, best mode (XLA)", tf_fwd["forward ms"], tf_fwd["forward MB"], tf_fwd["forward mJ"], "-"],
                           ["v1 kernel (Evaluation 2)", v1["ms_med"], v1["peak_extra_MB"], f"{f(v1['mJ_med']):.1f}", v1["snr_db"]],
                           ["v2 kernel (integer phase)", v2["ms_med"], v2["peak_extra_MB"], f"{f(v2['mJ_med']):.1f}", v2["snr_db"]]],
      col_w=[3.3, 0.95, 0.85, 0.95, 1.05], size=13, row_h=0.45, hl_rows=(5,))
card(sl, 7.95, 2.75, 4.8, 2.7, "Cause (Nsight Compute)", [
    f"torch.compile: tables streamed at {pctv(nc0['dram_throughput_pct']):.0f}% and {pctv(nc1['dram_throughput_pct']):.0f}% of DRAM bandwidth; "
    f"sine kernel {inst(nc3) / 1e6:.0f}M instructions.",
    f"v2: {pctv(ncv2['dram_throughput_pct']):.0f}% of DRAM bandwidth, {inst(ncv2) / 1e6:.1f}M instructions, issue slots {issue_v2}% busy: instruction-bound.",
    f"CUDA graphs remove launch overhead only: {comp['ms_med']} vs {compg['ms_med']} ms."], size=13)
source(sl, f"Main size (8,100,64000). v2_summary.csv (median of 3 runs); RESULTS.md section 23 (TensorFlow, median of 3); "
           f"section 21.2 (training step {g_comp['step ms']} vs {g_v2['step ms']} ms); ncu_summary.csv.")

# ---------------------------------------------------------------- 6. results: accuracy
sl = new(6, "Results 2: accuracy over time and gradient correctness")
picture(sl, "figures/fig_error_time.png", 0.6, 1.15, w=7.6)
card(sl, 8.45, 1.15, 4.3, 4.1, "Tests (criteria fixed before running)", [
    f"Forward, vs fp64: v2 passes {fwd_v2} stress cases; the fp32 path {fwd_fp32}.",
    f"Gradients, vs fp64 autograd: v2 {grd_v2}; the fp32 path {grd_fp32}.",
    f"Port vs original TensorFlow DDSP (fp64): max difference {tf_match}.",
    f"DDSP default fp32: error equals the signal after {cross} s."], size=14)
source(sl, "error_time_log.txt (1 clip x 40 s, 100 harmonics); test_v2_log.txt; test_grad_v2_log.txt; RESULTS.md section 18 (validate_tf_log.txt).")

# ---------------------------------------------------------------- 7. results: end-to-end training
eb = e2e_base
sl = new(7, "Results 3: end-to-end DDSP training step")
picture(sl, "figures/fig_e2e.png", 0.6, 1.1, w=12.15)
stat(sl, 0.6, 5.2, 3.0, f"{share[0]}%", "synthesizer share with v2")
stat(sl, 3.65, 5.2, 3.0, f"{share[1]}%", "with torch.compile")
stat(sl, 6.7, 5.2, 3.0, whole[0].replace("x-", "-"), "whole step vs best compile")
stat(sl, 9.75, 5.2, 3.0, f"{dec_pct:.0f}%", "of the v2 step is the decoder")
source(sl, f"e2e_results.csv, e2e_breakdown.csv (one run; 14 configurations; v2 step peak memory = step without synthesizer: {mem_equal}). "
           "Gain is bounded by the synthesizer's share.")

# ---------------------------------------------------------------- 8. results: real recording and listening
names = {"A1": "v2-trained vs compile-trained resynthesis", "B1": "fp64 vs DDSP default fp32 render", "B2": "fp64 vs v2 render",
         "C1": "40 s clip, last 6 s: fp64 vs default fp32", "C2": "40 s clip, last 6 s: fp64 vs v2",
         "C3": "40 s clip, first 2 s: fp64 vs default fp32", "P1": "original vs v2 resynthesis (control)"}
by_id = {k["id"]: (t, k) for t, k in KEY.items()}
order = ["B2", "C2", "A1", "B1", "C1", "C3", "P1"]
head = ["Blind ABX pair (violin unless stated)", "SNR between items"] + (["X identified"] if answered else [])
data = [head]
for pid in order:
    t, k = by_id[pid]
    r = [names[pid], f"{k['snr_between_items_db']} dB"]
    if answered: r.append(("yes" if correct[t] else "no") if t in answered else "-")
    data.append(r)
sl = new(8, "Results 4: real recording and blind listening set")
table(sl, 0.6, 1.2, 5.9, [["violin, 11.5 s, 1500 steps", "v2", "torch.compile"],
                          ["final loss", f"{f(DM[('final_loss', 'v2')]):.2f}", f"{f(DM[('final_loss', 'compile')]):.2f}"],
                          ["synth fwd + bwd, ms", DM[("synth_ms", "v2")], DM[("synth_ms", "compile")]],
                          ["peak memory, MB", f"{f(DM[('peak_MB', 'v2')]):.1f}", f"{f(DM[('peak_MB', 'compile')]):.1f}"]],
      col_w=[2.9, 1.4, 1.6], size=13, row_h=0.45)
card(sl, 0.6, 3.25, 5.9, 1.9, "Rendering the learned controls (SNR vs fp64)", [
    f"v2: {DM[('render_snr_db', 'v2')]} dB",
    f"torch.compile path (fp32): {DM[('render_snr_db', 'compile_angular_fp32')]} dB",
    f"DDSP default fp32: {DM[('render_snr_db', 'ddsp_default_fp32')]} dB (error equal to the signal level)"], size=14)
table(sl, 6.75, 1.2, 6.0, data, col_w=([3.7, 1.3, 1.0] if answered else [4.3, 1.7]), size=12, row_h=0.42)
text(sl, 6.75, 4.7, 6.0, 1.8, [(listen_line, dict(size=14, bold=True, color=listen_col, after=6)),
                               ("Loudness-matched (RMS), A/B order and X random with a fixed seed. B2's 106 dB is the 16-bit storage limit of the "
                                "violin renders, not v2's error.", dict(size=12, color=GREY))])
source(sl, "demo_results.csv (music_demo.py, one run); demo/blind/ (make_blind.py); RESULTS.md sections 25-26. Recording: audiosamples/violin_sample_2.wav.")

# ---------------------------------------------------------------- 9. takeaways and future scope
sl = new(9, "Key takeaways and future scope")
tk = [("Accuracy and speed", f"{D['spd']} faster than torch.compile (forward), {D['step']} (training step), {D['snr_v2']} dB vs fp64; "
                            "validated against TensorFlow DDSP."),
      ("Integer phase", "For a periodic quantity, a fixed-point integer runs at fp32 speed and is more accurate than fp64."),
      ("Bounded end-to-end gain", f"The synthesizer drops to {share[0]}% of a training step; the remaining time is the model and the loss.")]
for i, (h, b) in enumerate(tk):
    y0 = 1.2 + i * 1.75
    box(sl, 0.6, y0, 6.6, 1.55, PALE_TE, shape=MSO_SHAPE.ROUNDED_RECTANGLE)
    text(sl, 0.75, y0 + 0.15, 0.6, 0.8, [(str(i + 1), dict(size=30, bold=True, color=TEAL))])
    text(sl, 1.4, y0 + 0.12, 5.7, 0.4, [(h, dict(size=16, bold=True, color=DK))])
    text(sl, 1.4, y0 + 0.52, 5.7, 1.0, [(b, dict(size=14))])
card(sl, 7.45, 1.2, 5.3, 3.3, "Future scope", [
    "Filtered-noise synthesizer kernel (DDSP's second component).",
    "More GPUs: T4 run prepared (colab/), then others.",
    "Full DDSP training to convergence; drop-in PyTorch module.",
    "Formal listening test with more listeners.",
    "Paper: target DAFx 2027."], size=14)
source(sl, "All numbers: RESULTS.md (26 sections), generated from the CSV and log files in the repository.")

prs.save(OUT)
print("wrote", OUT, "with", len(prs.slides), "slides;", "listening answers:", len(answered))

# ---------------------------------------------------------------- narration (video script)
WPM = 140
with open(NARR, "w") as fh:
    fh.write("# Eval 3 screen-recording script (generated by make_slides_eval3.py; numbers from the result files)\n\n")
    fh.write(f"One paragraph per slide, read while the slide is on screen. Estimated at {WPM} words per minute. "
             "Text in [square brackets] is a pointer or placeholder and is not read aloud.\n\n")
    total = 0
    for n, t, s in NARRATION:
        w = len(re.sub(r"\[[^\]]*\]", "", s).split()); sec = 60 * w / WPM; total += sec
        fh.write(f"## Slide {n}: {t}  ({w} words, about {sec:.0f} s)\n\n{s}\n\n")
    fh.write(f"Total: about {total / 60:.1f} minutes.\n")
print("wrote", NARR, f"(about {total / 60:.1f} min)")
