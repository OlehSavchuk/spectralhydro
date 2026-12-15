"""Build publication-grade APS Physical Review C two-column PDF (`paper/main.pdf`) from `main.tex`.

Parses `paper/main.tex` and `paper/references.bib`, renders all inline and numbered display LaTeX
equations to Computer Modern TeX vector SVG paths (`mathtext.fontset = 'cm'`) with exact TeX
baseline depth metrics, lays out two-column APS `revtex4-2` typography with full-width figures,
booktabs tables, and numbered DOI-linked references, and compiles `paper/main.pdf` via headless
Chromium (`--print-to-pdf-no-header`).
"""

from __future__ import annotations

import html
import io
import os
from pathlib import Path
import re
import subprocess
import tempfile

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.mathtext import MathTextParser

matplotlib.rcParams["mathtext.fontset"] = "cm"
matplotlib.rcParams["svg.fonttype"] = "path"

ROMAN = ["", "I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X", "XI", "XII"]


def clean_math_expr(expr: str) -> str:
    """Normalize LaTeX math macros for Matplotlib's Computer Modern TeX parser."""
    m = re.sub(r"\\label\{[^}]*\}", "", expr)
    m = m.replace(r"\nonumber", "")
    m = m.replace(r"\tfrac", r"\frac")
    m = m.replace(r"\bm{", r"\boldsymbol{")
    m = m.replace(r"\rm{", r"\mathrm{")
    m = re.sub(r"\{\\rm\s+([^}]*)\}", r"\\mathrm{\1}", m)
    m = re.sub(r"\\rm\s+([A-Za-z0-9]+)", r"\\mathrm{\1}", m)
    m = m.replace(r"\text{--}", "-")
    m = re.sub(r"\\text\{([^}]*)\}", r"\\mathrm{\1}", m)
    m = m.replace(r"\|", r"\Vert ")
    m = re.sub(r"\\le(?![a-zA-Z])", r"\\leq", m)
    m = re.sub(r"\\ge(?![a-zA-Z])", r"\\geq", m)
    m = m.replace(r"\!", "")
    m = m.replace(r"\,", " ")
    m = m.replace(r"\;", " ")
    m = m.replace(r"\left(", "(").replace(r"\right)", ")")
    m = m.replace(r"\left[", "[").replace(r"\right]", "]")
    m = m.replace(r"\left\{", r"\{").replace(r"\right\}", r"\}")
    while r"\mean{" in m:
        idx_m = m.find(r"\mean{")
        inner, end_m = _extract_braced(m, idx_m + len(r"\mean"))
        m = m[:idx_m] + r"\langle " + inner + r" \rangle" + m[end_m:]
    m = m.replace(r"\Bigg[", "[").replace(r"\Bigg]", "]")
    m = m.replace(r"\Bigg\{", r"\{").replace(r"\Bigg\}", r"\}")
    m = m.replace(r"\Big[", "[").replace(r"\Big]", "]")
    m = m.replace(r"\big[", "[").replace(r"\big]", "]")
    m = m.replace(r"\dots", r"\cdots")
    m = m.replace("&", " ")
    return m.strip()


class TeXMathRenderer:
    """Cached Computer Modern TeX-to-SVG renderer with exact baseline depth alignment."""

    def __init__(self) -> None:
        self.parser = MathTextParser("path")
        self.fig = plt.figure(figsize=(1.0, 1.0))
        self.cache: dict[tuple[str, float, bool], str] = {}

    def render(self, raw_expr: str, fontsize: float = 9.6, display: bool = False) -> str:
        expr = clean_math_expr(raw_expr)
        if not expr:
            return ""
        key = (expr, fontsize, display)
        if key in self.cache:
            return self.cache[key]

        prop = FontProperties(size=fontsize)
        tex_str = f"${expr}$"
        w, h, d, _, _ = self.parser.parse(tex_str, dpi=72, prop=prop)
        pad_x = 1.6 if not display else 2.2
        pad_y = 1.1 if not display else 1.8
        W = max(float(w) + 2.0 * pad_x, 3.0)
        H = max(float(h) + 2.0 * pad_y, 3.0)

        self.fig.clear()
        self.fig.set_size_inches(W / 72.0, H / 72.0)
        self.fig.text(pad_x / W, (float(d) + pad_y) / H, tex_str, fontproperties=prop, color="#111111")
        buf = io.StringIO()
        self.fig.savefig(buf, format="svg", transparent=True)
        svg = buf.getvalue()
        svg = svg[svg.find("<svg") :]

        if display:
            style = (
                f"width:{W:.2f}pt; max-width:100%; height:auto; max-height:{H:.2f}pt; "
                "vertical-align:middle; display:inline-block;"
            )
        else:
            style = (
                f"width:{W:.2f}pt; height:{H:.2f}pt; "
                f"vertical-align:-{float(d) + pad_y:.2f}pt; display:inline-block;"
            )
        svg = re.sub(r"<svg\b", f'<svg class="tex-svg" style="{style}"', svg, count=1)
        self.cache[key] = svg
        return svg


def tex_accents_to_unicode(s: str) -> str:
    """Convert common LaTeX accents and punctuation outside math mode to clean Unicode."""
    rep = {
        r'{\"u}': "ü",
        r'\"u': "ü",
        r'{\"o}': "ö",
        r'\"o': "ö",
        r'{\"a}': "ä",
        r'\"a': "ä",
        r"{\'e}": "é",
        r"\'e": "é",
        r"{\'a}": "á",
        r"\'a": "á",
        r"{\ss}": "ß",
        r"\ss": "ß",
        r"\l{}": "ł",
        "---": "—",
        "--": "–",
        "``": "“",
        "''": "”",
        r"\%": "%",
        r"\&": "&",
        r"\ ": " ",
        "~": "\u00a0",
    }
    for k, v in rep.items():
        s = s.replace(k, v)
    return s


def _extract_braced(text: str, start_brace_idx: int) -> tuple[str, int]:
    """Extract balanced `{...}` content starting at `text[start_brace_idx] == '{'`."""
    depth = 0
    i = start_brace_idx
    n = len(text)
    while i < n:
        ch = text[i]
        if ch == "{" and (i == 0 or text[i - 1] != "\\"):
            depth += 1
        elif ch == "}" and (i == 0 or text[i - 1] != "\\"):
            depth -= 1
            if depth == 0:
                return text[start_brace_idx + 1 : i], i + 1
        i += 1
    return text[start_brace_idx + 1 :], n


def parse_bibtex(bib_path: Path) -> dict[str, dict[str, str]]:
    """Parse BibTeX entries from `references.bib` supporting nested braces and quotes."""
    text = bib_path.read_text(encoding="utf-8")
    entries: dict[str, dict[str, str]] = {}
    pos = 0
    while True:
        m = re.search(r"@\w+\s*\{\s*([^,\s]+)\s*,", text[pos:])
        if not m:
            break
        key = m.group(1).strip()
        brace_open = pos + m.start() + m.group(0).find("{")
        body, next_pos = _extract_braced(text, brace_open)
        body_fields = body[body.find(",") + 1 :]
        pos = next_pos

        fields: dict[str, str] = {}
        fpos = 0
        while fpos < len(body_fields):
            fm = re.search(r"(\w+)\s*=\s*", body_fields[fpos:])
            if not fm:
                break
            fname = fm.group(1).lower()
            vstart = fpos + fm.end()
            if vstart >= len(body_fields):
                break
            if body_fields[vstart] == "{":
                fval, vend = _extract_braced(body_fields, vstart)
            elif body_fields[vstart] == '"':
                qend = vstart + 1
                while qend < len(body_fields):
                    if body_fields[qend] == '"' and body_fields[qend - 1] != "\\":
                        break
                    qend += 1
                fval = body_fields[vstart + 1 : qend]
                vend = qend + 1
            else:
                m_bare = re.match(r"[^,\n]+", body_fields[vstart:])
                fval = m_bare.group(0) if m_bare else ""
                vend = vstart + len(fval)
            fields[fname] = " ".join(fval.split())
            fpos = vend
        entries[key] = fields
    return entries


def format_authors_aps(author_str: str, collab: str = "") -> str:
    """Format BibTeX author list in APS Physical Review C style."""
    parts = [a.strip() for a in author_str.split(" and ") if a.strip()]
    has_others = any(p.lower() == "others" for p in parts)
    parts = [p for p in parts if p.lower() != "others"]
    formatted = []
    for p in parts[:6]:
        if "," in p:
            last, first = [x.strip() for x in p.split(",", 1)]
            inits = " ".join((w[0] + ".") for w in first.split() if w)
            formatted.append(f"{inits} {last}".strip())
        else:
            formatted.append(p)
    if len(formatted) > 1 and not (has_others or len(parts) > 6):
        out = ", ".join(formatted[:-1]) + ", and " + formatted[-1]
    elif has_others or len(parts) > 6:
        out = f"{formatted[0]} <i>et al.</i>" if formatted else "<i>et al.</i>"
    else:
        out = formatted[0] if formatted else ""
    out = tex_accents_to_unicode(out).replace("{", "").replace("}", "")
    if collab:
        c_clean = collab.replace("{", "").replace("}", "").replace("Collaboration", "").strip()
        out += f" ({c_clean} Collaboration)"
    return out


def format_citation_ranges(nums: list[int]) -> str:
    """Compress sorted citation indices `[1,2,3,5]` -> `'1–3,5'`."""
    if not nums:
        return ""
    nums = sorted(set(nums))
    ranges = []
    start = prev = nums[0]
    for n in nums[1:]:
        if n == prev + 1:
            prev = n
        else:
            ranges.append(f"{start}–{prev}" if prev - start >= 2 else (f"{start},{prev}" if prev > start else f"{start}"))
            start = prev = n
    ranges.append(f"{start}–{prev}" if prev - start >= 2 else (f"{start},{prev}" if prev > start else f"{start}"))
    return ",".join(ranges)


def build_pdf(tex_filename: str = "main.tex", out_filename: str = "main.pdf") -> Path:
    paper_dir = Path(__file__).resolve().parent
    tex_src = (paper_dir / tex_filename).read_text(encoding="utf-8")
    bib_db = parse_bibtex(paper_dir / "references.bib")
    renderer = TeXMathRenderer()

    # Strip LaTeX comments
    tex_lines = [re.sub(r"(?<!\\)%.*$", "", line) for line in tex_src.splitlines()]
    tex = "\n".join(tex_lines)
    is_supp = r"S\arabic{equation}" in tex or tex_filename.startswith("supp")
    s_pref = "S" if is_supp else ""

    # Extract preamble metadata & optional abstract
    docclass_m = re.search(r"\\documentclass\[([^\]]*)\]", tex)
    is_prl = bool(docclass_m and "prl" in docclass_m.group(1))
    journal_name = "APS Physical Review Letters" if is_prl else "APS Physical Review C"

    title_raw = re.search(r"\\title\{((?:[^{}]|\{[^{}]*\})*)\}", tex, flags=re.S).group(1).strip()
    author_raw = re.search(r"\\author\{([^}]*)\}", tex).group(1).strip()
    email_raw = re.search(r"\\email\{([^}]*)\}", tex).group(1).strip()
    affils_raw = [
        m.group(1).strip() for m in re.finditer(r"\\affiliation\{((?:[^{}]|\{[^{}]*\})*)\}", tex, flags=re.S)
    ]
    abs_m = re.search(r"\\begin\{abstract\}(.*?)\\end\{abstract\}", tex, flags=re.S)
    abs_raw = abs_m.group(1).strip() if abs_m else ""

    mt_idx = tex.find(r"\maketitle")
    body_start = (mt_idx + len(r"\maketitle")) if mt_idx >= 0 else tex.find(r"\section{")
    body = tex[body_start : tex.find(r"\bibliographystyle")]
    # Convert Oleh Savchuk's PRL \paragraph{\bf Heading.} into run-in bold-italic PRL paragraph heading
    body = re.sub(
        r"\\paragraph\{\s*(?:\\bf\s+)?([^{}]*)\}\s*",
        r"\\textbf{\\emph{\1}} ",
        body,
    )
    body = re.sub(
        r"\\begin\{acknowledgments\}\s*(.*?)\s*\\end\{acknowledgments\}",
        lambda m: r"\textbf{\emph{Acknowledgments.}} " + m.group(1).strip(),
        body,
        flags=re.S,
    )
    appendix_pos = body.find(r"\appendix")

    # Pass 1: Collect citation order, section/appendix labels, figure labels, table labels, and equation labels
    cite_order: dict[str, int] = {}
    for cm in re.finditer(r"\\cite\{([^}]*)\}", abs_raw + "\n" + body):
        for k in cm.group(1).split(","):
            kk = k.strip()
            if kk and kk not in cite_order:
                cite_order[kk] = len(cite_order) + 1

    # Also include any \cite{...} inside bibliography notes (e.g. @misc{SuppMat})
    for key in list(cite_order.keys()):
        nt = bib_db.get(key, {}).get("note", "")
        for cm in re.finditer(r"\\cite\{([^}]*)\}", nt):
            for k in cm.group(1).split(","):
                kk = k.strip()
                if kk and kk not in cite_order:
                    cite_order[kk] = len(cite_order) + 1

    label_map: dict[str, str] = {}
    sec_scan = 0
    app_scan = 0
    app_sections: list[tuple[int, str]] = []
    for sm in re.finditer(r"\\section\{", body):
        _, sec_end = _extract_braced(body, sm.end() - 1)
        if appendix_pos >= 0 and sm.start() > appendix_pos:
            app_scan += 1
            sec_id = chr(ord("A") + app_scan - 1)
            app_sections.append((sm.start(), sec_id))
        else:
            sec_scan += 1
            sec_id = f"S{sec_scan}" if is_supp else ROMAN[sec_scan]
        lm_sec = re.match(r"\s*\\label\{([^}]*)\}", body[sec_end:])
        if lm_sec:
            label_map[lm_sec.group(1)] = sec_id

    fig_counter = 0
    for fm in re.finditer(r"\\begin\{figure\*?\}(?:\[[^\]]*\])?(.*?)\\end\{figure\*?\}", body, flags=re.S):
        fig_counter += 1
        lm = re.search(r"\\label\{([^}]*)\}", fm.group(1))
        if lm:
            label_map[lm.group(1)] = f"{s_pref}{fig_counter}"

    tab_counter = 0
    for tm in re.finditer(r"\\begin\{table\*?\}(?:\[[^\]]*\])?(.*?)\\end\{table\*?\}", body, flags=re.S):
        tab_counter += 1
        lm = re.search(r"\\label\{([^}]*)\}", tm.group(1))
        if lm:
            label_map[lm.group(1)] = ROMAN[tab_counter]

    eq_counter = 0
    app_eq_counters: dict[str, int] = {}

    def assign_eq_labels(match_blk: str, env_name: str, app_prefix: str | None) -> list[tuple[str, str | None]]:
        nonlocal eq_counter
        rows_out: list[tuple[str, str | None]] = []

        def _next_eq_str() -> str:
            nonlocal eq_counter
            if app_prefix is not None:
                app_eq_counters[app_prefix] = app_eq_counters.get(app_prefix, 0) + 1
                return f"{app_prefix}{app_eq_counters[app_prefix]}"
            eq_counter += 1
            return f"{s_pref}{eq_counter}"

        if "pmatrix" in match_blk:
            num_str = _next_eq_str()
            lm = re.search(r"\\label\{([^}]*)\}", match_blk)
            if lm:
                label_map[lm.group(1)] = num_str
            rows_out.append((match_blk, num_str))
            return rows_out

        raw_rows = match_blk.split(r"\\") if env_name == "align" else [match_blk]
        for r in raw_rows:
            if not r.strip():
                continue
            has_nonum = r"\nonumber" in r
            num_str = None
            if not has_nonum:
                num_str = _next_eq_str()
            lm = re.search(r"\\label\{([^}]*)\}", r)
            if lm and num_str is not None:
                label_map[lm.group(1)] = num_str
            rows_out.append((r, num_str))
        return rows_out

    # Pre-scan equation labels in exact document order
    eq_blocks_parsed: list[list[tuple[str, str | None]]] = []
    for em in re.finditer(r"\\begin\{(equation|align)\}(.*?)\\end\{\1\}", body, flags=re.S):
        app_pref: str | None = None
        if appendix_pos >= 0 and em.start() > appendix_pos:
            app_pref = "A"
            for sec_pos, sec_let in app_sections:
                if em.start() > sec_pos:
                    app_pref = sec_let
        eq_blocks_parsed.append(assign_eq_labels(em.group(2), em.group(1), app_pref))
    eq_iter = iter(eq_blocks_parsed)

    def render_inline_text(s: str, math_size: float = 9.5) -> str:
        r"""Convert inline LaTeX text + `$math$` + `\cite` + `\ref` to HTML with SVG math."""
        math_tokens: list[str] = []

        def _stash_math(m: re.Match) -> str:
            idx = len(math_tokens)
            math_tokens.append(renderer.render(m.group(1), fontsize=math_size, display=False))
            return f"@@MATH{idx}@@"

        s = re.sub(r"\$([^$]+)\$", _stash_math, s)

        # Escape plain HTML & convert TeX accents FIRST before inserting HTML tags!
        s = tex_accents_to_unicode(s)
        s = html.escape(s, quote=False)

        # Resolve references and citations into clean HTML links
        s = re.sub(
            r"\\eqref\{([^}]*)\}",
            lambda m: f'(<a class="xref" href="#eq-{label_map.get(m.group(1), "?")}">{label_map.get(m.group(1), "?")}</a>)',
            s,
        )
        s = re.sub(
            r"\\ref\{([^}]*)\}",
            lambda m: f'<span class="xref">{label_map.get(m.group(1), "?")}</span>',
            s,
        )

        def _fmt_cite(m: re.Match) -> str:
            keys = [k.strip() for k in m.group(1).split(",") if k.strip()]
            nums = [cite_order[k] for k in keys if k in cite_order]
            rng = format_citation_ranges(nums)
            first = nums[0] if nums else 1
            return f'[<a class="cite" href="#ref-{first}">{rng}</a>]'

        s = re.sub(r"(?:~|\u00a0)?\\cite\{([^}]*)\}", _fmt_cite, s)

        # Inline macros \emph{}, \textbf{}, \texttt{}
        for _ in range(4):
            s = re.sub(r"\\emph\{([^{}]*)\}", r"<i>\1</i>", s)
            s = re.sub(r"\\textbf\{([^{}]*)\}", r"<b>\1</b>", s)
            s = re.sub(r"\\texttt\{([^{}]*)\}", r"<code>\1</code>", s)

        s = s.replace("{", "").replace("}", "")

        for idx, svg_code in enumerate(math_tokens):
            s = s.replace(f"@@MATH{idx}@@", svg_code)
        return s

    def render_pmatrix_eq(raw_blk: str, eq_num: int | None) -> str:
        """Render Van Loan's 2x2 block matrix exponential equation cleanly with CM SVG cells."""
        mats = re.findall(r"\\begin\{pmatrix\}(.*?)\\end\{pmatrix\}", raw_blk, flags=re.S)
        rendered_mats = []
        for mat in mats:
            rows = [r.strip() for r in mat.split(r"\\") if r.strip()]
            tr_html = []
            for r in rows:
                cells = [renderer.render(c.strip(), fontsize=9.6, display=False) for c in r.split("&")]
                tr_html.append("<tr>" + "".join(f"<td>{c}</td>" for c in cells) + "</tr>")
            rendered_mats.append(
                '<span class="pmat-wrap"><span class="pmat-paren">(</span>'
                f'<table class="pmat-table">{"".join(tr_html)}</table>'
                '<span class="pmat-paren">)</span></span>'
            )
        exp_lbl = renderer.render(r"\exp", fontsize=10.2, display=False)
        eq_sign = renderer.render("=", fontsize=10.2, display=False)
        comma = renderer.render(",", fontsize=10.2, display=False)
        num_html = f'<span class="eq-num" id="eq-{eq_num}">({eq_num})</span>' if eq_num else ""
        return (
            f'<div class="eq-row"><div class="eq-expr">{exp_lbl}{rendered_mats[0]} '
            f'{eq_sign} {rendered_mats[1]}{comma}</div>{num_html}</div>'
        )

    # Stash complex blocks (figures, tables, equations, lists) before splitting paragraphs
    blocks: list[str] = []

    def stash_block(html_frag: str) -> str:
        idx = len(blocks)
        blocks.append(html_frag)
        return f"\n\n@@BLOCK{idx}@@\n\n"

    fig_idx = 0

    def _convert_figure(m: re.Match) -> str:
        nonlocal fig_idx
        fig_idx += 1
        env_kind = m.group(1)
        content = m.group(2)
        fig_cls = "fig-wide" if env_kind == "figure*" else "fig-col"
        img_rel = re.search(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]*)\}", content).group(1).strip()
        # Prefer 220-DPI PNG sibling for crisp Chromium print-to-pdf embedding
        img_path = paper_dir / img_rel
        png_alt = img_path.with_suffix(".png")
        if png_alt.exists():
            img_path = png_alt
        cap_idx = content.find(r"\caption{")
        cap_raw = _extract_braced(content, cap_idx + len(r"\caption"))[0].strip() if cap_idx >= 0 else ""
        cap_html = render_inline_text(cap_raw, math_size=8.6)
        return stash_block(
            f'<figure class="{fig_cls}">'
            f'<img src="file://{img_path}" alt="Figure {s_pref}{fig_idx}"/>'
            f'<figcaption><b>FIG. {s_pref}{fig_idx}.</b> {cap_html}</figcaption>'
            f"</figure>"
        )

    body = re.sub(r"\\begin\{(figure\*?)\}(?:\[[^\]]*\])?(.*?)\\end\{\1\}", _convert_figure, body, flags=re.S)

    tab_idx = 0

    def _convert_table(m: re.Match) -> str:
        nonlocal tab_idx
        tab_idx += 1
        content = m.group(1)
        cap_m = re.search(r"\\caption\{((?:[^{}]|\{(?:[^{}]|\{[^{}]*\})*\})*)\}", content, flags=re.S)
        cap_html = render_inline_text(cap_m.group(1).strip(), math_size=8.5) if cap_m else ""
        tab_body = re.search(r"\\begin\{tabular\}\{[^}]*\}(.*?)\\end\{tabular\}", content, flags=re.S).group(1)
        rows_html = []
        is_header = True
        for raw_line in tab_body.split(r"\\"):
            line = raw_line.strip()
            for rule in (r"\toprule", r"\midrule", r"\bottomrule"):
                line = line.replace(rule, "").strip()
            if not line:
                continue
            cols = [render_inline_text(c.strip(), math_size=8.3) for c in line.split("&")]
            tag = "th" if is_header else "td"
            rows_html.append("<tr>" + "".join(f"<{tag}>{c}</{tag}>" for c in cols) + "</tr>")
            is_header = False
        return stash_block(
            f'<div class="aps-table-wrap">'
            f'<div class="aps-table-cap"><b>TABLE {ROMAN[tab_idx]}.</b> {cap_html}</div>'
            f'<table class="aps-table">{"".join(rows_html)}</table>'
            f"</div>"
        )

    body = re.sub(r"\\begin\{table\*?\}(?:\[[^\]]*\])?(.*?)\\end\{table\*?\}", _convert_table, body, flags=re.S)

    def _convert_eq(m: re.Match) -> str:
        parsed_rows = next(eq_iter)
        if len(parsed_rows) == 1 and "pmatrix" in parsed_rows[0][0]:
            return stash_block(render_pmatrix_eq(parsed_rows[0][0], parsed_rows[0][1]))
        out_rows = []
        for row_tex, num in parsed_rows:
            svg = renderer.render(row_tex, fontsize=9.8, display=True)
            num_html = f'<span class="eq-num" id="eq-{num}">({num})</span>' if num else '<span class="eq-num"></span>'
            out_rows.append(f'<div class="eq-row"><div class="eq-expr">{svg}</div>{num_html}</div>')
        return stash_block('<div class="eq-block">' + "".join(out_rows) + "</div>")

    body = re.sub(r"\\begin\{(equation|align)\}(.*?)\\end\{\1\}", _convert_eq, body, flags=re.S)

    def _convert_list(m: re.Match) -> str:
        env = m.group(1)
        tag = "ol" if env == "enumerate" else "ul"
        items = [it.strip() for it in re.split(r"\\item\b", m.group(2)) if it.strip()]
        li_html = "".join(f"<li>{render_inline_text(it)}</li>" for it in items)
        return stash_block(f'<{tag} class="aps-list">{li_html}</{tag}>')

    body = re.sub(r"\\begin\{(enumerate|itemize)\}(.*?)\\end\{\1\}", _convert_list, body, flags=re.S)

    sec_num = 0
    app_sec_num = 0
    subsec_num = 0
    in_appendix = False

    def _convert_sec_arg(arg: str) -> str:
        nonlocal sec_num, app_sec_num, subsec_num
        subsec_num = 0
        t_html = render_inline_text(arg.strip(), math_size=9.8)
        if in_appendix:
            app_sec_num += 1
            app_letter = chr(ord("A") + app_sec_num - 1)
            return stash_block(f'<h2 class="aps-sec">APPENDIX {app_letter}:&ensp;{t_html}</h2>')
        sec_num += 1
        sec_lbl = f"S{sec_num}" if is_supp else ROMAN[sec_num]
        return stash_block(f'<h2 class="aps-sec">{sec_lbl}.&ensp;{t_html}</h2>')

    def _convert_subsec_arg(arg: str) -> str:
        nonlocal subsec_num
        subsec_num += 1
        letter = chr(ord("A") + subsec_num - 1)
        t_html = render_inline_text(arg.strip(), math_size=9.5)
        return stash_block(f'<h3 class="aps-subsec">{letter}.&ensp;{t_html}</h3>')

    def replace_sections_and_subsections(src: str) -> str:
        nonlocal in_appendix
        out_parts = []
        idx = 0
        pat = re.compile(r"\\(appendix)\b|\\(section|subsection)\{")
        while True:
            m = pat.search(src, idx)
            if not m:
                out_parts.append(src[idx:])
                break
            out_parts.append(src[idx : m.start()])
            if m.group(1) == "appendix":
                in_appendix = True
                idx = m.end()
                continue
            kind = m.group(2)
            arg, end_pos = _extract_braced(src, m.end() - 1)
            if kind == "section":
                out_parts.append(_convert_sec_arg(arg))
            else:
                out_parts.append(_convert_subsec_arg(arg))
            idx = end_pos
        return "".join(out_parts)

    body = replace_sections_and_subsections(body)
    # Strip standalone section/appendix \label{...} commands already recorded in label_map
    body = re.sub(r"\\label\{[^}]*\}", "", body)

    # Convert remaining paragraphs
    paras_html = []
    for chunk in re.split(r"\n\s*\n", body):
        c = chunk.strip()
        if not c:
            continue
        bm = re.fullmatch(r"@@BLOCK(\d+)@@", c)
        if bm:
            paras_html.append(blocks[int(bm.group(1))])
        else:
            # Handle chunks where a block token sits adjacent to prose
            subparts = re.split(r"(@@BLOCK\d+@@)", c)
            for sp in subparts:
                sp = sp.strip()
                if not sp:
                    continue
                bm2 = re.fullmatch(r"@@BLOCK(\d+)@@", sp)
                if bm2:
                    paras_html.append(blocks[int(bm2.group(1))])
                else:
                    paras_html.append(f'<p class="aps-p">{render_inline_text(sp)}</p>')

    # Build APS Bibliography in exact citation order
    refs_li = []
    for key, idx in sorted(cite_order.items(), key=lambda kv: kv[1]):
        entry = bib_db.get(key, {})
        if not entry.get("journal") and entry.get("note"):
            note_html = render_inline_text(entry["note"].rstrip("."), math_size=8.2)
            refs_li.append(f'<li id="ref-{idx}"><span class="ref-num">[{idx}]</span> {note_html}.</li>')
            continue
        authors = format_authors_aps(entry.get("author", key), entry.get("collaboration", ""))
        jrn = tex_accents_to_unicode(entry.get("journal", "").replace("{", "").replace("}", ""))
        vol = entry.get("volume", "")
        pages = entry.get("pages", "").replace("--", "–")
        year = entry.get("year", "")
        eprint = entry.get("eprint", "")
        doi = entry.get("doi", "")
        cite_str = f"{authors}, {jrn} <b>{vol}</b>, {pages} ({year})"
        if eprint:
            cite_str += f" [arXiv:{eprint}]"
        if doi:
            cite_str += f', <a class="doi" href="https://doi.org/{doi}">doi:{doi}</a>'
        refs_li.append(f'<li id="ref-{idx}"><span class="ref-num">[{idx}]</span> {cite_str}.</li>')

    title_html = render_inline_text(title_raw, math_size=13.5)
    if len(affils_raw) > 1:
        sup_all = ",".join(str(i + 1) for i in range(len(affils_raw)))
        author_html = f'{tex_accents_to_unicode(author_raw)}<sup class="affil-sup">{sup_all}</sup>'
        affil_html = "".join(
            f'<div class="affil-line"><sup class="affil-sup">{i + 1}</sup>'
            f'{tex_accents_to_unicode(af).replace("{", "").replace("}", "")}</div>'
            for i, af in enumerate(affils_raw)
        )
    else:
        author_html = tex_accents_to_unicode(author_raw)
        affil_html = tex_accents_to_unicode(affils_raw[0] if affils_raw else "").replace("{", "").replace("}", "")
    abs_html = render_inline_text(abs_raw, math_size=9.0)
    abs_block_html = f'<div class="paper-abstract">{abs_html}</div>' if abs_raw else ""
    body_html = "".join(paras_html)
    # Expand any stashed blocks (such as display equations) nested inside list items
    for _ in range(3):
        body_html = re.sub(r"@@BLOCK(\d+)@@", lambda m: blocks[int(m.group(1))], body_html)

    full_html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>{journal_name} Preprint — Oleh Savchuk</title>
<style>
  @page {{
    size: letter;
    margin: 0.56in 0.56in 0.60in 0.56in;
  }}
  * {{
    box-sizing: border-box;
  }}
  body {{
    font-family: "Times New Roman", "Liberation Serif", "Nimbus Roman", Georgia, serif;
    font-size: 9.6pt;
    line-height: 1.34;
    color: #111111;
    margin: 0;
    padding: 0;
    background: #ffffff;
  }}
  .frontmatter {{
    text-align: center;
    margin-bottom: 13pt;
    padding-bottom: 9pt;
    border-bottom: 0.6pt solid #cccccc;
  }}
  .journal-banner {{
    font-size: 8.0pt;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: #555555;
    margin-bottom: 6pt;
  }}
  h1.paper-title {{
    font-size: 13.8pt;
    font-weight: bold;
    line-height: 1.24;
    margin: 0 auto 7pt auto;
    max-width: 6.8in;
  }}
  .paper-author {{
    font-size: 10.5pt;
    margin-bottom: 2pt;
  }}
  .paper-affil {{
    font-size: 8.8pt;
    font-style: italic;
    color: #333333;
    margin-bottom: 3pt;
    line-height: 1.32;
  }}
  .affil-line {{
    margin: 0.5pt 0;
  }}
  sup.affil-sup {{
    font-size: 6.6pt;
    font-style: normal;
    line-height: 0;
    margin-right: 1.2pt;
  }}
  .paper-email {{
    font-size: 8.3pt;
    color: #444444;
    margin-bottom: 8pt;
  }}
  .paper-abstract {{
    text-align: justify;
    hyphens: auto;
    font-size: 8.9pt;
    line-height: 1.32;
    margin: 6pt auto 0 auto;
    max-width: 6.35in;
  }}
  .twocol {{
    column-count: 2;
    column-gap: 0.24in;
    column-fill: balance;
    text-align: justify;
    hyphens: auto;
  }}
  h2.aps-sec {{
    font-size: 9.8pt;
    font-weight: bold;
    text-transform: uppercase;
    letter-spacing: 0.03em;
    text-align: center;
    margin: 12pt 0 5pt 0;
    break-after: avoid;
    page-break-after: avoid;
  }}
  h3.aps-subsec {{
    font-size: 9.5pt;
    font-weight: bold;
    font-style: italic;
    text-align: center;
    margin: 9pt 0 4pt 0;
    break-after: avoid;
    page-break-after: avoid;
  }}
  p.aps-p {{
    margin: 0 0 4.5pt 0;
    text-indent: 1.15em;
  }}
  .twocol > p.aps-p:first-child,
  h2.aps-sec + p.aps-p,
  h3.aps-subsec + p.aps-p {{
    text-indent: 0;
  }}
  ol.aps-list, ul.aps-list {{
    margin: 4pt 0 6pt 0;
    padding-left: 1.45em;
  }}
  .aps-list li {{
    margin-bottom: 3.5pt;
  }}
  code {{
    font-family: "Liberation Mono", "DejaVu Sans Mono", monospace;
    font-size: 8.6pt;
  }}
  .eq-block {{
    margin: 5pt 0;
    break-inside: avoid;
    page-break-inside: avoid;
  }}
  .eq-row {{
    display: flex;
    align-items: center;
    justify-content: space-between;
    margin: 2.5pt 0;
    gap: 4pt;
  }}
  .eq-expr {{
    flex: 1 1 auto;
    text-align: center;
    overflow: hidden;
  }}
  .eq-num {{
    flex: 0 0 auto;
    font-size: 9.2pt;
    min-width: 20pt;
    text-align: right;
  }}
  .pmat-wrap {{
    display: inline-flex;
    align-items: center;
    vertical-align: middle;
    margin: 0 2pt;
  }}
  .pmat-paren {{
    font-size: 26pt;
    font-weight: 300;
    line-height: 0.85;
    transform: scaleY(1.18);
  }}
  .pmat-table {{
    border-collapse: collapse;
    margin: 0 1pt;
  }}
  .pmat-table td {{
    padding: 1.5pt 4pt;
    text-align: center;
  }}
  figure.fig-col {{
    margin: 8pt 0 9pt 0;
    padding: 4pt 0;
    break-inside: avoid;
    page-break-inside: avoid;
    text-align: center;
  }}
  figure.fig-col img {{
    max-width: 98%;
    max-height: 3.55in;
    width: auto;
    height: auto;
    display: block;
    margin: 0 auto 4pt auto;
  }}
  figure.fig-col figcaption {{
    text-align: justify;
    font-size: 8.4pt;
    line-height: 1.28;
    color: #222222;
  }}
  figure.fig-wide {{
    column-span: all;
    margin: 11pt 0 12pt 0;
    padding: 6pt 0;
    border-top: 0.5pt solid #dddddd;
    border-bottom: 0.5pt solid #dddddd;
    break-inside: avoid;
    page-break-inside: avoid;
    text-align: center;
  }}
  figure.fig-wide img {{
    max-width: 100%;
    max-height: 4.35in;
    width: auto;
    height: auto;
    display: block;
    margin: 0 auto 5pt auto;
  }}
  figure.fig-wide figcaption {{
    text-align: justify;
    font-size: 8.4pt;
    line-height: 1.28;
    color: #222222;
  }}
  .aps-table-wrap {{
    margin: 8pt 0;
    break-inside: avoid;
    page-break-inside: avoid;
  }}
  .aps-table-cap {{
    font-size: 8.4pt;
    line-height: 1.26;
    text-align: justify;
    margin-bottom: 4pt;
  }}
  table.aps-table {{
    width: 100%;
    border-collapse: collapse;
    font-size: 7.7pt;
    border-top: 1.1pt solid #111111;
    border-bottom: 1.1pt solid #111111;
  }}
  table.aps-table th {{
    border-bottom: 0.6pt solid #111111;
    padding: 2.5pt 2pt;
    text-align: center;
    font-weight: bold;
  }}
  table.aps-table td {{
    padding: 2pt 2pt;
    text-align: center;
  }}
  table.aps-table td:first-child,
  table.aps-table th:first-child {{
    text-align: left;
  }}
  .refs-rule {{
    width: 1.4in;
    border: none;
    border-top: 0.6pt solid #666666;
    margin: 12pt auto 7pt auto;
  }}
  ul.aps-refs {{
    list-style: none;
    padding: 0;
    margin: 0;
    font-size: 8.2pt;
    line-height: 1.28;
    text-align: left;
  }}
  ul.aps-refs li {{
    margin-bottom: 3.4pt;
    padding-left: 0;
    text-indent: 0;
  }}
  .ref-num {{
    font-weight: normal;
    margin-right: 3pt;
  }}
  a.cite, a.xref, a.doi {{
    color: #1a4b8c;
    text-decoration: none;
  }}
</style>
</head>
<body>
  <div class="frontmatter">
    <div class="journal-banner">{journal_name} Preprint &bull; (3+1)D Relativistic Hydrodynamic Fluctuations</div>
    <h1 class="paper-title">{title_html}</h1>
    <div class="paper-author">{author_html}</div>
    <div class="paper-affil">{affil_html}</div>
    <div class="paper-email">Electronic address: <code>{html.escape(email_raw)}</code></div>
    {abs_block_html}
  </div>
  <div class="twocol">
    {body_html}
    <hr class="refs-rule"/>
    <ul class="aps-refs">
      {"".join(refs_li)}
    </ul>
  </div>
</body>
</html>
"""

    out_pdf = paper_dir / out_filename
    with tempfile.TemporaryDirectory(prefix="spectralhydro_pdf_") as tmpd:
        tmp_path = Path(tmpd)
        html_file = tmp_path / "paper.html"
        html_file.write_text(full_html, encoding="utf-8")
        env = dict(os.environ, HOME=tmpd, XDG_CONFIG_HOME=tmpd, XDG_CACHE_HOME=tmpd)
        cmd = [
            "/usr/bin/chromium",
            "--headless",
            "--disable-gpu",
            "--no-sandbox",
            f"--user-data-dir={tmp_path / 'profile'}",
            "--no-pdf-header-footer",
            "--print-to-pdf-no-header",
            f"--print-to-pdf={out_pdf}",
            f"file://{html_file}",
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, env=env, check=False)
        if res.returncode != 0 or not out_pdf.exists():
            raise RuntimeError(f"Chromium PDF build failed (rc={res.returncode}): {res.stderr}")

    print(f"Built publication PDF: {out_pdf} ({out_pdf.stat().st_size / 1024:.1f} KB)")
    return out_pdf


if __name__ == "__main__":
    build_pdf("main.tex", "main.pdf")
    if (Path(__file__).resolve().parent / "supplemental.tex").exists():
        build_pdf("supplemental.tex", "supplemental.pdf")
