"""Serve the classroom demonstration on the loopback interface."""

import argparse
import webbrowser
from html import escape
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from string import Template
from urllib.parse import parse_qs, urlsplit

from bayes import fit, infer
from data import load_dataset
from experiment import evaluate

WEB = Path(__file__).resolve().parent / "web"
COPD = "E_123"
OPTIONS = (("", "未知"), ("0", "否"), ("1", "是"))


def evidence_controls(features, evidence):
    controls = []
    for code, name in features.items():
        value = str(evidence.get(code, ""))
        options = "".join(
            f'<option value="{key}"{" selected" if key == value else ""}>{text}</option>'
            for key, text in OPTIONS
        )
        style = ' class="missing"' if value == "" else ""
        controls.append(
            f'<label><span>{escape(name)}</span><select name="{code}"{style}>{options}</select></label>'
        )
    return "".join(controls)


def probability_text(prob):
    if 0 < prob < 0.0001:
        return "&lt;0.01%"
    if 0.9999 < prob < 1:
        return "&gt;99.99%"
    return f"{prob:.2%}"


def posterior_bars(posterior, labels, prior):
    return "".join(
        f'<div class="prob-row"><span>{escape(labels[code])}</span><strong>{probability_text(prob)}</strong>'
        f'<div class="track"><b style="width:{prob:.9%}"></b>'
        f'<i style="left:{prior[code,]:.9%}"></i></div></div>'
        for code, prob in posterior.items()
    )


def trace_details(steps, features, labels):
    details = []
    for step in steps:
        rows = step["input_rows"]
        remaining = step["output_rows"]
        name = escape(features[step["feature"]])
        values = " · ".join(f"{escape(labels[code])} {p:.1f}" for code, p in step["values"].items())
        expanded = " open" if len(steps) == 1 else ""
        details.append(
            f'<details{expanded}><summary>消去 {name}（{step["feature"]}） · {rows} 行 → {remaining} 行'
            f'</summary><p>对 0 和 1 求和后，各疾病的因子值为 {values}。</p></details>'
        )
    return "".join(details)


def matrix_table(matrix, labels):
    header = "".join(f"<th scope=col>{escape(name)}</th>" for name in labels.values())
    rows = []
    for i, (name, counts) in enumerate(zip(labels.values(), matrix)):
        cells = "".join(
            f'<td class="hit">{count}</td>' if i == j else f"<td>{count}</td>"
            for j, count in enumerate(counts)
        )
        rows.append(f'<tr><th scope="row">{escape(name)}</th>{cells}</tr>')
    return f"<table aria-label='完整证据混淆矩阵'><tr><th>实际类别 ↓</th>{header}</tr>{''.join(rows)}</table>"


class Lab:
    def __init__(self):
        self.train, self.test, self.features, self.labels = load_dataset()
        self.network = fit(self.train, self.features, self.labels)
        self.full = evaluate(self.network, self.test, self.labels)
        self.masked = evaluate(self.network, self.test, self.labels, (COPD,))
        self.template = Template((WEB / "index.html").read_text(encoding="utf-8"))

    def render(self, params):
        def first(key, default=""):
            return params.get(key, [default])[0]

        index = int(first("case", "156"))
        if not 0 <= index < len(self.test):
            raise ValueError(f"测试集行号必须在 0 与 {len(self.test) - 1} 之间。")
        case = self.test[index]
        action = first("action")
        if action:
            values = {code: first(code) for code in self.features}
            if any(value not in ("", "0", "1") for value in values.values()):
                raise ValueError("证据可取未知、0 或 1。")
            evidence = {code: int(value) for code, value in values.items() if value != ""}
        else:
            evidence = case["evidence"].copy()
        if action == "hide":
            evidence.pop(COPD, None)
        elif action == "clear":
            evidence.clear()

        result = infer(self.network, evidence)
        steps = result["eliminated"]
        posterior = result["posterior"]
        prior = self.network[0].weights
        note = "编辑后" if evidence != case["evidence"] else "原始证据"
        metrics = "".join(
            f'<div><strong>{item["accuracy"]:.1%}</strong><span>{title}</span>'
            f'<small>{item["correct"]:,} / {item["total"]:,} 分类正确</small></div>'
            for title, item in (("完整证据", self.full), ("所有病例隐藏 COPD 史", self.masked))
        )
        return self.template.substitute(
            train_count=f"{len(self.train):,}", test_count=f"{len(self.test):,}",
            max_case=len(self.test) - 1, case_index=index,
            case_meta=f'{case["id"]} · {case["age"]} 岁 · {case["sex"]} · {note}',
            observed=len(evidence), controls=evidence_controls(self.features, evidence),
            prior=f"{next(iter(prior.values())):.0%}",
            posterior=posterior_bars(posterior, self.labels, prior),
            prediction=self.labels[next(iter(posterior))], gold=self.labels[case["label"]],
            hidden=len(steps), trace=trace_details(steps, self.features, self.labels),
            trace_text=(f'按疾病分别求和。证据联合概率 P(e) = {result["z"]:.5g}。' if steps else
                        f'16 项证据均已观测。证据联合概率 P(e) = {result["z"]:.5g}。'),
            metrics=metrics, matrix=matrix_table(self.full["matrix"], self.labels),
        )


def handler_for(lab):
    stylesheet = (WEB / "style.css").read_bytes()

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            url = urlsplit(self.path)
            if url.path == "/":
                try:
                    body = lab.render(parse_qs(url.query, keep_blank_values=True)).encode()
                except ValueError as error:
                    self.send_error(400, explain=str(error))
                    return
                content_type = "text/html; charset=utf-8"
            elif url.path == "/style.css":
                body, content_type = stylesheet, "text/css; charset=utf-8"
            else:
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    return Handler


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--open", action="store_true", help="启动后打开默认浏览器")
    args = parser.parse_args()
    with ThreadingHTTPServer(("127.0.0.1", args.port), handler_for(Lab())) as server:
        address = f"http://127.0.0.1:{server.server_port}/"
        print(address, flush=True)
        if args.open:
            webbrowser.open(address)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
