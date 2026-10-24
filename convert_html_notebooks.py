#!/usr/bin/env python3
"""Convert JupyterLab HTML exports in this directory to notebook files.

This intentionally uses only the Python standard library so it can be rerun in
minimal environments.  It retains Markdown (as HTML, which Jupyter renders),
source code, execution counts, and common saved outputs.
"""

from __future__ import annotations

import base64
import html
import json
import re
from pathlib import Path


CELL_START = re.compile(r'<div class="jp-Cell (jp-MarkdownCell|jp-CodeCell).*?" id="cell-id=([^"]+)">')
PRE = re.compile(r'<pre(?:\s[^>]*)?>(.*?)</pre>', re.DOTALL)
MARKDOWN = re.compile(r'jp-RenderedMarkdown[^>]*>(.*)</div>\s*</div>\s*</div>\s*</div>\s*$', re.DOTALL)
PROMPT = re.compile(r'In\s*(?:&nbsp;|\xa0|\s)*\[(\d+)\]')
TEXT_OUTPUT = re.compile(
    r'<div class="jp-RenderedText jp-OutputArea-output" data-mime-type="([^"]+)"[^>]*>\s*<pre>(.*?)</pre>',
    re.DOTALL,
)
HTML_OUTPUT = re.compile(
    r'<div class="jp-RenderedHTMLCommon jp-OutputArea-output" data-mime-type="text/html"[^>]*>(.*?)</div>\s*</div>\s*</div>\s*</div>',
    re.DOTALL,
)
IMAGE_OUTPUT = re.compile(r'<img [^>]*src="data:image/(png|jpeg);base64,([^"]+)"[^>]*>', re.DOTALL)


def text_from_html(fragment: str) -> str:
    """Return source inside a syntax-highlighted ``pre`` element."""
    return html.unescape(re.sub(r'<[^>]+>', '', fragment)).replace('\r\n', '\n')


def markdown_source(fragment: str) -> str:
    """Keep rendered Markdown as portable HTML within a Markdown cell."""
    fragment = re.sub(r'<a class="anchor-link"[^>]*>.*?</a>', '', fragment, flags=re.DOTALL)
    return html.unescape(fragment.strip()) + '\n'


def source_lines(source: str) -> list[str]:
    return source.splitlines(keepends=True) or ['']


def convert(path: Path) -> dict:
    document = path.read_text(encoding='utf-8')
    starts = list(CELL_START.finditer(document))
    cells = []
    for index, start in enumerate(starts):
        end = starts[index + 1].start() if index + 1 < len(starts) else document.find('</main>', start.end())
        chunk = document[start.end():end]
        kind, cell_id = start.group(1), start.group(2)
        if kind == 'jp-MarkdownCell':
            rendered = MARKDOWN.search(chunk)
            if not rendered:
                raise ValueError(f'Could not read Markdown cell {cell_id} in {path}')
            cells.append({
                'cell_type': 'markdown',
                'id': cell_id.removeprefix('cell-id='),
                'metadata': {},
                'source': source_lines(markdown_source(rendered.group(1))),
            })
            continue

        pre = PRE.search(chunk)
        if not pre:
            raise ValueError(f'Could not read code cell {cell_id} in {path}')
        prompt = PROMPT.search(chunk)
        execution_count = int(prompt.group(1)) if prompt else None
        outputs = []
        for mime, rendered in TEXT_OUTPUT.findall(chunk):
            mime = 'text/plain' if mime == 'text/plain' else mime
            outputs.append({
                'output_type': 'stream' if mime.endswith('stderr') else 'execute_result',
                **({'name': 'stderr', 'text': source_lines(text_from_html(rendered))} if mime.endswith('stderr') else {
                    'execution_count': execution_count,
                    'data': {mime: text_from_html(rendered)},
                    'metadata': {},
                }),
            })
        for rendered in HTML_OUTPUT.findall(chunk):
            outputs.append({'output_type': 'display_data', 'data': {'text/html': rendered.strip()}, 'metadata': {}})
        for image_type, encoded in IMAGE_OUTPUT.findall(chunk):
            outputs.append({
                'output_type': 'display_data',
                'data': {f'image/{image_type}': encoded},
                'metadata': {},
            })
        cells.append({
            'cell_type': 'code',
            'execution_count': execution_count,
            'id': cell_id.removeprefix('cell-id='),
            'metadata': {},
            'outputs': outputs,
            'source': source_lines(text_from_html(pre.group(1))),
        })

    return {
        'cells': cells,
        'metadata': {
            'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'},
            'language_info': {'name': 'python', 'version': ''},
        },
        'nbformat': 4,
        'nbformat_minor': 5,
    }


def main() -> None:
    for html_path in sorted(Path.cwd().glob('*.html')):
        notebook_path = html_path.with_suffix('.ipynb')
        notebook_path.write_text(json.dumps(convert(html_path), indent=1, ensure_ascii=False) + '\n', encoding='utf-8')
        print(notebook_path.name)


if __name__ == '__main__':
    main()
