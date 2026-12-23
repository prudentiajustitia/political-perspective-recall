"""Report documented manuscript differences without certifying completeness.

The strict check remains check_paper_alignment.py. This reporting command exits
successfully when it can render valid metadata, including explicitly listed
differences. Invalid or unrecognised status metadata raises an error.
"""

import json
import os
from pathlib import Path


def render_report(status):
    """Render current component status with all unresolved details visible."""
    components = status['components']
    if not components:
        raise ValueError('Paper status must contain components')
    for item in components:
        if item['status'] not in {'verified', 'partial', 'missing'}:
            raise ValueError('Unrecognised paper status')
        if item['status'] != 'verified' and not item.get('missing'):
            raise ValueError('Unresolved components must explain the difference')
    unresolved = [item for item in components if item['status'] != 'verified']
    lines = ['# Manuscript alignment report', '',
             f'**{len(unresolved)} documented alignment groups remain unresolved.**', '',
             'This is a status report. Passing software/data checks does not '
             'certify complete manuscript alignment. Run `make paper-check` '
             'for the strict gate.', '']
    for item in unresolved:
        lines += [f"## {item['component']}", '', item['missing'], '']
    if not unresolved:
        lines += ['All documented components are marked verified.', '']
    lines += [f"Manuscript source SHA-256: `{status['paper_source_sha256']}`", '']
    return '\n'.join(lines)


def main():
    root = Path(__file__).resolve().parents[1]
    status = json.loads((root / 'docs/paper_reproduction_status.json').read_text())
    report = render_report(status)
    print(report)
    summary = os.environ.get('GITHUB_STEP_SUMMARY')
    if summary:
        with Path(summary).open('a') as handle:
            handle.write(report)


if __name__ == '__main__':
    main()
