"""Export only aggregate metrics and audit tables, never structures or poses."""
import csv
import hashlib
from html import escape
from pathlib import Path
import shutil
import sys


def main(run,out):
    out.mkdir()
    shutil.copyfile('docs/conformer-34.md',out/'README.md')
    for prefix,folder,files in [('pool','report1',['summary','strata','targets']),
                                ('starts','report36',['summary','strata','targets']),
                                ('cutoffs','cuts1',['summary','trials']),
                                ('stream','replay1',['offsets','trials','joint']),
                                ('allocation','arms1',['trials','joint'])]:
        for name in files:
            shutil.copyfile(run/folder/f'{name}.csv',out/f'{prefix}-{name}.csv')
    for name in ('rings.csv','loss.csv','native.csv'):
        shutil.copyfile(run/name,out/name)
    html = ['''<!doctype html><html lang="ko"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>FerrumDock Q34–37</title><style>body{margin:2rem auto;max-width:1000px;padding:1rem;font:16px/1.6 system-ui;color:#15324a}section{overflow:auto}table{border-collapse:collapse;width:100%;white-space:nowrap}td,th{padding:.4rem;text-align:right;border-bottom:1px solid #ccc}th{background:#173956;color:white}td:first-child{text-align:left}tr:hover{background:#eee}</style>
<h1>컨포머와 포즈 선택 · Q34–37</h1><p>Panel 86개, PB2 36개 표적 × 시드 5개. 각 조건은 4×256 체인을 요청했습니다. 전체 PB2 또는 독립 검증 결과가 아닙니다. 막대는 성공률, 숫자는 성공 횟수입니다. Joint는 같은 1위 포즈가 2 Å 이내이고 PB 검사도 통과한 횟수입니다.</p>''']
    for filename,title in [('starts','시작 컨포머 수와 배분'),('pool','컨포머 4개 · 점수와 중복 제거'),('cutoffs','최종 중복 제거 거리')]:
        html.append(f'<h2>{title}</h2>')
        with (out/f'{filename}-summary.csv').open() as f:
            records = list(csv.DictReader(f))
        for group in ('panel','pb2'):
            cells = {}
            for r in records:
                if r['group']!=group or (filename=='pool' and r['arm']!='multi'):
                    continue
                label = r['arm'] if filename=='starts' else r['policy'] if filename=='pool' else r['arm']+' '+r['policy']
                cells.setdefault(label,{})[r['metric']] = r
            fields = list(next(iter(cells.values())))
            n, = {r['trials'] for row in cells.values() for r in row.values()}
            html.append(f'<h3>{group} · {n}회</h3><section><table><tr><th>정책</th>'+''.join(f'<th>{k}</th>' for k in fields)+'</tr>')
            for label,row in cells.items():
                html.append('<tr><td>'+escape(label)+'</td>')
                for k in fields:
                    count = int(row[k]['hits'])
                    rate = 100*count/int(n)
                    html.append(f'<td style="background:linear-gradient(90deg,#cbeee8 {rate:.2f}%,transparent 0)">{count} ({rate:.1f}%)</td>')
                html.append('</tr>')
            html.append('</table></section>')
    html.append('<p>two1/2/3은 최저 에너지 구조와 각각 다음 1/2/3번째 구조를 두 번씩 사용합니다. ring_two는 고리 형태 차이를 우선하고 adaptive는 회전 가능한 결합이 5개 이하면 ring_two, 그 외는 multi를 사용합니다. 점수 조합 정의는 README를 참고하세요.</p>')
    html.append(''.join(f'<a href="{p.name}">{p.name}</a><br>' for p in sorted(out.iterdir())))
    (out/'report.html').write_text(''.join(html)+'</html>')
    digests = [f'{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.name}\n' for p in sorted(out.iterdir())]
    (out/'SHA256SUMS').write_text(''.join(digests))


if __name__=='__main__':
    main(*map(Path,sys.argv[1:]))
