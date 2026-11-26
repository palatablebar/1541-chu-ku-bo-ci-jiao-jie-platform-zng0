from argparse import ArgumentParser
from functools import lru_cache
import json
from pathlib import Path
import re

from flask import Flask, jsonify, render_template, request
from werkzeug.exceptions import BadRequest, RequestEntityTooLarge, UnsupportedMediaType

from .pipeline import DISPLAY, MODULES, execute, open_fixture, preview
from .zone_issue.service import (
    VOUCHER_REGISTRY,
    IssueDesk,
    evaluate_zone_issues,
    query_zone_issue,
)

app = Flask(__name__, static_folder='web/static', template_folder='web/templates')
app.config['MAX_CONTENT_LENGTH'] = 1_500_000
app.json.sort_keys = False


def validate_parameters(capacity, strategy):
    if type(capacity) is not int or not 1 <= capacity <= 60:
        raise ValueError('额度应是 1 到 60 的整数')
    if not isinstance(strategy, str) or strategy not in {'balanced', 'focus'}:
        raise ValueError('策略应是 balanced 或 focus')
    return capacity, strategy


@lru_cache(maxsize=8)
def sample(capacity=12, strategy='balanced'):
    return preview(capacity, strategy)


@app.get('/')
def home():
    return render_template('desk.html', modules=MODULES, display=DISPLAY)


@app.get('/health')
def health():
    return {'status': 'ok', 'service': 'waveclerk'}


@app.get('/api/waveclerk/overview')
def overview():
    return jsonify(sample())


@app.post('/api/waveclerk/run')
def run_case():
    try:
        posted = request.get_json()
        if not isinstance(posted, dict) or posted.keys() - {
                'capacity', 'strategy', 'records', 'as_of', 'key', 'target', 'wave',
                'sign', 'issue', 'temporary_zones', 'zones'}:
            raise ValueError('请求字段无效')
        mode = posted.get('strategy', 'balanced')
        capacity, strategy = validate_parameters(posted.get('capacity', 12), mode)
        if 'records' not in posted:
            if 'as_of' in posted:
                raise ValueError('导入截止日需要同时提交 records')
            return jsonify(sample(capacity, strategy))
        as_of = posted.get('as_of', 96)
        if type(as_of) is not int or not 91 <= as_of <= 3650:
            raise ValueError('截止日须在第 91 日后')
        return jsonify(execute(posted['records'], capacity, strategy, as_of=as_of))
    except (BadRequest, UnsupportedMediaType):
        return jsonify(code='INVALID_JSON', message='请提交 JSON 对象'), 400
    except ValueError as issue:
        return jsonify(code='INVALID_BATCH', message=str(issue)), 422


@app.get('/api/waveclerk/stages/<stage>')
def stage_detail(stage):
    mapping = {slug: index for index, (slug, _) in enumerate(MODULES)}
    if stage not in mapping:
        return jsonify(code='UNKNOWN_STAGE', message='未找到业务环节'), 404
    try:
        raw = request.args.get('capacity', '12')
        if not re.fullmatch(r'[0-9]{1,2}', raw):
            raise ValueError('额度应是 1 到 60 的整数')
        capacity, strategy = validate_parameters(int(raw), request.args.get('strategy', 'balanced'))
    except ValueError as issue:
        return jsonify(code='INVALID_BATCH', message=str(issue)), 422
    result = sample(capacity, strategy)
    return jsonify(run_id=result['run_id'], **result['sections'][mapping[stage]])


def _zone_payload():
    """从 POST JSON 中宽容地取出 records/as_of/key。"""
    posted = request.get_json(silent=True)
    if posted is None:
        posted = {}
    if not isinstance(posted, dict):
        raise ValueError('请求需要是 JSON 对象')
    records = posted.get('records')
    as_of = posted.get('as_of', 96)
    key = posted.get('key') or posted.get('target') or posted.get('wave')
    sign = posted.get('sign', posted.get('issue', True))
    zones = posted.get('temporary_zones') or posted.get('zones')
    if records is not None and not isinstance(records, (list, dict)):
        raise ValueError('records 必须是单据数组或批次对象')
    if isinstance(as_of, bool) or type(as_of) is not int or not 0 <= as_of <= 3650:
        raise ValueError('截止日须为有效整数工日')
    return posted, records, as_of, key, bool(sign), zones


def _preset_zone_view():
    report = sample()
    return report.get('zone_desk', {})


@app.get('/api/waveclerk/zone-issues')
@app.get('/api/waveclerk/zone_issues')
@app.get('/api/waveclerk/zone-desk')
@app.get('/api/waveclerk/zone_desk')
@app.get('/api/waveclerk/borrow')
@app.get('/api/waveclerk/borrow/evaluate')
@app.get('/api/waveclerk/permits')
@app.get('/api/waveclerk/issues')
def zone_issue_collection():
    return jsonify(_preset_zone_view())


@app.post('/api/waveclerk/zone-issues')
@app.post('/api/waveclerk/zone_issues')
@app.post('/api/waveclerk/zone-desk')
@app.post('/api/waveclerk/borrow')
@app.post('/api/waveclerk/borrow/evaluate')
@app.post('/api/waveclerk/issue')
@app.post('/api/waveclerk/sign')
@app.post('/api/waveclerk/permits')
@app.post('/api/waveclerk/issues')
def zone_issue_evaluate():
    try:
        posted, records, as_of, key, sign, zones = _zone_payload()
        if records is None:
            view = _preset_zone_view()
            if key:
                return jsonify(_zone_query(key, view))
            return jsonify(view)
        desk = IssueDesk(as_of=as_of, temporary_zones=zones)
        desk.evaluate(records, as_of=as_of, key=key, sign_eligible=False)
        if sign:
            for item in list(desk.issues):
                if item['status'] == 'ISSUABLE':
                    desk._sign(item)
        view = desk.to_dict()
        if key:
            return jsonify(desk.query(key))
        return jsonify(view)
    except (BadRequest, UnsupportedMediaType):
        return jsonify(code='INVALID_JSON', message='请提交 JSON 对象'), 400
    except ValueError as issue:
        return jsonify(code='INVALID_BATCH', message=str(issue)), 422


def _zone_query(identifier, view=None):
    if identifier in VOUCHER_REGISTRY:
        return VOUCHER_REGISTRY[identifier]
    view = view or _preset_zone_view()  # 同时预热样例凭证登记处
    if identifier in VOUCHER_REGISTRY:
        return VOUCHER_REGISTRY[identifier]
    try:
        global_hit = query_zone_issue(identifier)
        if isinstance(global_hit, dict) and global_hit.get('found', True):
            return global_hit
    except (KeyError, AttributeError):
        pass
    for voucher in view.get('vouchers', []):
        if voucher.get('voucher_id') == identifier:
            return voucher
    current = next((item for item in view.get('issues', []) if item.get('key') == identifier), None)
    certs = [v for v in view.get('vouchers', []) if v.get('key') == identifier]
    if current is None and certs:
        current = certs[-1]
    if current is not None:
        ids = [v.get('voucher_id') for v in certs]
        latest = certs[-1] if certs else None
        return {'key': identifier, 'found': True, 'current': current,
                'status': current.get('status'),
                'issue_state': current.get('issue_state', current.get('state')),
                'state': current.get('state'),
                'valid': None if latest is None else latest.get('valid', True),
                'voucher_state': None if latest is None else latest.get('state'),
                'signed': bool(ids) or current.get('signed', False),
                'voucher_id': ids[-1] if ids else current.get('voucher_id'),
                'estimate': current.get('estimate'),
                'interval': current.get('interval'), 'lower': current.get('lower'),
                'upper': current.get('upper'),
                'buffer_line': current.get('buffer_line'),
                'borrow_basis': current.get('borrow_basis'),
                'neighbor_zones': current.get('neighbor_zones'),
                'reason': current.get('reason'), 'reason_codes': current.get('reason_codes'),
                'vouchers': certs, 'certificates': certs}
    return None


@app.get('/api/waveclerk/zone-issues/<path:identifier>')
@app.get('/api/waveclerk/zone_issues/<path:identifier>')
@app.get('/api/waveclerk/permits/<path:identifier>')
@app.get('/api/waveclerk/vouchers/<path:identifier>')
@app.get('/api/waveclerk/certificates/<path:identifier>')
@app.get('/api/waveclerk/issues/<path:identifier>')
def zone_issue_detail(identifier):
    result = _zone_query(identifier)
    if result is None:
        return jsonify(code='NOT_FOUND', message='未找到该波次或签发凭证'), 404
    return jsonify(result)


@app.errorhandler(RequestEntityTooLarge)
def rejected_size(_issue):
    return jsonify(code='PAYLOAD_TOO_LARGE', message='单据批次超过 1.5 MB'), 413


def main():
    parser = ArgumentParser(description=DISPLAY['title'])
    commands = parser.add_subparsers(dest='command', required=True)
    runner = commands.add_parser('evaluate', help='复算一个班次，并输出处置单与审计证据')
    runner.add_argument('--capacity', type=int, default=12)
    runner.add_argument('--strategy', choices=('balanced', 'focus'), default='balanced')
    runner.add_argument('--input', type=Path)
    runner.add_argument('--output', type=Path)
    server = commands.add_parser('serve', help='打开本地工作台')
    server.add_argument('--port', type=int, default=8000)
    args = parser.parse_args()
    if args.command == 'serve':
        from waitress import serve
        sample()
        serve(app, host='0.0.0.0', port=args.port, threads=4)
        return
    try:
        capacity, strategy = validate_parameters(args.capacity, args.strategy)
        if args.input:
            custom = open_fixture(args.input)
            result = execute(custom['records'], capacity, strategy, as_of=custom.get('as_of', 96))
        else:
            result = sample(capacity, strategy)
    except (ValueError, OSError) as issue:
        parser.error(str(issue))
    output = json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + '\n'
    if args.output:
        args.output.write_text(output, encoding='utf-8')
    else:
        print(output, end='')


if __name__ == '__main__':
    main()
