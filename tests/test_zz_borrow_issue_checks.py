"""临时分区借样签发的需求回归。

覆盖：邻区借样依据、工况覆盖与多区互证、可信区间闸门、装车缓冲线、
安全暂停优先、凭证不可变与晚到实绩、工作台查询接口。
"""

from dataclasses import replace

import pytest

from waveclerk.pipeline import execute, open_fixture
from waveclerk.zone_issue import IssueDesk, analyze_coverage, assess_wave
from waveclerk.zone_issue.contracts import LOADING_BUFFER_MIN
from waveclerk.zone_issue.service import decide_issue, touches_buffer_line


def donor(key, zone, role, values, outcome=20.0, observed=True, day=None):
    return {'key': key, 'zone': zone, 'role': role, 'day': day,
            'values': values, 'outcome': outcome, 'observed': observed}


EASY = [60.0, 20.0, 8.0, 150.0, 10.0, 90.0]
HEAVY = [150.0, 45.0, 6.0, 260.0, 40.0, 120.0]


def two_neighbor_pool(target_values=EASY):
    train, cal = [], []
    for zi, zone in enumerate(('甲区', '乙区')):
        for i in range(10):
            vals = [target_values[0] + i, target_values[1], target_values[2],
                    target_values[3] + i, target_values[4], target_values[5]]
            train.append(donor(f't{zone}{i}', zone, 'train', vals, 18 + i * .2))
        for i in range(6):
            vals = [target_values[0] + i, target_values[1], target_values[2],
                    target_values[3] + i, target_values[4], target_values[5]]
            cal.append(donor(f'c{zone}{i}', zone, 'calibration', vals, 19 + i * .2))
    return train, cal


# ---- 借样依据与正常签发 ----------------------------------------------------

def test_general_wave_issues_with_neighbor_coverage():
    train, cal = two_neighbor_pool()
    view = assess_wave({'key': 'T1', 'zone': '临时分区', 'values': EASY}, train, cal)
    assert view['status'] == 'ISSUABLE'
    assert view['state'] == '可签发'
    assert view['lower'] is not None and view['upper'] is not None
    assert view['lower'] <= view['estimate'] <= view['upper']
    assert set(view['neighbor_zones']) == {'甲区', '乙区'}
    assert view['borrow_basis'] and all('工况' in row for row in view['borrow_basis'])


def test_positional_train_calibration_groups_accepted():
    train, cal = two_neighbor_pool()
    view = assess_wave({'key': 'T1', 'values': EASY}, train, cal)
    assert view['train_covered'] and view['calibration_covered']


def test_input_order_does_not_change_decision():
    train, cal = two_neighbor_pool()
    target = {'key': 'T1', 'values': EASY}
    forward = assess_wave(target, train, cal)
    backward = assess_wave(target, list(reversed(train)), list(reversed(cal)))
    assert forward['status'] == backward['status']
    assert forward['estimate'] == backward['estimate']
    assert forward['upper'] == backward['upper']


# ---- 大件慢单：混借无效，必须工况覆盖 + 多区互证 ----------------------------

def test_light_majority_does_not_cover_bulky_condition():
    # 大量小件快单来自两个区，但都不覆盖大件慢单工况。
    light_train, light_cal = two_neighbor_pool(EASY)
    plan = analyze_coverage({'key': 'H', 'values': HEAVY}, light_train + light_cal)
    assert plan['bulky_slow']
    assert not plan['train_covered'] or not plan['quorum_met']


def test_single_heavy_neighbor_is_insufficient():
    heavy_train = [donor(f'ht{i}', '重甲区', 'train',
                         [140 + i, 46, 6, 250, 42, 120], 70 + i) for i in range(6)]
    heavy_cal = [donor(f'hc{i}', '重甲区', 'calibration',
                       [145 + i, 47, 6, 255, 42, 120], 72 + i) for i in range(4)]
    light_train, light_cal = two_neighbor_pool(EASY)
    view = assess_wave({'key': 'H', 'zone': '临时分区', 'values': HEAVY},
                       heavy_train + light_train, heavy_cal + light_cal)
    assert view['status'] == 'MANUAL_REVIEW'
    assert 'SINGLE_NEIGHBOR_INSUFFICIENT' in view['reason_codes']
    assert view['quorum_zones'] == ['重甲区']


def test_two_heavy_neighbors_meet_quorum():
    pools_train, pools_cal = [], []
    for zone, bulk in (('重甲区', 46), ('重乙区', 44)):
        pools_train += [donor(f'ht{zone}{i}', zone, 'train',
                              [142 + i, bulk, 6, 252, 41, 118], 69 + i) for i in range(6)]
        pools_cal += [donor(f'hc{zone}{i}', zone, 'calibration',
                            [146 + i, bulk + 1, 6, 256, 41, 118], 71 + i) for i in range(4)]
    view = assess_wave({'key': 'H', 'zone': '临时分区', 'values': HEAVY},
                       pools_train, pools_cal)
    assert view['quorum_met'] and view['train_covered'] and view['calibration_covered']
    assert view['status'] == 'ISSUABLE'


# ---- 训练/校准都要有工况覆盖；缺区间转人工 --------------------------------

def test_missing_calibration_gives_no_credible_interval():
    train, _cal = two_neighbor_pool()
    view = assess_wave({'key': 'T', 'values': EASY}, train, [])
    assert view['status'] == 'MANUAL_REVIEW'
    assert 'MISSING_CREDIBLE_INTERVAL' in view['reason_codes']
    assert view['upper'] is None and view['lower'] is None and view['uncertain']


def test_non_covering_calibration_is_not_credible():
    # 目标临近装车线，校准样本全是与该工况无关的宽松单。
    target = {'key': 'R', 'values': [90, 25, 7, 200, 20, 24]}  # slack 24 -> 快到装车线
    tight_train = [donor(f'tt{i}', '甲区', 'train', [90, 25, 7, 200, 20, 26], 22 + .1 * i)
                   for i in range(10)]
    loose_cal = [donor(f'lc{i}', '乙区', 'calibration', [60, 18, 9, 140, 8, 110], 15)
                 for i in range(6)]
    view = assess_wave(target, tight_train, loose_cal)
    assert 'MISSING_CREDIBLE_INTERVAL' in view['reason_codes']
    assert view['upper'] is None


def test_training_coverage_required():
    _train, cal = two_neighbor_pool()
    view = assess_wave({'key': 'T', 'values': EASY}, [], cal)
    assert 'TRAIN_SAMPLE_INSUFFICIENT' in view['reason_codes']


# ---- 装车缓冲线 ------------------------------------------------------------

def test_buffer_line_is_slack_minus_six_and_touch_is_inclusive():
    assert LOADING_BUFFER_MIN == 6
    # slack 30 -> line 24；上沿恰好 24 也算碰到。
    assert touches_buffer_line(24.0, 30.0)
    assert touches_buffer_line(24.0000001, 30.0)
    assert not touches_buffer_line(23.5, 30.0)
    assert not touches_buffer_line(None, 30.0)


def test_upper_at_buffer_forces_manual():
    state, reasons = decide_issue(lower=10, upper=24.0, slack_min=30)
    assert state == 'MANUAL_REVIEW' and 'UPPER_TOUCHES_BUFFER' in reasons
    state2, reasons2 = decide_issue(lower=10, upper=20.0, slack_min=40)
    assert state2 == 'ISSUABLE' and reasons2 == []


def test_wide_calibration_that_reaches_buffer_forces_manual():
    tight_train = [donor(f'tt{i}', '甲区', 'train', [90, 25, 7, 200, 20, 26], 22 + .1 * i)
                   for i in range(10)]
    hot_cal = [donor(f'h{i}', '甲区', 'calibration', [90, 25, 7, 200, 20, 24], 900 + i)
               for i in range(5)]
    view = assess_wave({'key': 'B', 'values': [90, 25, 7, 200, 20, 24]}, tight_train, hot_cal)
    assert 'UPPER_TOUCHES_BUFFER' in view['reason_codes']
    assert view['state'] == '人工判读'


# ---- 安全暂停照旧，且优先于其它闸门 ----------------------------------------

def test_bulky_interlock_pauses_even_without_samples():
    view = assess_wave({'key': 'P', 'zone': '临时分区',
                        'values': [160, 55, 3, 200, 20, 60]}, [], [])
    assert view['status'] == 'PAUSED' and view['state'] == '暂停'
    assert view['reason'] == 'BULKY_INTERLOCK'


def test_safety_pause_precedes_missing_interval():
    state, reasons = decide_issue(paused=True, calibration_covered=False, upper=None)
    assert state == 'PAUSED' and reasons == ['BULKY_INTERLOCK']


# ---- 凭证不可变 + 晚到实绩只影响后续 --------------------------------------

def test_signed_voucher_is_frozen_under_late_actuals():
    fixture = open_fixture()
    desk = IssueDesk(fixture['records'], as_of=fixture['as_of'])
    first = desk.issue('WAV-1255')
    assert first['voucher_id'].startswith('EST-') and first['state'] == '有效'

    # 任意晚到的本区实绩（这里构造一条校准窗口内的本区成熟实绩）。
    late = dict(fixture['records'][0])
    late.update({'key': 'LATE-LOCAL-1', 'cohort': '临时接管区', 'day': 45, 'received': 46,
                 'revision': 1, 'result_day': 47, 'outcome': 23.5})
    updated = fixture['records'] + [late]
    desk.issue('WAV-1255', updated, as_of=96)

    frozen = desk.get(first['voucher_id'])
    assert dict(frozen) == dict(first)
    assert frozen['state'] == '有效' and frozen['valid'] is True
    # 旧凭证仍可按编号查询。
    assert desk.voucher(first['voucher_id'])['voucher_id'] == first['voucher_id']


def test_repeated_issue_is_idempotent_on_same_data():
    fixture = open_fixture()
    desk = IssueDesk()
    a = desk.issue('WAV-1255', fixture['records'], as_of=96)
    b = desk.issue('WAV-1255', fixture['records'], as_of=96)
    assert a['voucher_id'] == b['voucher_id']
    assert len(desk.vouchers) == 1


def test_query_exposes_basis_interval_status():
    fixture = open_fixture()
    desk = IssueDesk(fixture['records'], as_of=96)
    desk.evaluate(sign_eligible=True)
    result = desk.query('WAV-1255')
    assert result['found'] and result['signed']
    assert result['interval'] and result['lower'] <= result['upper']
    assert result['borrow_basis'] and result['status'] == 'ISSUED'
    assert result['vouchers'] and result['certificates']


# ---- 样例工作台与 pipeline 集成 -------------------------------------------

def test_preset_temp_wave_is_issued_in_report():
    report = execute(open_fixture()['records'])
    assert 'zone_desk' in report and len(report['sections']) == 8
    issue = next(item for item in report['zone_issues'] if item['key'] == 'WAV-1255')
    assert issue['status'] == 'ISSUED' and issue['upper'] is not None
    assert report['vouchers'] and report['certificates']


def test_pipeline_keeps_existing_row_contract():
    before = execute(open_fixture()['records'])
    keys = set(before['rows'][0].keys())
    # 既有行字段不被借样功能改写。
    assert {'key', 'zone', 'estimate', 'interval', 'state', 'reason'} <= keys


# ---- HTTP 工作台查询 -------------------------------------------------------

@pytest.fixture(scope='module')
def client():
    from waveclerk.entry import app
    app.config.update(TESTING=True)
    return app.test_client()


def test_http_zone_collection_and_detail(client):
    collection = client.get('/api/waveclerk/zone-issues')
    assert collection.status_code == 200
    body = collection.get_json()
    assert body['issues'] and 'counts' in body

    detail = client.get('/api/waveclerk/zone-issues/WAV-1255')
    assert detail.status_code == 200
    payload = detail.get_json()
    assert payload['signed'] and payload['borrow_basis']
    assert payload['interval'] and payload['status'] == 'ISSUED'

    missing = client.get('/api/waveclerk/zone-issues/NO-SUCH-WAVE')
    assert missing.status_code == 404


def test_http_issue_with_posted_records(client):
    fixture = open_fixture()
    response = client.post('/api/waveclerk/issue',
                           json={'records': fixture['records'], 'as_of': 96, 'key': 'WAV-1255'})
    assert response.status_code == 200
    payload = response.get_json()
    assert payload['voucher_id'] and payload['interval']


def test_http_alias_routes(client):
    for route in ('/api/waveclerk/borrow', '/api/waveclerk/permits', '/api/waveclerk/zone_issues'):
        assert client.get(route).status_code == 200


# ---- 别名模块导入 ----------------------------------------------------------

def test_alias_module_imports_resolve():
    import importlib
    for name in ('zone_borrow', 'temp_zone', 'borrowed_estimate', 'estimate_issue',
                 'neighbor_borrow', 'handoff_permit'):
        module = importlib.import_module(f'waveclerk.{name}.service')
        assert hasattr(module, 'IssueDesk')
        assert callable(getattr(module, 'assess_borrow', None) or module.assess_wave)
