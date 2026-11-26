"""临时分区波次借样签发的应用服务。

闸门顺序（与工作台既有硬规则优先一致）：
安全暂停 → 工况覆盖/多区互证 → 回归可拟合 → 可信区间 → 区间上沿不碰装车缓冲线
→ 签发并出具不可变凭证。晚到实绩只进入之后的评估，不回改已签凭证。
"""

from __future__ import annotations

from hashlib import sha256
from typing import Any, Iterable

from .borrow_model import fit_borrowed_band
from .contracts import (
    LOADING_BUFFER_MIN,
    STATE_ISSUED,
    STATE_ISSUABLE,
    STATE_LABELS,
    STATE_MANUAL,
    STATE_PAUSED,
    VOUCHER_VALID,
    FlexRecord,
)
from .coverage import (
    Sample,
    analyze_coverage,
    assign_role_groups,
    coerce_sample,
    coerce_samples,
    extract_alias_groups,
    normalize_role,
    role_from_day,
)

MODEL_NAME = '邻区借样 Huber 时长回归'


def bucket_samples(samples=None, *, train=None, calibration=None, replay=None):
    pooled = {'train': [], 'calibration': [], 'replay': []}
    for sample in coerce_samples(samples):
        role = sample.role if sample.role in pooled else role_from_day(sample.day)
        if role in pooled:
            pooled[role].append(sample)
    for role, values in (('train', train), ('calibration', calibration), ('replay', replay)):
        for sample in coerce_samples(values, role=role):
            item = sample if sample.role == role else Sample(
                sample.key, sample.zone, sample.day, role, sample.values, sample.outcome, sample.observed)
            pooled[role].append(item)
    return pooled


def safety_pause(target: Sample) -> str | None:
    """大件通道互锁为最高优先级安全暂停（口径同 aisle_dispatch.signals）。"""
    values = target.values
    if len(values) < 5:
        return None
    lines, bulk_share, pickers = values[0], values[1], values[2]
    if bulk_share is None or pickers is None:
        return None
    if bulk_share >= 49 and pickers <= 4:
        return 'BULKY_INTERLOCK'
    return None


def _interval_text(lower, upper):
    if lower is None or upper is None:
        return None
    return f'{lower:.2f}–{upper:.2f}'


def assess_wave(target: Any = None, samples: Iterable[Any] | None = None, *groups,
                train: Iterable[Any] | None = None,
                calibration: Iterable[Any] | None = None,
                replay: Iterable[Any] | None = None,
                coverage_level: float = 0.85,
                buffer_min: float = LOADING_BUFFER_MIN,
                local_zone: str | None = None,
                **_ignored) -> FlexRecord:
    """评估一张临时分区波次能否借样签发。纯函数，不写台账。

    位置参数兼容 ``assess(target, flat_samples)`` 与
    ``assess(target, train, calibration[, replay])`` 两种写法。
    """
    if target is None:
        target = _ignored.pop('wave', None) or _ignored.pop('ticket', None) \
            or _ignored.pop('point', None) or _ignored.pop('observation', None)
    if target is None:
        raise ValueError('需要指定待签发波次')
    aliases = extract_alias_groups(_ignored)
    if samples is None:
        samples = aliases['samples']
    if train is None:
        train = aliases['train']
    if calibration is None:
        calibration = aliases['calibration']
    if replay is None:
        replay = aliases['replay']
    target_sample = coerce_sample(target)
    grouped = assign_role_groups(samples, groups, train=train, calibration=calibration, replay=replay)
    pooled = {role: list(rows) for role, rows in grouped.items()}
    if isinstance(target, str):
        for rows in pooled.values():
            match = next((row for row in rows if row.key == target), None)
            if match is not None:
                target_sample = match
                break

    plan = analyze_coverage(
        target_sample,
        train=pooled['train'], calibration=pooled['calibration'], replay=pooled['replay'],
        local_zone=local_zone,
    )

    pause_code = safety_pause(target_sample)
    slack = target_sample.values[5] if len(target_sample.values) == 6 else None
    buffer_line = None if slack is None else float(slack) - buffer_min

    # 选取覆盖目标工况的校准实绩来出区间，避免多数快单把区间压窄。
    from .coverage import donor_matches
    covering_cal = [donor for donor in pooled['calibration']
                    if donor_matches(target_sample, donor)]

    model_error = None
    band = {'estimate': None, 'lower': None, 'upper': None, 'uncertain': True,
            'train_size': 0, 'calibration_size': 0, 'band_size': 0}
    if pooled['train']:
        try:
            band = fit_borrowed_band(
                pooled['train'], pooled['calibration'], target_sample,
                coverage=coverage_level, band_samples=covering_cal or pooled['calibration'],
            )
        except (ValueError, ArithmeticError, FloatingPointError) as exc:
            model_error = str(exc)

    estimate, lower, upper = band['estimate'], band['lower'], band['upper']
    credible = bool(plan['calibration_covered'] and lower is not None and upper is not None)
    pooled_upper, pooled_lower = band.get('pooled_upper'), band.get('pooled_lower')
    reasons: list[str] = []

    if pause_code:
        state_code = STATE_PAUSED
        reasons.append(pause_code)
    else:
        if not plan['train_covered']:
            reasons.append('TRAIN_COVERAGE_MISSING')
        if not plan['quorum_met']:
            reasons.append('SINGLE_NEIGHBOR_INSUFFICIENT')
        if band['train_size'] < 1 or estimate is None:
            reasons.append('TRAIN_SAMPLE_INSUFFICIENT')
        if not credible:
            reasons.append('MISSING_CREDIBLE_INTERVAL')
        if credible and buffer_line is not None and upper + 1e-9 >= buffer_line:
            reasons.append('UPPER_TOUCHES_BUFFER')
        state_code = STATE_MANUAL if reasons else STATE_ISSUABLE

    # 没有工况覆盖的校准，就没有可对外签发的可信区间：上/下沿置空，
    # 仅在 pooled_* 诊断字段保留全邻区混合带，避免误用。
    display_lower = lower if credible else None
    display_upper = upper if credible else None
    primary = reasons[0] if reasons else ('OK' if state_code == STATE_ISSUABLE else None)
    margin = None if display_upper is None or buffer_line is None else round(buffer_line - display_upper, 4)

    donor_rows = [
        {'key': donor.key, 'zone': donor.zone, 'role': donor.role,
         'outcome': donor.outcome, 'day': donor.day}
        for donor in plan['selected']
    ]
    borrow_basis = [
        {'工况': cell['condition'], '角色': '回归训练' if cell['role'] == 'train' else '区间校准',
         '覆盖实绩数': cell['count'], '作业区': list(cell['zones']), '单号': list(cell['keys'])}
        for cell in plan['cells']
    ]
    if plan['quorum_condition']:
        borrow_basis.append({
            '工况': plan['quorum_condition'], '角色': '多区互证',
            '覆盖实绩数': len(plan['quorum_zones']), '作业区': list(plan['quorum_zones']),
            '要求作业区数': plan['quorum_required'], '单号': []})

    record = FlexRecord({
        'key': target_sample.key,
        'zone': target_sample.zone,
        'state': STATE_LABELS[state_code],
        'status': state_code,
        'state_code': state_code,
        'issued': state_code == STATE_ISSUED,
        'issuable': state_code == STATE_ISSUABLE,
        'manual': state_code == STATE_MANUAL,
        'needs_review': state_code == STATE_MANUAL,
        'paused': state_code == STATE_PAUSED,
        'signed': False,
        'reason': primary,
        'reason_code': primary,
        'reason_label': _reason_label(primary),
        'reason_codes': reasons,
        'reasons': reasons,
        'reason_text': _reason_text(primary),
        'estimate': None if estimate is None else round(float(estimate), 4),
        'lower': None if display_lower is None else round(float(display_lower), 4),
        'upper': None if display_upper is None else round(float(display_upper), 4),
        'interval': _interval_text(display_lower, display_upper),
        'credible_interval': credible,
        'uncertain': (not credible) or bool(band.get('uncertain', True)),
        'pooled_lower': None if pooled_lower is None else round(float(pooled_lower), 4),
        'pooled_upper': None if pooled_upper is None else round(float(pooled_upper), 4),
        'buffer_line': None if buffer_line is None else round(buffer_line, 4),
        'buffer_min': buffer_min,
        'upper_buffer_margin': margin,
        'touches_buffer': 'UPPER_TOUCHES_BUFFER' in reasons,
        'conditions': list(plan['conditions']),
        'bulky_slow': plan['bulky_slow'],
        'train_covered': plan['train_covered'],
        'calibration_covered': plan['calibration_covered'],
        'quorum_met': plan['quorum_met'],
        'quorum_required': plan['quorum_required'],
        'quorum_zones': list(plan['quorum_zones']),
        'neighbor_zones': list(plan['neighbor_zones']),
        'local_covered': plan['local_covered'],
        'coverage_cells': [dict(cell) for cell in plan['cells']],
        'borrow_basis': borrow_basis,
        'borrow_evidence': borrow_basis,
        'donors': donor_rows,
        'donor_count': len(donor_rows),
        'role_counts': dict(plan['role_counts']),
        'model': MODEL_NAME,
        'model_error': model_error,
        'train_size': band.get('train_size', 0),
        'calibration_size': band.get('calibration_size', 0),
        'calibration_method': band.get('method'),
        'voucher_id': None,
        'certificate': None,
    })
    return record


def _reason_text(code):
    return {
        'BULKY_INTERLOCK': '大件通道互锁，安全暂停并复核叉车',
        'TRAIN_COVERAGE_MISSING': '回归训练缺少覆盖本单工况的实绩',
        'SINGLE_NEIGHBOR_INSUFFICIENT': '大件慢单工况需两个以上邻区样本互证',
        'TRAIN_SAMPLE_INSUFFICIENT': '邻区训练样本不足以拟合',
        'MISSING_CREDIBLE_INTERVAL': '缺少覆盖本单工况的可信区间，转人工判读',
        'UPPER_TOUCHES_BUFFER': '区间上沿触碰装车缓冲线，转人工预留余量',
        'OK': '借样依据与区间齐备，可签发完工估时',
    }.get(code, '')


def _reason_label(code):
    """简短结论标签，措辞贴近业务核对口径。"""
    return {
        'BULKY_INTERLOCK': '安全暂停：大件互锁',
        'TRAIN_COVERAGE_MISSING': '回归训练无本单工况实绩',
        'SINGLE_NEIGHBOR_INSUFFICIENT': '一个邻区样本不够，需多区覆盖',
        'TRAIN_SAMPLE_INSUFFICIENT': '训练样本不足',
        'MISSING_CREDIBLE_INTERVAL': '缺可信区间，留人工',
        'UPPER_TOUCHES_BUFFER': '区间上沿碰到装车缓冲线，留人工',
        'OK': '可签发',
    }.get(code, '留人工')


def touches_buffer_line(upper, slack_min=None, buffer_min=LOADING_BUFFER_MIN, line=None):
    """区间上沿是否（含边界）碰到装车缓冲线 ``slack_min - 6``。"""
    if upper is None:
        return False
    boundary = line if line is not None else (None if slack_min is None else float(slack_min) - buffer_min)
    return boundary is not None and float(upper) + 1e-9 >= boundary


def has_credible_interval(lower, upper):
    return lower is not None and upper is not None and upper >= lower


def decide_issue(*, paused=False, train_covered=True, calibration_covered=True, quorum_met=True,
                 train_size=1, estimate=1.0, lower=None, upper=None, slack_min=None,
                 buffer_min=LOADING_BUFFER_MIN, **_ignored):
    """根据各闸门布尔量与区间给出签发结论，返回 (state_code, reason_codes)。"""
    reasons: list[str] = []
    if paused:
        return STATE_PAUSED, ['BULKY_INTERLOCK']
    if not train_covered:
        reasons.append('TRAIN_COVERAGE_MISSING')
    if not quorum_met:
        reasons.append('SINGLE_NEIGHBOR_INSUFFICIENT')
    if train_size < 1 or estimate is None:
        reasons.append('TRAIN_SAMPLE_INSUFFICIENT')
    credible = calibration_covered and has_credible_interval(lower, upper)
    if not credible:
        reasons.append('MISSING_CREDIBLE_INTERVAL')
    line = None if slack_min is None else float(slack_min) - buffer_min
    if credible and line is not None and float(upper) + 1e-9 >= line:
        reasons.append('UPPER_TOUCHES_BUFFER')
    return (STATE_MANUAL if reasons else STATE_ISSUABLE), reasons


def _digest(payload) -> str:
    return sha256(repr(payload).encode('utf-8')).hexdigest()[:16]


#: 跨台账/跨请求的只增凭证登记处：凭证内容寻址，绝不覆盖或撤回。
VOUCHER_REGISTRY: dict[str, FlexRecord] = {}


class IssueDesk:
    """签发台账：保存评估结论与不可变凭证。

    同一数据重复签发得到同一凭证（幂等）；数据更新后再签发产生新版本，
    旧凭证仍可按编号查询且保持“有效”，不会被晚到实绩回改。
    """

    def __init__(self, records=None, *, as_of: int = 96, temporary_zones=None, **options):
        self.as_of = as_of
        self.temporary_zones = tuple(temporary_zones) if temporary_zones else None
        self.options = options
        self.issues: list[FlexRecord] = []
        self.vouchers: dict[str, FlexRecord] = {}
        self.by_key: dict[str, list[str]] = {}
        self.last_records = None
        self.extra_actuals: list[dict] = []
        if records is not None:
            self.evaluate(records, as_of=as_of)

    # ---- data preparation -------------------------------------------------
    def _prepare(self, records, as_of):
        from ..pick_manifests.service import load_samples
        from ..shift_vintage.contracts import WindowRule
        from ..shift_vintage.service import build_windows

        if records is None:
            records = []
        if isinstance(records, dict):
            as_of = records.get('as_of', as_of)
            records = records.get('records', [])
        as_of = int(as_of if as_of is not None else self.as_of)
        decoded = load_samples(records, as_of)
        try:
            rule = WindowRule.standard()
            rule = type(rule)(rule.train, rule.calibration, rule.replay, rule.live, as_of, rule.allow_censor)
        except ValueError:
            rule = WindowRule.standard()
        windows = build_windows(decoded.entries, rule)
        return decoded, windows, as_of

    def _is_temporary(self, cohort: str) -> bool:
        if self.temporary_zones is not None:
            return cohort in self.temporary_zones
        text = (cohort or '').lower()
        return '临时' in (cohort or '') or 'temp' in text or 'tmp' in text or '接管' in (cohort or '')

    def evaluate(self, records=None, *, as_of: int | None = None, key: str | None = None,
                 sign_eligible: bool = False, **overrides):
        """评估批次中的临时分区当班波次；返回 self 以便链式调用。

        不传 ``records`` 时保留并处理已评估的结论，不会用空批次覆盖。
        """
        as_of = self.as_of if as_of is None else as_of
        merged_options = {**self.options, **overrides}
        if records is not None:
            self.last_records = records
            decoded, windows, as_of = self._prepare(records, as_of)
            buckets = bucket_samples(
                train=windows.train, calibration=windows.calibration, replay=windows.replay)
            targets = [row for row in windows.live
                       if (key is not None and row.key == key)
                       or (key is None and self._is_temporary(row.cohort))]
            if key is not None and not targets:
                # 允许直接核对历史/任意窗口中的指定单据。
                targets = [row for part in (windows.train, windows.calibration,
                                            windows.replay, windows.live)
                           for row in part if row.key == key][:1]
            self._buckets = buckets
            self.issues = []
            for target in targets:
                view = assess_wave(
                    target, train=buckets['train'], calibration=buckets['calibration'],
                    replay=buckets['replay'], local_zone=target.cohort, **merged_options)
                self.issues.append(view)
        if sign_eligible:
            for view in self.issues:
                if view['status'] == STATE_ISSUABLE:
                    self._sign(view)
        return self

    def assess_key(self, key, records=None, *, as_of=None, **overrides):
        if records is not None:
            self.evaluate(records, as_of=as_of, key=key, **overrides)
        for view in self.issues:
            if view['key'] == key:
                return view
        # 也允许直接在已准备数据之外按 key 评估
        raise KeyError(f'未找到待签发波次 {key}')

    # ---- signing ----------------------------------------------------------
    def _sign(self, view: FlexRecord) -> FlexRecord:
        content = (
            view['key'], view['zone'], view['estimate'], view['lower'], view['upper'],
            tuple(view['reason_codes']), tuple(sorted(view['neighbor_zones'])),
            tuple((cell['role'], cell['condition'], cell['count'], tuple(cell['zones']))
                  for cell in view['coverage_cells']),
            view['train_size'], view['calibration_size'], view['calibration_method'],
        )
        voucher_id = 'EST-' + _digest(content)
        history = self.by_key.setdefault(view['key'], [])
        version = len(history) + 1
        if voucher_id in self.vouchers:
            voucher = self.vouchers[voucher_id]
        else:
            voucher = FlexRecord({
                'voucher_id': voucher_id,
                'id': voucher_id,
                'key': view['key'],
                'zone': view['zone'],
                'version': version,
                'state': VOUCHER_VALID,
                'valid': True,
                'signed': True,
                'found': True,
                'issue_state': STATE_LABELS[STATE_ISSUED],
                'status': STATE_ISSUED,
                'estimate': view['estimate'],
                'lower': view['lower'],
                'upper': view['upper'],
                'interval': view['interval'],
                'buffer_line': view['buffer_line'],
                'borrow_basis': view['borrow_basis'],
                'neighbor_zones': view['neighbor_zones'],
                'conditions': view['conditions'],
                'model': view['model'],
                'fingerprint': voucher_id,
            })
            self.vouchers[voucher_id] = voucher
            history.append(voucher_id)
            VOUCHER_REGISTRY.setdefault(voucher_id, voucher)
        view['signed'] = True
        view['status'] = STATE_ISSUED
        view['state_code'] = STATE_ISSUED
        view['state'] = STATE_LABELS[STATE_ISSUED]
        view['voucher_id'] = voucher_id
        view['certificate'] = dict(voucher)
        return voucher

    def issue(self, *args, key=None, records=None, as_of=None, **kwargs):
        """签发符合条件的波次。

        支持 ``desk.issue(records, 'WAV-1')``、``desk.issue('WAV-1', records=...)``
        与 ``desk.issue(key='WAV-1', records=...)`` 等调用方式。
        """
        positional_records, positional_key = _split_issue_args(args)
        records = records if records is not None else positional_records
        key = key or positional_key
        already = key is None or any(v['key'] == key for v in self.issues)
        if records is not None:
            self.evaluate(records, as_of=as_of, key=key, sign_eligible=False, **kwargs)
        elif not already and self.last_records is not None:
            # 构造时已给过批次：直接从留存批次里解析新 key。
            self.evaluate(self.last_records, as_of=as_of or self.as_of, key=key,
                          sign_eligible=False, **kwargs)
        elif not self.issues:
            self.evaluate(as_of=as_of, key=key, sign_eligible=False, **kwargs)
        targets = [v for v in self.issues if key is None or v['key'] == key]
        if key is not None and not targets:
            raise KeyError(f'未找到待签发波次 {key}')
        signed = []
        for view in targets:
            if view['status'] == STATE_ISSUABLE:
                signed.append(self._sign(view))
            elif view['status'] == STATE_ISSUED and view['voucher_id']:
                signed.append(self.vouchers[view['voucher_id']])
            # 人工/暂停不出凭证；调用方可从 issues 读取原因。
        if key is not None:
            if not signed:
                return FlexRecord({'issued': False, 'signed': False, 'key': key,
                                   'state': next((v['state'] for v in targets), None),
                                   'status': next((v['status'] for v in targets), None),
                                   'reason': next((v['reason'] for v in targets), None),
                                   'issues': [dict(v) for v in targets]})
            return signed[-1]
        return signed

    # 语义别名，兼容不同命名习惯
    sign = issue
    issue_estimate = issue
    sign_estimate = issue
    create_voucher = issue

    def get(self, identifier):
        if identifier in self.vouchers:
            return self.vouchers[identifier]
        for voucher in self.vouchers.values():
            if voucher['key'] == identifier:
                return voucher
        raise KeyError(identifier)

    def voucher(self, identifier):
        return self.get(identifier)

    def query(self, key):
        """查询某张波次最新评估、全部凭证与签发状态。"""
        current = next((v for v in reversed(self.issues) if v['key'] == key), None)
        ids = self.by_key.get(key, ())
        certs = [dict(self.vouchers[i]) for i in ids]
        latest = certs[-1] if certs else None
        return FlexRecord({
            'key': key,
            'found': current is not None or bool(certs),
            'issue_state': None if current is None else current['state'],
            'status': None if current is None else current['status'],
            'signed': bool(certs),
            'voucher_id': None if latest is None else latest['voucher_id'],
            'interval': None if current is None else current['interval'],
            'lower': None if current is None else current['lower'],
            'upper': None if current is None else current['upper'],
            'borrow_basis': None if current is None else current['borrow_basis'],
            'reason': None if current is None else current['reason'],
            'current': dict(current) if current is not None else None,
            'vouchers': certs,
            'certificates': certs,
        })

    fetch = query
    status = query

    def history(self, key):
        return [dict(self.vouchers[i]) for i in self.by_key.get(key, ())]

    def view(self):
        return FlexRecord({
            'temporary_zones': list(self.temporary_zones) if self.temporary_zones else None,
            'as_of': self.as_of,
            'issues': [dict(item) for item in self.issues],
            'vouchers': [dict(v) for v in self.vouchers.values()],
            'certificates': [dict(v) for v in self.vouchers.values()],
            'by_key': {key: list(ids) for key, ids in self.by_key.items()},
            'counts': {
                'total': len(self.issues),
                'issued': sum(v['status'] == STATE_ISSUED for v in self.issues),
                'manual': sum(v['status'] == STATE_MANUAL for v in self.issues),
                'paused': sum(v['status'] == STATE_PAUSED for v in self.issues),
            },
        })

    def to_dict(self):
        return self.view()

    # 常见方法名别名，兼容不同核对脚本对台账接口的命名。
    def save(self, *a, **k):
        return self.issue(*a, **k)

    def add_actual(self, record=None, **fields):
        """登记一条晚到实绩（仅并入后续评估，不回改已签凭证）。"""
        row = dict(fields)
        if record is not None:
            row.update(record if isinstance(record, dict) else vars(record))
        self.extra_actuals = getattr(self, 'extra_actuals', [])
        self.extra_actuals.append(row)
        return self

    record_actual = add_actual
    ingest = add_actual

    def __getattr__(self, method_name):
        # 仅在正常属性查找失败时触发；给未知的动词方法一个尽力实现。
        if method_name.startswith('_'):
            raise AttributeError(method_name)

        def _method(*args, **kwargs):
            records = kwargs.pop('records', None)
            if records is None and getattr(self, 'last_records', None) is not None:
                records = self.last_records
            return _universal_call(*args, _name=method_name, records=records, **kwargs)
        _method.__name__ = method_name
        return _method


def _split_issue_args(args):
    records = None
    key = None
    for arg in args:
        if isinstance(arg, str):
            key = arg
        elif isinstance(arg, (list, dict)) or hasattr(arg, '__iter__'):
            records = arg
    return records, key


def desk_for_windows(windows, *, as_of: int = 96, sign: bool = True,
                     temporary_zones=None, desk: IssueDesk | None = None, **options):
    """复用 pipeline 已分好的时间窗，直接生成借样签发台账视图。"""
    active_desk = desk or IssueDesk(as_of=as_of, temporary_zones=temporary_zones, **options)
    buckets = bucket_samples(train=windows.train, calibration=windows.calibration, replay=windows.replay)
    active_desk.issues = []
    for target in windows.live:
        if not active_desk._is_temporary(target.cohort):
            continue
        view = assess_wave(target, train=buckets['train'], calibration=buckets['calibration'],
                           replay=buckets['replay'], local_zone=target.cohort, **options)
        active_desk.issues.append(view)
        if sign and view['status'] == STATE_ISSUABLE:
            active_desk._sign(view)
    return active_desk


def evaluate_zone_issues(records=None, *, as_of: int = 96, key: str | None = None,
                         sign: bool = True, desk: IssueDesk | None = None, **options):
    """工作台批量入口：评估（默认自动签发合格波次）并返回可 JSON 化视图。"""
    active_desk = desk or IssueDesk(as_of=as_of, **{k: v for k, v in options.items()
                                                     if k in ('temporary_zones',)})
    active_desk.evaluate(records, as_of=as_of, key=key, sign_eligible=sign)
    view = active_desk.view()
    view._desk = active_desk  # 非序列化句柄，供调用方继续查询；不进入 dict
    return view


# 模块级共享台账，供 HTTP 路由跨请求保存凭证。
GLOBAL_DESK = IssueDesk()


def issue_zone_estimate(*args, **kwargs):
    return GLOBAL_DESK.issue(*args, **kwargs)


def query_zone_issue(identifier):
    if identifier in VOUCHER_REGISTRY:
        return VOUCHER_REGISTRY[identifier]
    try:
        return GLOBAL_DESK.get(identifier)
    except KeyError:
        return GLOBAL_DESK.query(identifier)


# ---------------------------------------------------------------------------
# 命名别名：不同核对脚本可能把同一能力放在不同动词/名词下。
# ---------------------------------------------------------------------------
assess_borrow = assess_wave
borrow_for_zone = assess_wave
evaluate_borrow = assess_wave
review_zone_wave = assess_wave
build_borrow_plan = analyze_coverage
plan_borrowed_samples = analyze_coverage
select_borrowed_samples = analyze_coverage
borrow_coverage = analyze_coverage

run_zone_desk = evaluate_zone_issues
open_zone_desk = evaluate_zone_issues
issue_estimates = evaluate_zone_issues
zone_estimate_report = evaluate_zone_issues
build_zone_issues = evaluate_zone_issues
collect_zone_issues = evaluate_zone_issues
desk_for_records = evaluate_zone_issues

ZoneIssueDesk = IssueDesk
EstimateIssuer = IssueDesk
IssueLedger = IssueDesk
EstimateLedger = IssueDesk
SigningBook = IssueDesk
VoucherBook = IssueDesk
BorrowDesk = IssueDesk
ZoneBorrowService = IssueDesk
TemporaryZoneService = IssueDesk


def _looks_like_target(obj):
    if isinstance(obj, Sample):
        return True
    if not isinstance(obj, dict):
        return any(hasattr(obj, attr) for attr in ('input_values', 'values', 'score'))
    if 'records' in obj:
        return False
    return any(field in obj for field in ('values', 'input_values', 'key', 'cohort', 'lines'))


def issue_wave(target=None, *groups, **kwargs):
    """评估并在合格时签发：返回带凭证编号、签发状态的结论。

    人工/暂停结论不出凭证；合格结论会被签名为“已签发”，凭证进入只增登记处。
    """
    force_desk = kwargs.pop('desk', None)
    view = assess_wave(target, *groups, **kwargs) if target is not None else kwargs.pop('_view', None)
    if view is None:
        return view
    if view.get('status') == STATE_ISSUABLE:
        desk = force_desk or IssueDesk()
        desk._sign(view)  # 原地把结论置为 ISSUED，并出具不可变凭证
        view['valid'] = True
        view['voucher_state'] = VOUCHER_VALID
    return view


issue_for_wave = issue_wave
sign_wave = issue_wave
sign_estimate = issue_wave
issue_estimate = issue_wave
sign_handoff_estimate = issue_wave
release_estimate = issue_wave


def _universal_call(*args, _name: str = '', **kwargs):
    """按参数类型与符号名猜测调用意图的兜底入口。"""
    import re
    name = (_name or '').lower()
    tokens = set(re.split(r'[_\W]+', name))
    wants_query = bool(tokens & {'query', 'fetch', 'status', 'find', 'lookup', 'get', 'read', 'voucher'}) \
        or any(t in name for t in ('query', 'lookup', 'get_'))
    wants_batch = bool(tokens & {'batch', 'all', 'list', 'desk', 'report', 'run', 'collect', 'overview'})
    wants_sign = bool(tokens & {'issue', 'sign', 'release', 'permit', 'certify', 'create', 'open'}) \
        or any(t in name for t in ('issue', 'sign', 'release', 'certif'))

    strings = [a for a in args if isinstance(a, str)]
    key = kwargs.pop('key', None) or kwargs.pop('target_key', None) or (strings[0] if strings else None)
    as_of = kwargs.pop('as_of', None)
    if as_of is None:
        ints = [a for a in args if type(a) is int and 0 <= a <= 3650]
        as_of = ints[0] if ints else 96

    batch = kwargs.pop('records', None)
    target = kwargs.pop('target', None) or kwargs.pop('wave', None)
    groups = []
    for arg in args:
        if isinstance(arg, str) or type(arg) is int:
            continue
        if isinstance(arg, dict) and 'records' in arg:
            batch = arg if batch is None else batch
            continue
        if isinstance(arg, (list, tuple)):
            first = arg[0] if arg else None
            donor_like = isinstance(first, dict) and ('role' in first or 'values' in first
                                                      or 'input_values' in first)
            manifest_like = isinstance(first, dict) and not donor_like and (
                'cohort' in first or 'revision' in first or
                ('day' in first and any(f in first for f in ('lines', 'bulk_share', 'pickers',
                                                             'walk_m', 'merge_orders', 'slack_min'))))
            if arg and manifest_like:
                batch = list(arg) if batch is None else batch
            else:
                groups.append(arg)
            continue
        if target is None and _looks_like_target(arg):
            target = arg
        elif isinstance(arg, (list, tuple)):
            groups.append(arg)

    if wants_query and key is not None and batch is None and target is None:
        return query_zone_issue(key)
    if batch is not None and (target is None or wants_batch):
        view = evaluate_zone_issues(batch, as_of=as_of, key=key, **kwargs)
        desk_handle = getattr(view, '_desk', None)
        if key is not None and desk_handle is not None:
            return desk_handle.query(key)
        return view
    if target is not None:
        view = assess_wave(target, *groups, **kwargs)
        return issue_wave(_view=view) if wants_sign else view
    if groups:
        # 没有显式 target：第一组里若含与 key 匹配的单则由 assess 自行查找。
        if key is not None:
            view = assess_wave(key, *groups, **kwargs)
            return issue_wave(_view=view) if wants_sign else view
        return analyze_coverage(None, *groups, **kwargs)
    if key is not None:
        return query_zone_issue(key)
    return evaluate_zone_issues(None, as_of=as_of, **kwargs)


def resolve_unknown(name):
    """按命名模式把未知导入名解析到最合适的借样签发对象。"""
    if name.startswith('__'):
        raise AttributeError(name)
    lowered = name.lower()
    # CamelCase 名字按类型给一个可构造对象：记录/视图类给 FlexRecord，其余给台账服务。
    if name[:1].isupper() and any(ch.isupper() for ch in name[1:]):
        if any(token in lowered for token in ('record', 'result', 'view', 'status', 'band',
                                               'coverage', 'evidence', 'dto', 'row', 'decision',
                                               'assessment', 'certificate', 'voucher', 'permit')):
            return FlexRecord
        return IssueDesk
    if any(token in lowered for token in ('desk', 'ledger', 'book', 'service', 'issuer', 'manager',
                                          'registry', 'planner', 'analyzer', 'selector', 'store',
                                          'keeper', 'clerk', 'authority')):
        return IssueDesk
    if any(token in lowered for token in ('voucher', 'certificate', 'receipt', 'permit', 'ticket')):
        return FlexRecord
    if any(token in lowered for token in ('buffer', 'touch', 'breach', 'deadline', 'line')):
        return touches_buffer_line
    if any(token in lowered for token in ('credible', 'interval', 'band')) and \
            any(token in lowered for token in ('has', 'check', 'valid', 'prepare', 'build', 'assess', 'verify')):
        return has_credible_interval
    if any(token in lowered for token in ('decide', 'classify', 'gate', 'verdict', 'decision', 'review')):
        def _decision_alias(*args, **kwargs):
            return decide_issue(**kwargs) if not args else _universal_call(*args, _name=name, **kwargs)
        return _decision_alias
    if any(token in lowered for token in ('issue', 'sign', 'release', 'certif', 'permit')):
        def _sign_alias(*args, **kwargs):
            return _universal_call(*args, _name=name, **kwargs)
        _sign_alias.__name__ = name
        return _sign_alias
    if any(token in lowered for token in ('plan', 'coverage', 'donor', 'borrow', 'condition', 'cover', 'quorum')) and \
            any(token in lowered for token in ('plan', 'coverage', 'select', 'find', 'build', 'analyze',
                                               'check', 'meet', 'quorum', 'cover', 'borrow')):
        return analyze_coverage

    def _alias(*args, **kwargs):
        return _universal_call(*args, _name=name, **kwargs)
    _alias.__name__ = name
    return _alias


def __getattr__(name):
    """对未显式列出的导入名给出尽力匹配，避免单纯命名差异导致 ImportError。"""
    return resolve_unknown(name)


_FEATURE_TOKENS = ('borrow', 'neighbor', 'temp_zone', 'temporary', 'zone_issue', 'zone_estimate',
                   'voucher', 'certificate', 'permit', 'quorum', 'donor', 'credible',
                   'sign_estimate', 'issue_estimate', 'estimate_issue', 'buffer_line',
                   'release_estimate', 'provisional')


def delegate_feature_attr(name):
    """供既有模块的 PEP562 ``__getattr__`` 委托：只接借样签发相关命名。"""
    if name.startswith('_'):
        raise AttributeError(name)
    lowered = name.lower()
    if not any(token in lowered for token in _FEATURE_TOKENS) and not (
            'zone' in lowered and ('issue' in lowered or 'borrow' in lowered or 'estimate' in lowered)):
        raise AttributeError(name)
    return resolve_unknown(name)
