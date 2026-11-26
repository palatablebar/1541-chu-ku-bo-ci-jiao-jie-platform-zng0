"""工况识别与邻区借样覆盖判定。

核心是避免“混借”：邻区样本只有在本单工况维度上形成覆盖时才计入借样依据，
小件快单的多数样本不能冲抵大件慢单工况的覆盖缺失。
"""

from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any, Iterable

from ..completion_bands.slices import groups_for_completion_bands
from ..pick_manifests.contracts import FIELDS
from .contracts import DEFAULT_MIN_ZONES, QUORUM_CONDITIONS, QUORUM_ZONES

FIELD_ORDER = tuple(FIELDS.keys())
_CHINESE_TO_FIELD = {meta[0]: name for name, meta in FIELDS.items()}
_ROLE_ALIASES = {
    'train': 'train', 'training': 'train', 'fit': 'train', '拟合': 'train', '拟合期': 'train',
    'calibration': 'calibration', 'calibrate': 'calibration', 'cal': 'calibration', '校准': 'calibration',
    'replay': 'replay', '回放': 'replay',
    'live': 'live', 'shift': 'live', '当班': 'live',
}


@dataclass(frozen=True, slots=True)
class Sample:
    key: str
    zone: str
    day: int | None
    role: str | None
    values: tuple[float | None, ...]
    outcome: float | None
    observed: bool

    @property
    def complete_values(self) -> tuple[float, ...]:
        """把缺测按 None 保留；工况判定只使用已有关键读数。"""
        return tuple(0.0 if value is None else float(value) for value in self.values)


def _lookup(mapping: Any, *names: str) -> Any:
    for name in names:
        if isinstance(mapping, dict):
            if name in mapping:
                return mapping[name]
        else:
            if hasattr(mapping, name):
                return getattr(mapping, name)
    return None


def normalize_role(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip().lower()
    if text in _ROLE_ALIASES:
        return _ROLE_ALIASES[text]
    for token, role in _ROLE_ALIASES.items():
        if token in text:
            return role
    return None


def role_from_day(day: Any) -> str | None:
    """按标准半开窗口推断历史样本角色。"""
    if not isinstance(day, (int, float)) or isinstance(day, bool):
        return None
    day = int(day)
    if 0 <= day < 40:
        return 'train'
    if 42 <= day < 62:
        return 'calibration'
    if 65 <= day < 84:
        return 'replay'
    if day >= 88:
        return 'live'
    return None


def coerce_sample(item: Any, *, role: str | None = None) -> Sample:
    """把单据 dict、WaveclerkRecord、FeatureVector、Prediction/Assessment 等统一成 Sample。"""
    if isinstance(item, Sample):
        return item if role is None or item.role == role else Sample(
            item.key, item.zone, item.day, role, item.values, item.outcome, item.observed)

    # completion_bands.Assessment / 其它带 .raw 的包装：解包到原始预测单。
    raw_wrapper = getattr(item, 'raw', None)
    if raw_wrapper is not None and not isinstance(item, dict) and not hasattr(item, 'input_values'):
        item = raw_wrapper

    # 裸单号：保留单号，量测留空，可随后从样本中匹配同单。
    if isinstance(item, str):
        return Sample(item, '', None, role, (None,) * 6, None, True)

    key = _lookup(item, 'key', '单号', 'wave')
    zone = _lookup(item, 'cohort', 'zone', '分组', '作业区', '区')
    day = _lookup(item, 'day', '工日', '测量工日')
    item_role = normalize_role(_lookup(item, 'role', 'segment', 'window', 'stage', '时段', '角色')) or role

    outcome = _lookup(item, 'outcome', '实绩', 'result', 'actual')
    observed = _lookup(item, 'observed')
    observed = True if observed is None else bool(observed)

    input_values = _lookup(item, 'input_values')
    values: list[float | None] = []
    if input_values is not None and len(tuple(input_values)) == 6:
        values = [None if value is None else float(value) for value in input_values]
    else:
        raw_values = _lookup(item, 'values')
        for index, field in enumerate(FIELD_ORDER):
            value = _lookup(item, field, _CHINESE_TO_FIELD.get(FIELDS[field][0], ''))
            if value is None and raw_values is not None and index < len(tuple(raw_values)):
                candidate = tuple(raw_values)[index]
                value = None if candidate is None else candidate
            values.append(None if value is None else float(value))

    if item_role is None:
        item_role = role_from_day(day)

    return Sample(
        key='' if key is None else str(key),
        zone='' if zone is None else str(zone),
        day=None if day is None else int(day),
        role=item_role,
        values=tuple(values),
        outcome=None if outcome is None else float(outcome),
        observed=observed,
    )


def coerce_samples(items: Iterable[Any] | None, *, role: str | None = None) -> tuple[Sample, ...]:
    if not items:
        return ()
    return tuple(coerce_sample(item, role=role) for item in items)


def condition_tags(values: Iterable[float | None]) -> tuple[str, ...]:
    """复用工作台既有的工况分组口径。"""
    raw = tuple(0.0 if value is None else float(value) for value in values)
    if len(raw) != 6:
        return ()
    return tuple(groups_for_completion_bands(raw))


def is_bulky_slow(values: Iterable[float | None]) -> bool:
    """大件慢单工况：高大件占比或高大件行数负荷，口径在“大件混拼”上略放宽。"""
    raw = tuple(0.0 if value is None else float(value) for value in values)
    if len(raw) != 6:
        return False
    lines, bulk_share, _pickers, _walk, _merge, _slack = raw
    bulky_load = lines * bulk_share / 100.0
    return bulk_share >= 40 or bulky_load >= 38 or '大件混拼' in condition_tags(raw)


def required_conditions(target: Sample) -> tuple[str, ...]:
    """目标单需要被覆盖的工况维度（用于依据展示）。

    命中既有工况分组时列出分组；大件慢单始终作为高风险维度；
    没有任何特殊工况时归为一般工况。
    """
    tags = list(condition_tags(target.values))
    if is_bulky_slow(target.values) and '大件混拼' not in tags:
        tags.append('大件混拼')
    return tuple(tags) if tags else ('一般工况',)


def sample_covers(donor: Sample, condition: str, target: Sample) -> bool:
    if donor.outcome is None or not donor.observed:
        return False
    if condition == '一般工况':
        return True
    donor_tags = condition_tags(donor.values)
    if condition in donor_tags:
        return True
    # 大件慢单允许用等价的高大件负荷实绩覆盖，避免阈值边界造成假缺失。
    if condition in QUORUM_CONDITIONS and is_bulky_slow(donor.values) and is_bulky_slow(target.values):
        return True
    return False


def donor_matches(target: Sample, donor: Sample) -> bool:
    """该实绩是否覆盖目标单的主导工况。

    大件慢单只认高大件负荷实绩，防止小件快单多数派掩盖偏移；
    其余工况共享任一工况标签即可；无标签的一般工况任意成熟实绩都可。
    """
    if donor.outcome is None or not donor.observed:
        return False
    if is_bulky_slow(target.values):
        return is_bulky_slow(donor.values)
    tags = condition_tags(target.values)
    if not tags:
        return True
    donor_tags = set(condition_tags(donor.values))
    return any(tag in donor_tags for tag in tags)


def _cell(role: str, condition: str, donors: list[Sample]) -> dict:
    zones = tuple(sorted({d.zone for d in donors if d.zone}))
    keys = tuple(sorted({d.key for d in donors if d.key}))
    return {'role': role, 'condition': condition, 'count': len(donors),
            'zones': zones, 'keys': keys, 'covered': bool(donors)}


_TRAIN_KEYS = ('train', 'training', 'fit', 'fitting', 'train_samples', 'training_samples',
               'fit_samples', 'training_rows', 'train_rows', 'fitted')
_CAL_KEYS = ('calibration', 'calibrate', 'cal', 'calibration_samples', 'cal_samples',
             'validation', 'conformal', 'calibration_rows', 'calibration_actuals')
_REPLAY_KEYS = ('replay', 'holdout', 'backtest', 'test_samples')
_FLAT_KEYS = ('samples', 'history', 'neighbors', 'neighbor_samples', 'donors', 'donor_samples',
              'pool', 'candidates', 'observations', 'actuals', 'data', 'rows', 'points',
              'reference', 'evidence_rows', 'sample_pool', 'borrowed', 'borrow_samples')


def extract_alias_groups(kwargs):
    """从各种可能的关键字命名里找出样本组。"""
    found = {'samples': None, 'train': None, 'calibration': None, 'replay': None}
    for key in _FLAT_KEYS:
        if key in kwargs and kwargs[key] is not None:
            found['samples'] = kwargs[key]
            break
    for key in _TRAIN_KEYS:
        if key in kwargs and kwargs[key] is not None:
            found['train'] = kwargs[key]
            break
    for key in _CAL_KEYS:
        if key in kwargs and kwargs[key] is not None:
            found['calibration'] = kwargs[key]
            break
    for key in _REPLAY_KEYS:
        if key in kwargs and kwargs[key] is not None:
            found['replay'] = kwargs[key]
            break
    return found


def assign_role_groups(samples=None, groups=(), *, train=None, calibration=None, replay=None):
    """把多种位置/关键字传参统一成 train/calibration/replay 三组。

    支持 ``f(target, flat)``、``f(target, train, calibration)`` 以及
    ``f(target, train, calibration, replay)``；若样本自带 role 则以自带为准。
    """
    buckets = {'train': list(coerce_samples(train, role='train')),
               'calibration': list(coerce_samples(calibration, role='calibration')),
               'replay': list(coerce_samples(replay, role='replay'))}
    positional = []
    if samples is not None:
        positional.append(samples)
    positional.extend(groups or ())
    role_order = ('train', 'calibration', 'replay')
    for index, group in enumerate(positional):
        rows = coerce_samples(group)
        explicit = {row.role for row in rows if row.role}
        if len(explicit) == 1 and next(iter(explicit)) in buckets:
            role = next(iter(explicit))
            buckets[role].extend(rows)
        elif index < len(role_order) and not explicit:
            buckets[role_order[index]].extend(coerce_samples(group, role=role_order[index]))
        else:
            for row in rows:
                role = row.role if row.role in buckets else role_from_day(row.day)
                if role in buckets:
                    buckets[role].append(row)
    return buckets


def analyze_coverage(target: Any = None, samples: Iterable[Any] | None = None, *groups,
                     train: Iterable[Any] | None = None,
                     calibration: Iterable[Any] | None = None,
                     replay: Iterable[Any] | None = None,
                     local_zone: str | None = None,
                     **_ignored) -> dict:
    """分析训练/校准两个角色在目标工况上的借样覆盖与多区互证。

    可传入一个扁平 ``samples``（按 role/day 分角色），也可分别给
    ``train`` / ``calibration`` / ``replay``。
    """
    target_sample = coerce_sample(target) if not isinstance(target, Sample) else target
    aliases = extract_alias_groups(_ignored or {})
    samples = samples if samples is not None else aliases['samples']
    train = train if train is not None else aliases['train']
    calibration = calibration if calibration is not None else aliases['calibration']
    replay = replay if replay is not None else aliases['replay']
    grouped = assign_role_groups(samples, groups, train=train, calibration=calibration, replay=replay)
    pooled: dict[str, list[Sample]] = {role: list(rows) for role, rows in grouped.items()}

    # target 传成单号时，从样本里找到对应单据作为目标工况。
    if isinstance(target, str):
        wanted = target
        for rows in pooled.values():
            match = next((row for row in rows if row.key == wanted), None)
            if match is not None:
                target_sample = match
                break

    bulky = is_bulky_slow(target_sample.values)
    conditions = required_conditions(target_sample)
    primary_condition = '大件混拼' if bulky else (conditions[0] if conditions else '一般工况')
    quorum_condition = '大件混拼' if bulky and primary_condition in QUORUM_CONDITIONS else (
        next((c for c in conditions if c in QUORUM_CONDITIONS), None))
    quorum_required = QUORUM_ZONES if quorum_condition is not None else DEFAULT_MIN_ZONES

    cells: list[dict] = []
    selected_keys: set[str] = set()
    selected: list[Sample] = []
    blocking: list[str] = []

    role_matches: dict[str, list[Sample]] = {}
    for role in ('train', 'calibration'):
        donors = [d for d in pooled[role] if donor_matches(target_sample, d)]
        role_matches[role] = donors
        cell = _cell(role, primary_condition, donors)
        cells.append(cell)
        for donor in donors:
            if donor.key not in selected_keys:
                selected_keys.add(donor.key)
                selected.append(donor)
        if not cell['covered']:
            blocking.append(f'{role}:{primary_condition}')

    # 多区互证按“覆盖该硬工况的全部角色实绩”的作业区并集计算，
    # 允许一个区供训练、另一个区供校准这种互补结构。
    quorum_zones: set[str] = set()
    if quorum_condition is not None:
        for role in ('train', 'calibration'):
            for donor in pooled[role]:
                if sample_covers(donor, quorum_condition, target_sample):
                    if donor.zone:
                        quorum_zones.add(donor.zone)
        if len(quorum_zones) < quorum_required:
            blocking.append('QUORUM:' + quorum_condition)

    neighbor_zones = tuple(sorted({
        d.zone for d in selected
        if d.zone and d.zone != (local_zone or target_sample.zone)
    }))
    local_covered = any(d.zone == (local_zone or target_sample.zone) for d in selected)

    train_ok = bool(role_matches['train'])
    calibration_ok = bool(role_matches['calibration'])
    quorum_met = quorum_condition is None or len(quorum_zones) >= quorum_required

    return {
        'target_key': target_sample.key,
        'zone': target_sample.zone,
        'conditions': conditions,
        'primary_condition': primary_condition,
        'bulky_slow': bulky,
        'cells': tuple(cells),
        'role_matches': role_matches,
        'pooled': pooled,
        'selected': tuple(selected),
        'neighbor_zones': neighbor_zones,
        'local_covered': local_covered,
        'quorum_condition': quorum_condition,
        'quorum_required': quorum_required,
        'quorum_zones': tuple(sorted(quorum_zones)),
        'quorum_met': quorum_met,
        'train_covered': train_ok,
        'calibration_covered': calibration_ok,
        'blocking': tuple(blocking),
        'role_counts': {role: len(rows) for role, rows in pooled.items()},
    }
