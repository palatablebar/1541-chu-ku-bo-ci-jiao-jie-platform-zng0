"""借样回归与区间校准的轻量封装。

复用工作台的 Huber 核拟合、工况相对误差区间与有限样本分位数，
但允许在较小的邻区样本集合上直接拟合，使借样闸门可以独立核对。
"""

from __future__ import annotations

from statistics import median
from types import SimpleNamespace

from ..aisle_load.service import derive, spread
from ..completion_bands.service import check_point, prepare_verification
from ..handoff_duration.huber_model import fit_kernel, score_kernel
from ..pick_manifests.contracts import FIELDS
from .coverage import Sample, coerce_samples

_FIELD_NAMES = tuple(FIELDS.keys())
# 整列缺测时的兜底（取有效区间中点），正常批次不会用到。
_FALLBACK_FILL = tuple((meta[2] + meta[3]) / 2 for meta in FIELDS.values())


def _fill_contract(train_rows):
    fill = []
    for index in range(6):
        observed = [row.values[index] for row in train_rows
                    if index < len(row.values) and row.values[index] is not None]
        fill.append(median(observed) if observed else _FALLBACK_FILL[index])
    return tuple(fill)


def _filled(row, fill):
    return tuple(fill[index] if index >= len(row.values) or row.values[index] is None
                 else float(row.values[index]) for index in range(6))


def _feature_columns(matrix):
    derived = [derive(values) for values in matrix]
    columns = list(zip(*derived, strict=True)) if derived else []
    centers, scales = [], []
    for column in columns:
        center, width = spread(list(column))
        centers.append(center)
        scales.append(width if width and width > 0 else 1.0)
    return tuple(centers), tuple(scales)


def _standardize(values, centers, scales):
    features = derive(values)
    return tuple((value - center) / scale for value, center, scale in zip(features, centers, scales, strict=True))


def fit_borrowed_band(train, calibration, target, *, coverage=0.85, band_samples=None):
    """在邻区样本上拟合，并用工况覆盖的校准实绩生成双侧区间。

    返回 estimate/lower/upper/uncertain 及拟合凭证。训练样本极少时仍可
    以岭项得到稳定解；是否允许签发由覆盖与区间闸门决定。
    """
    train_rows = coerce_samples(train, role='train')
    cal_rows = coerce_samples(calibration, role='calibration')
    target_row = target if isinstance(target, Sample) else coerce_sample(target)

    usable_train = [row for row in train_rows if row.outcome is not None]
    if not usable_train:
        return {'estimate': None, 'lower': None, 'upper': None, 'uncertain': True,
                'fit': None, 'calibration_size': 0, 'band_size': 0}

    # 与主流程 train_series 一致：排序后拟合，保证换序结论不变。
    usable_train = sorted(usable_train, key=lambda row: (row.day if row.day is not None else 10**9,
                                                         row.key, row.zone))

    fill = _fill_contract(usable_train)
    train_matrix = [_filled(row, fill) for row in usable_train]
    centers, scales = _feature_columns(train_matrix)
    kernel_rows = [
        SimpleNamespace(values=_standardize(matrix, centers, scales), outcome=row.outcome)
        for row, matrix in zip(usable_train, train_matrix, strict=True)
    ]
    parameters, fit_details = fit_kernel(kernel_rows)

    target_values = _filled(target_row, fill)
    target_vector = _standardize(target_values, centers, scales)
    estimate, _coef = score_kernel(parameters, SimpleNamespace(values=target_vector))

    def scored(row):
        vector = _standardize(_filled(row, fill), centers, scales)
        score, _ = score_kernel(parameters, SimpleNamespace(values=vector))
        return SimpleNamespace(score=score, outcome=row.outcome, observed=row.observed, key=row.key)

    scored_cal = [scored(row) for row in cal_rows if row.outcome is not None and row.observed]
    verification = prepare_verification(scored_cal, coverage=coverage)

    band_rows = cal_rows if band_samples is None else coerce_samples(band_samples, role='calibration')
    band_scored = [scored(row) for row in band_rows if row.outcome is not None and row.observed]
    band_verification = prepare_verification(band_scored, coverage=coverage)
    assessment = check_point(SimpleNamespace(score=estimate), band_verification)

    pooled = check_point(SimpleNamespace(score=estimate), verification)
    return {
        'estimate': float(assessment.estimate),
        'lower': None if assessment.lower is None else float(assessment.lower),
        'upper': None if assessment.upper is None else float(assessment.upper),
        'uncertain': bool(assessment.uncertain),
        'pooled_lower': None if pooled.lower is None else float(pooled.lower),
        'pooled_upper': None if pooled.upper is None else float(pooled.upper),
        'parameters': parameters,
        'centers': centers,
        'scales': scales,
        'fill': fill,
        'fit_details': tuple(fit_details),
        'train_size': len(usable_train),
        'calibration_size': verification.size,
        'band_size': band_verification.size,
        'method': band_verification.method,
    }
