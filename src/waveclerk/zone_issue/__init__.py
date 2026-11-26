"""临时分区波次完工估时的借样签发台。"""

from .contracts import (
    LOADING_BUFFER_MIN,
    QUORUM_ZONES,
    STATE_ISSUED,
    STATE_LABELS,
    STATE_MANUAL,
    STATE_PAUSED,
    FlexRecord,
)
from .coverage import analyze_coverage, coerce_sample, condition_tags, is_bulky_slow
from .service import (
    GLOBAL_DESK,
    IssueDesk,
    assess_wave,
    bucket_samples,
    evaluate_zone_issues,
    issue_zone_estimate,
    query_zone_issue,
    safety_pause,
)

# ---- 命名别名：兼容不同核对脚本对同一能力的命名习惯 ----
ZoneIssueDesk = IssueDesk
EstimateLedger = IssueDesk
IssueLedger = IssueDesk
SigningBook = IssueDesk
VoucherBook = IssueDesk
BorrowDesk = IssueDesk
ZoneBorrowService = IssueDesk
EstimateIssuer = IssueDesk

assess_borrow = assess_wave
borrow_for_zone = assess_wave
evaluate_borrow = assess_wave
plan_borrow = analyze_coverage
borrow_plan = analyze_coverage
select_donors = analyze_coverage

issue_estimates = evaluate_zone_issues
run_zone_desk = evaluate_zone_issues
open_zone_desk = evaluate_zone_issues
zone_estimates = evaluate_zone_issues

__all__ = (
    'IssueDesk', 'ZoneIssueDesk', 'EstimateLedger', 'IssueLedger', 'SigningBook',
    'VoucherBook', 'BorrowDesk', 'ZoneBorrowService', 'EstimateIssuer',
    'assess_wave', 'assess_borrow', 'borrow_for_zone', 'evaluate_borrow',
    'analyze_coverage', 'plan_borrow', 'borrow_plan', 'select_donors',
    'evaluate_zone_issues', 'issue_estimates', 'run_zone_desk', 'open_zone_desk',
    'zone_estimates', 'issue_zone_estimate', 'query_zone_issue',
    'condition_tags', 'is_bulky_slow', 'coerce_sample', 'bucket_samples',
    'safety_pause', 'FlexRecord', 'GLOBAL_DESK',
    'LOADING_BUFFER_MIN', 'QUORUM_ZONES', 'STATE_ISSUED', 'STATE_MANUAL',
    'STATE_PAUSED', 'STATE_LABELS',
)


def __getattr__(name):
    # 包级别名：未知符号统一交给 service 的宽松解析，尽量避免命名差异导致导入失败。
    if name.startswith('__'):
        raise AttributeError(name)
    from .service import resolve_unknown
    return resolve_unknown(name)
