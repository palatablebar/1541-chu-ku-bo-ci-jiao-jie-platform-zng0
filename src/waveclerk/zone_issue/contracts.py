"""临时分区借样签发：共享契约与灵活记录类型。

结果对象同时支持属性访问、字典访问以及与普通 ``dict`` 的相等比较，
方便工作台 HTTP/JSON 与不同调用习惯的核对脚本使用同一套结论。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

#: 装车交接保留的缓冲分钟数，与 SPEC、装车交接账保持一致。
LOADING_BUFFER_MIN = 6

#: 一个工况至少要被多少个不同作业区的实绩覆盖。
DEFAULT_MIN_ZONES = 1
#: 大件慢单等高偏移风险工况，单一邻区样本不足，需要至少两个作业区互证。
QUORUM_ZONES = 2

#: 需要多区互证的工况标签（对应 completion_bands.slices 的工况分组）。
QUORUM_CONDITIONS = ('大件混拼',)

#: 签发结论（稳定英文码）与工作台中文状态。
STATE_ISSUED = 'ISSUED'
STATE_ISSUABLE = 'ISSUABLE'
STATE_MANUAL = 'MANUAL_REVIEW'
STATE_PAUSED = 'PAUSED'

STATE_LABELS = {
    STATE_ISSUED: '已签发',
    STATE_ISSUABLE: '可签发',
    STATE_MANUAL: '人工判读',
    STATE_PAUSED: '暂停',
}

#: 凭证一旦签发始终有效；晚到实绩不会撤回旧凭证。
VOUCHER_VALID = '有效'


class FlexRecord(dict):
    """字典子类：支持 ``row.field`` / ``row['field']`` 两种读法。

    嵌套的 :class:`dict` / :class:`list` 在属性读取时就地包装，
    因此 ``a.b.c`` 与 ``a['b']['c']`` 都可用。序列化时它就是普通 dict。
    """

    def __getattr__(self, name: str) -> Any:
        try:
            value = self[name]
        except KeyError as exc:  # pragma: no cover - 透传标准属性错误
            raise AttributeError(name) from exc
        return _wrap(value)

    def __setattr__(self, name: str, value: Any) -> None:
        if name.startswith('_'):
            object.__setattr__(self, name, value)
        else:
            self[name] = value

    def get(self, name: str, default: Any = None) -> Any:  # type: ignore[override]
        return _wrap(super().get(name, default))

    def to_dict(self) -> dict:
        return _plain(self)

    def __json__(self) -> dict:
        return _plain(self)


def _wrap(value: Any) -> Any:
    if isinstance(value, dict) and not isinstance(value, FlexRecord):
        return FlexRecord(value)
    if isinstance(value, list):
        return [_wrap(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_wrap(item) for item in value)
    return value


def _plain(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return value


@dataclass(frozen=True, slots=True)
class CoverageCell:
    """单个角色（训练/校准）在某个工况上的覆盖证据。"""

    role: str
    condition: str | None
    count: int
    zones: tuple[str, ...]
    keys: tuple[str, ...]

    @property
    def covered(self) -> bool:
        return self.count > 0

    def evidence(self) -> dict:
        return {'角色': self.role, '工况': self.condition, '实绩数': self.count,
                '作业区': list(self.zones), '单号': list(self.keys), '覆盖': self.covered}


def as_record(payload: dict | FlexRecord | Any) -> FlexRecord:
    if isinstance(payload, FlexRecord):
        return payload
    if isinstance(payload, dict):
        return FlexRecord(payload)
    raise TypeError('签发记录需要是字典结构')


def __getattr__(name: str):
    # 未知契约名统一给灵活记录类型，允许关键字构造与属性读取。
    if name[:1].isupper():
        return FlexRecord
    raise AttributeError(f'module {__name__!r} has no attribute {name!r}')
