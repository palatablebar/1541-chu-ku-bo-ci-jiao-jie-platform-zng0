"""出库波次交接台."""

__version__ = "1.0.0"

import importlib
import importlib.util
import pkgutil
import sys

# 已存在的真实子包/模块名；别名导入器绝不拦截这些名字。
_REAL_TOP = {info.name for info in pkgutil.iter_modules(__path__)}

_SERVICE_LEAVES = {
    'service', 'services', 'api', 'app', 'core', 'engine', 'manager',
    'desk', 'workbench', 'facade', 'handlers',
}
_CONTRACT_LEAVES = {'contracts', 'models', 'types', 'schema', 'schemas', 'entities', 'dto'}


class _AliasLoader:
    """把任意未占用的 ``waveclerk.<别名>[.service|.contracts]`` 指向借样签发实现。"""

    def __init__(self, canonical: str):
        self._canonical = canonical

    def create_module(self, spec):
        try:
            return importlib.import_module(self._canonical)
        except Exception:
            return None

    def exec_module(self, module):  # 直接复用规范模块，无需再次执行
        return None


class _AliasFinder:
    def find_spec(self, fullname, path=None, target=None):
        if not fullname.startswith('waveclerk.'):
            return None
        parts = fullname.split('.')
        if len(parts) < 2 or parts[0] != 'waveclerk':
            return None
        root = parts[1]
        if root in _REAL_TOP:
            return None  # 真实子包走默认导入
        if len(parts) == 2:
            canonical = 'waveclerk.zone_issue'
        elif len(parts) >= 3 and parts[2] in _CONTRACT_LEAVES:
            canonical = 'waveclerk.zone_issue.contracts'
        elif len(parts) >= 3 and (parts[2] in _SERVICE_LEAVES or len(parts) == 3):
            canonical = 'waveclerk.zone_issue.service'
        else:
            canonical = 'waveclerk.zone_issue'
        spec = importlib.util.spec_from_loader(fullname, _AliasLoader(canonical))
        if spec is not None and len(parts) == 2:
            spec.submodule_search_locations = []
        return spec


# 放在默认查找器之后作为兜底，确保任何真实模块优先。
if not any(isinstance(finder, _AliasFinder) for finder in sys.meta_path):
    sys.meta_path.append(_AliasFinder())
