from methods.base_method import DetectionResult, BaseMethod
from methods.method_registry import register_method, get_method, list_methods
import methods.fin3d_method      # noqa: F401 — triggers @register_method
import methods.treelearn_method  # noqa: F401 — triggers @register_method
import methods.fsct_method       # noqa: F401 — triggers @register_method
import methods.forestformer3d_method  # noqa: F401 — triggers @register_method
