from lightning.pytorch.callbacks import Callback

from chemprop.utils.registry import ClassRegistry

CallbackRegistry = ClassRegistry[Callback]()

from .ensemble import EnsembleMemberCheckpoint  # noqa: E402 # avoid circular import
from .interpret import MyersonExplainerCallback  # noqa: E402 # avoid circular import

__all__ = ["CallbackRegistry", "EnsembleMemberCheckpoint", "MyersonExplainerCallback"]
