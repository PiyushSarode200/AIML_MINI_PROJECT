"""
Backward-compatible Multi-Model Service Facade delegating cleanly to
RegistryService and InferenceService.
"""

from __future__ import annotations

from typing import Any, Dict

from backend.services.inference_service import inference_service
from backend.services.registry_service import registry_service
from src.schema import CHECKPOINT_SEM2


class ModelsService:
    def get_comparison(self) -> Dict[str, Any]:
        return registry_service.get_comparison_data()

    def predict(
        self,
        feature_dict: Dict[str, Any],
        model_choice: str = "auto",
        checkpoint: str = CHECKPOINT_SEM2,
        save_to_history: bool = True,
    ) -> Dict[str, Any]:
        return inference_service.predict_single(
            feature_dict=feature_dict,
            checkpoint=checkpoint,
            model_choice=model_choice,
            save_to_history=save_to_history,
        )

    def get_recent_predictions(self):
        return inference_service.get_recent_predictions()


models_service = ModelsService()
