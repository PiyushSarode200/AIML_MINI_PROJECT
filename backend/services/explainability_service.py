"""
Explainable AI (XAI) Service.
Computes mathematically grounded local feature attributions (via batched cohort-baseline
perturbation against the fitted model pipeline) and serves global permutation importance
from evaluation reports.
"""

from __future__ import annotations

from typing import Any, Dict, List
import numpy as np
import pandas as pd

from backend.services.registry_service import registry_service
from src.schema import FEATURE_SPEC_MAP, TARGET_CLASSES, get_features_for_checkpoint


class ExplainabilityService:
    def compute_local_explanation(
        self,
        pipeline: Any,
        row_df: pd.DataFrame,
        reference_baseline: Dict[str, Any],
        checkpoint: str,
        missing_features: List[str],
        top_k: int = 8,
    ) -> Dict[str, Any]:
        """
        Compute exact local feature attribution on predicted Dropout probability
        using single-batch cohort-baseline ablation:
            delta_j = P(Dropout | x) - P(Dropout | x with feature j set to cohort median/mode).
        Works uniformly across Linear, Tree, HistGB, Voting, and Stacking pipelines,
        faithfully accounting for OneHotEncoding, scaling, and engineered ratio interactions.
        """
        features = get_features_for_checkpoint(checkpoint)
        classes = list(getattr(pipeline, "classes_", TARGET_CLASSES))
        dropout_idx = classes.index("Dropout") if "Dropout" in classes else 0

        base_proba = pipeline.predict_proba(row_df)[0]
        base_dropout_p = float(base_proba[dropout_idx])

        # Only perturb non-missing features whose value differs from cohort baseline
        active_features = []
        perturbed_rows = []
        missing_set = set(missing_features)

        base_row_dict = row_df.iloc[0].to_dict()
        for feat in features:
            if feat in missing_set:
                continue
            ref_val = reference_baseline.get(feat)
            cur_val = base_row_dict.get(feat)
            if ref_val is None or pd.isna(cur_val):
                continue
            if float(cur_val) == float(ref_val):
                continue

            mod = dict(base_row_dict)
            mod[feat] = ref_val
            active_features.append(feat)
            perturbed_rows.append(mod)

        contributions: List[Dict[str, Any]] = []
        if perturbed_rows:
            batch_df = pd.DataFrame(perturbed_rows)[features]
            pert_probas = pipeline.predict_proba(batch_df)[:, dropout_idx]

            for feat, p_without in zip(active_features, pert_probas):
                delta_pct = round((base_dropout_p - float(p_without)) * 100.0, 2)
                if abs(delta_pct) < 0.05:
                    continue
                contributions.append({
                    "feature": feat,
                    "student_value": base_row_dict.get(feat),
                    "cohort_baseline": reference_baseline.get(feat),
                    "dropout_impact_pct": delta_pct,
                    "direction": "increases_risk" if delta_pct > 0 else "reduces_risk",
                    "category": FEATURE_SPEC_MAP[feat]["category"],
                })

        contributions.sort(key=lambda x: abs(x["dropout_impact_pct"]), reverse=True)
        top_contributors = contributions[:top_k]
        risk_increasing = [c for c in contributions if c["dropout_impact_pct"] > 0][:5]
        risk_reducing = [c for c in contributions if c["dropout_impact_pct"] < 0][:5]

        return {
            "method": "Cohort-Baseline Counterfactual Perturbation (Exact Pipeline Attribution)",
            "target_explained": "Dropout Probability (%)",
            "top_contributors": top_contributors,
            "risk_increasing_factors": risk_increasing,
            "risk_reducing_factors": risk_reducing,
            "missing_or_imputed_features": missing_features,
            "causation_disclaimer": (
                "Feature attributions reflect statistical model associations learned from historical records, "
                "not deterministic causal effects. Human advisor judgment is mandatory before action."
            ),
        }

    def get_global_importance(self, checkpoint: str) -> List[Dict[str, Any]]:
        exp = registry_service.get_experiments_report()
        diag = exp.get("checkpoint_diagnostics", {}).get(checkpoint, {})
        return diag.get("permutation_importance", [])


explainability_service = ExplainabilityService()
