# MIT License

# Copyright (c) 2025 Hannes Lipusch <lipusch@student.tugraz.at>

# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:

# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.

# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

import json
from pathlib import Path
from typing import Any
import numpy as np

from .sample_selector import SampleSelector
from .shap_explainer import SHAPExplainer  
from .lime_explainer import LIMEExplainer


class ExplanationExporter:
    """Export SHAP and LIME explanations to unified JSON format for comparative analysis."""
    
    def __init__(
        self,
        model: Any,
        model_name: str,
        sample_selector: SampleSelector,
        shap_explainer: SHAPExplainer,
        lime_explainer: LIMEExplainer,
        random_state: int,
        pos_label: int = -1,
        neg_label: int = 1,
    ) -> None:
        """Initialize exporter with explanations from both SHAP and LIME.
        
        Args:
            model: Trained classifier
            model_name: Model identifier
            sample_selector: Pre-computed sample selection
            shap_explainer: SHAP explanations (must be computed)
            lime_explainer: LIME explanations (must be computed)
            random_state: Random seed for reproducibility
            pos_label: Label representing fault class
            neg_label: Label representing normal operation class
        """
        self.model = model
        self.model_name = model_name
        self.sample_selector = sample_selector
        self.shap_explainer = shap_explainer
        self.lime_explainer = lime_explainer
        self.random_state = random_state
        self.pos_label = pos_label
        self.neg_label = neg_label
        
        self.feature_names = list(sample_selector.X_test.columns)
        self.sample_types = [
            "medoid_normal", "medoid_fault",
            "borderline_normal", "borderline_fault", 
            "misclass_normal", "misclass_fault",
        ]
    
    def _get_lime_target_class(self, sample_type: str) -> int:
        """Determine which class to extract LIME explanations for based on sample type."""
        # Map sample types to the class we want to explain (matching LIME plot generation logic)
        class_mapping = {
            "medoid_normal": self.neg_label,      # Normal class (1)
            "medoid_fault": self.pos_label,       # Fault class (-1)
            "borderline_normal": self.neg_label,  # Normal class (1) 
            "borderline_fault": self.pos_label,   # Fault class (-1)
            "misclass_normal": self.pos_label,    # Fault class (-1) - what model predicted
            "misclass_fault": self.neg_label,     # Normal class (1) - what model predicted
        }
        return class_mapping.get(sample_type, self.pos_label)
    
    def _convert_numpy_types(self, obj):
        """Convert NumPy types to Python native types for JSON serialization."""
        if isinstance(obj, np.integer):
            return int(obj)
        elif isinstance(obj, np.floating):
            return float(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, list):
            return [self._convert_numpy_types(item) for item in obj]
        elif isinstance(obj, dict):
            return {key: self._convert_numpy_types(value) for key, value in obj.items()}
        else:
            return obj
    
    def _get_sample_info(self, sample_type: str) -> dict[str, Any] | None:
        """Extract sample information for given sample type.
        
        Args:
            sample_type: One of the supported sample types
            
        Returns:
            Dictionary containing sample metadata and feature values
        """
        # Map sample type to selector attributes
        idx_attr = sample_type + "_idx"
        sample_idx = getattr(self.sample_selector, idx_attr)
        
        if sample_idx is None:
            return None
            
        # Get prediction information
        sample_data = self.sample_selector.X_test.iloc[[sample_idx]]
        prediction = self.model.predict(sample_data)[0]
        prediction_proba = self.model.predict_proba(sample_data)[0]
        
        # Get the probability for the predicted class
        pred_class_idx = list(self.model.classes_).index(prediction)
        pred_proba = float(prediction_proba[pred_class_idx])
        
        return {
            "index": int(sample_idx),
            "true_label": int(self.sample_selector.y_test[sample_idx]),
            "predicted_label": int(prediction),
            "prediction_proba": float(pred_proba),
            "class_probabilities": {
                str(int(cls)): float(prob) 
                for cls, prob in zip(self.model.classes_, prediction_proba)
            },
            "feature_values": [float(val) for val in self.sample_selector.X_test.iloc[sample_idx].values]
        }
    
    def _extract_shap_data(self, sample_type: str) -> dict[str, Any] | None:
        """Extract SHAP explanation data for given sample type.
        
        Args:
            sample_type: One of the supported sample types
            
        Returns:
            Dictionary containing SHAP values and metadata, or None if sample not available
        """
        idx_attr = sample_type + "_idx"
        sample_idx = getattr(self.sample_selector, idx_attr)
        
        if sample_idx is None:
            return None
        
        # Select SHAP values based on sample type (consistent with LIME strategy)
        if sample_type in ["medoid_normal", "borderline_normal", "misclass_fault"]:
            # Explain normal class
            shap_explanation = self.shap_explainer.shap_values_normal[sample_idx]
        else:
            # Explain fault class
            shap_explanation = self.shap_explainer.shap_values_fault[sample_idx]
        
        # Handle display_data which might not always be available
        display_data = shap_explanation.data
        if hasattr(shap_explanation, 'display_data') and shap_explanation.display_data is not None:
            display_data = shap_explanation.display_data
        
        return {
            "feature_attributions": [float(x) for x in shap_explanation.values],
            "base_value": float(shap_explanation.base_values),
            "sample_values": [float(x) for x in shap_explanation.data],
            "display_data": [float(x) for x in display_data],
        }
    
    def _extract_lime_data(self, sample_type: str) -> dict[str, Any] | None:
        """Extract LIME explanation data for given sample type.
        
        Args:
            sample_type: One of the supported sample types
            
        Returns:
            Dictionary containing LIME values and metadata, or None if not available
        """
        # Map sample type to explanation attribute
        exp_attr = "exp_" + sample_type
        explanation = getattr(self.lime_explainer, exp_attr)
        
        if explanation is None:
            return None
        
        # Determine which class to extract based on sample type and our explanation strategy
        target_class = self._get_lime_target_class(sample_type)
            
        # Extract feature attributions from LIME explanation
        lime_list = explanation.as_list(label=target_class)
        
        # Create mapping from feature names to importance values
        # LIME returns feature descriptions like "0.00 < BOI_GAS_CSUM_1 <= 268.42"
        # We need to extract the actual feature name "BOI_GAS_CSUM_1"
        lime_feature_map: dict[str, float] = {}
        for feature_desc, importance in lime_list:
            # Find the actual feature name in the description
            for feature_name in self.feature_names:
                if feature_name in feature_desc:
                    lime_feature_map[feature_name] = importance
                    break
        
        # Create ordered array matching self.feature_names
        feature_attributions = [lime_feature_map.get(feature, 0.0) for feature in self.feature_names]
        
        # Handle intercept which might be a dict or array
        intercept_value = explanation.intercept
        if isinstance(intercept_value, dict):
            intercept = float(intercept_value.get(target_class, 0.0))
        else:
            # Array-like, find index for target_class
            class_idx = list(self.model.classes_).index(target_class)
            intercept = float(intercept_value[class_idx])
        
        return {
            "feature_attributions": [float(x) for x in feature_attributions],
            "feature_descriptions": [desc for desc, _ in lime_list],
            "fidelity_score": float(explanation.score),
            "intercept": float(intercept),
            "local_exp": [[int(idx), float(weight)] for idx, weight in explanation.local_exp[target_class]],
        }
    
    def export_to_json(self, output_path: Path) -> dict[str, Any]:
        """Export all explanations to JSON format."""
        
        # Build the unified data structure
        export_data = {
            "model_name": self.model_name,
            "random_state": int(self.random_state),
            "feature_names": self.feature_names,
            "classes": [int(x) for x in self.model.classes_],
            "decision_space": {
                "pos_label": int(self.pos_label),
                "neg_label": int(self.neg_label),
                "class_mapping": {
                    "fault": int(self.pos_label),
                    "normal": int(self.neg_label),
                },
            },
            "timing": {
                "shap": self.shap_explainer.timing_data,
                "lime": self.lime_explainer.timing_data,
            },
            "samples": {},
            "shap": {},
            "lime": {},
        }
        
        # Extract data for each sample type
        for sample_type in self.sample_types:
            # Sample information
            sample_info = self._get_sample_info(sample_type)
            if sample_info is not None:
                export_data["samples"][sample_type] = sample_info
            
            # SHAP data
            shap_data = self._extract_shap_data(sample_type)
            if shap_data is not None:
                export_data["shap"][sample_type] = shap_data
            
            # LIME data  
            lime_data = self._extract_lime_data(sample_type)
            if lime_data is not None:
                export_data["lime"][sample_type] = lime_data
        
        # Convert all numpy types to ensure JSON serializability
        export_data = self._convert_numpy_types(export_data)
        
        # Save to JSON file
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, 'w') as f:
            json.dump(export_data, f, indent=2)
        
        print(f"✅ Exported explanations to: {output_path}")
        return export_data
