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

import copy
from dataclasses import dataclass
from pathlib import Path
from typing import Any
import time

import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
import shap

from .sample_selector import SampleSelector

MAX_DISPLAY = 9
PLOT_DPI = 300
PLOT_BBOX_INCHES = "tight"


@dataclass
class SHAPParameters:
    """Configuration parameters for different SHAP explainer types.
    
    Optimized defaults for fault detection in building automation systems.
    See SHAP documentation for detailed parameter descriptions.
    """
    # TreeExplainer (for decision trees and random forests)
    tree_feature_perturbation: str = "interventional"
    tree_model_output: str = "probability"
    tree_check_additivity: bool = True

    # LinearExplainer (for logistic regression)
    linear_link: str = "logit"
    linear_nsamples: int = 8000
    linear_use_shortcut: bool = True
    linear_masker: str = "Independent"

    # KernelExplainer (for neural networks)
    kernel_link: str = "logit"
    kernel_kmeans_k: int = 5


class SHAPExplainer:
    """SHAP-based explainer for fault detection models.
    
    Generates local explanations using model-specific SHAP explainers:
    - TreeExplainer for tree-based models (RF, DT)
    - LinearExplainer for linear models (LR)
    - KernelExplainer for MLP
    """

    def __init__(
        self,
        model: Any,
        model_name: str,
        sample_selector: SampleSelector,
        random_state: int,
        pos_label: int = -1,
        neg_label: int = 1,
    ) -> None:
        """Initialize SHAP explainer with model and samples.
        
        Args:
            model: Trained classifier with predict() and predict_proba() methods
            model_name: Model identifier (used to select appropriate SHAP explainer)
            sample_selector: Pre-computed sample selection for explanations
            random_state: Random seed for reproducible explanations
            pos_label: Label representing fault class
            neg_label: Label representing normal operation class
        """
        self.model = model
        self.model_name = model_name
        self.sample_selector = sample_selector
        self.shap_params = SHAPParameters()
        self.random_state = random_state
        self.pos_label = pos_label
        self.neg_label = neg_label

        # SHAP results (computed by explain())
        self.shap_values: Any | None = None
        self.shap_values_fault: Any | None = None
        self.shap_values_normal: Any | None = None

        # Performance tracking
        self.timing_data: dict[str, Any] = {
            "total_time": 0.0,
            "background_preparation_time": 0.0,
            "explainer_creation_time": 0.0,
            "samples": {},
        }

        # Data access through sample selector
        self.X_train = sample_selector.X_train
        self.X_test = sample_selector.X_test
        self.y_train = sample_selector.y_train
        self.y_test = sample_selector.y_test

    def explain(self, plots: bool = False) -> None:
        """Compute SHAP explanations and optionally generate waterfall plots.
        
        Args:
            plots: Whether to generate and save waterfall plots for all sample types
        """
        start_time = time.perf_counter()
        
        # Select appropriate SHAP explainer based on model type
        explainer_map = {
            ("dt", "rf"): self._compute_shap_values_tree,
            ("lr",): self._compute_shap_values_linear,
            ("mlp",): self._compute_shap_values_kernel,
        }

        explainer_func = None
        for prefixes, func in explainer_map.items():
            if any(self.model_name.startswith(prefix) for prefix in prefixes):
                explainer_func = func
                break

        if explainer_func is None:
            raise ValueError(f"Unsupported model type: {self.model_name}")

        explainer_func()
        
        # Track individual sample extraction times
        sample_types = [
            ("medoid_normal", self.sample_selector.medoid_normal_idx),
            ("medoid_fault", self.sample_selector.medoid_fault_idx),
            ("borderline_normal", self.sample_selector.borderline_normal_idx),
            ("borderline_fault", self.sample_selector.borderline_fault_idx),
            ("misclass_normal", self.sample_selector.misclass_normal_idx),
            ("misclass_fault", self.sample_selector.misclass_fault_idx),
        ]
        
        for sample_type, sample_idx in sample_types:
            if sample_idx is not None:
                sample_start = time.perf_counter()
                _ = self.shap_values_fault[sample_idx]
                self.timing_data["samples"][sample_type] = time.perf_counter() - sample_start
        
        self.timing_data["total_time"] = time.perf_counter() - start_time
        print(f"Generated SHAP explanations for {self.model_name}")

        if plots:
            self._generate_waterfall_plots()

    def _get_background(self, explainer_type: str) -> pd.DataFrame:
        """Get background samples optimized for specific SHAP explainer type.
        
        Args:
            explainer_type: Type of SHAP explainer ('tree', 'linear', 'kernel')
            
        Returns:
            Background data optimized for the specified explainer type
        """
        background = self.X_train
        
        if explainer_type == "tree":
            # TreeExplainer: The runtime scales linearly with the size of the
            # background dataset you use: anywhere from 100 to 1000 random
            # background samples are good sizes to use. - official docs
            max_samples = 1000
            if len(background) > max_samples:
                return background.sample(n=max_samples, random_state=self.random_state)
            return background
            
        elif explainer_type == "linear":
            # LinearExplainer: Use all samples to preserve correlation structure
            return background
            
        elif explainer_type == "kernel":
            # KernelExplainer: Use k-means summarized background for efficiency and stability
            # Using a summary is better than a single sample (like the medoid).
            # The summary size should be chosen to balance performance and representativeness.
            return shap.kmeans(background, self.shap_params.kernel_kmeans_k)
            
        else:
            raise ValueError(f"Unknown explainer type: {explainer_type}")

    def _get_class_indices(self) -> tuple[int, int]:
        """Get class indices for fault and normal labels.
        
        Returns:
            Tuple of (fault_class_index, normal_class_index)
        """
        fault_cls_idx = list(self.model.classes_).index(self.pos_label)
        normal_cls_idx = list(self.model.classes_).index(self.neg_label)
        return fault_cls_idx, normal_cls_idx

    def _compute_shap_values_tree(self) -> None:
        """Compute SHAP values using TreeExplainer for tree-based models.
        
        Documentation: https://shap.readthedocs.io/en/latest/generated/shap.TreeExplainer.html
        """
        background_start = time.perf_counter()
        background = self._get_background("tree")
        self.timing_data["background_preparation_time"] = time.perf_counter() - background_start

        explainer_start = time.perf_counter()
        explainer = shap.TreeExplainer(
            model=self.model,
            data=background,
            feature_perturbation=self.shap_params.tree_feature_perturbation,
            model_output=self.shap_params.tree_model_output,
        )
        self.timing_data["explainer_creation_time"] = time.perf_counter() - explainer_start

        self.shap_values = explainer(
            self.X_test, check_additivity=self.shap_params.tree_check_additivity
        )

        # Get class indices and assign SHAP values
        fault_cls_idx, normal_cls_idx = self._get_class_indices()
        self.shap_values_fault = self.shap_values[..., fault_cls_idx]
        self.shap_values_normal = self.shap_values[..., normal_cls_idx]

    def _compute_shap_values_linear(self) -> None:
        """Compute SHAP values using LinearExplainer for linear models.
        
        Uses logit link function and exploits sign symmetry for binary classification.
        For binary classification with logit link, SHAP values for class 0 are exactly
        the negative of SHAP values for class 1.
        
        Documentation: https://shap.readthedocs.io/en/latest/generated/shap.LinearExplainer.html
        """
        background_start = time.perf_counter()
        background = self._get_background("linear")
        self.timing_data["background_preparation_time"] = time.perf_counter() - background_start
        
        # Get link function from string
        link_func = getattr(shap.links, self.shap_params.linear_link)

        explainer_start = time.perf_counter()
        if self.shap_params.linear_use_shortcut:
            # Use shortcut: pass background data matrix directly
            # SHAP will automatically create an appropriate masker internally
            explainer = shap.LinearExplainer(
                model=self.model, 
                masker=background,  # Pass DataFrame/array directly as shortcut
                link=link_func,
            )
        else:
            # Create explicit masker based on configuration
            masker_class = getattr(shap.maskers, self.shap_params.linear_masker)
            masker = masker_class(data=background)
            
            explainer = shap.LinearExplainer(
                model=self.model, 
                masker=masker, 
                link=link_func,
                nsamples=self.shap_params.linear_nsamples,
            )
        self.timing_data["explainer_creation_time"] = time.perf_counter() - explainer_start

        # LinearExplainer returns explanation for positive class (index 1)
        shap_values_positive_class = explainer(self.X_test)

        # Ensure we are using the logit link, otherwise the sign symmetry won't hold
        assert link_func == shap.links.logit, \
            "Negating SHAP values to obtain the other class is only valid with link='logit' (log-odds space)."

        # Ensure base_values exist (required for correct negation)
        assert hasattr(shap_values_positive_class, "base_values") and shap_values_positive_class.base_values is not None, \
            "Expected base_values to be present in SHAP explanation."

        # Create negative class explanation by negating values
        shap_values_negative_class = copy.deepcopy(shap_values_positive_class)
        shap_values_negative_class.values = -shap_values_positive_class.values
        
        # The base value is the average model output over the background data
        shap_values_negative_class.base_values = np.asarray(shap_values_positive_class.base_values)

        # Assign based on class ordering
        if self.model.classes_[1] == self.pos_label:
            self.shap_values_fault = shap_values_positive_class
            self.shap_values_normal = shap_values_negative_class
        else:  # Here negative is fault and positive is normal
            self.shap_values_fault = shap_values_negative_class
            self.shap_values_normal = shap_values_positive_class

    def _compute_shap_values_kernel(self) -> None:
        """Compute SHAP values using KernelExplainer for MLP models.
        
        KernelExplainer works with any model type but is computationally expensive.
        Uses k-means sampling for background data to balance accuracy and performance.
        
        Documentation: https://shap.readthedocs.io/en/latest/generated/shap.KernelExplainer.html
        """
        background_start = time.perf_counter()
        background = self._get_background("kernel")
        self.timing_data["background_preparation_time"] = time.perf_counter() - background_start

        explainer_start = time.perf_counter()
        explainer = shap.KernelExplainer(
            model=self.model.predict_proba, 
            data=background,
            link=self.shap_params.kernel_link,
        )
        self.timing_data["explainer_creation_time"] = time.perf_counter() - explainer_start
        
        self.shap_values = explainer(self.X_test)

        # Get class indices and assign SHAP values for 3D array (samples x features x classes)
        fault_cls_idx, normal_cls_idx = self._get_class_indices()
        self.shap_values_fault = self.shap_values[..., fault_cls_idx]
        self.shap_values_normal = self.shap_values[..., normal_cls_idx]

    def _generate_waterfall_plots(self) -> None:
        """Generate waterfall plots for medoid, misclassification, and borderline samples.
        
        Creates organized directory structure and saves high-quality PNG plots.
        """
        if self.shap_values_fault is None or self.shap_values_normal is None:
            raise ValueError("SHAP values not computed. Call explain() first.")

        base_plots_dir = Path(__file__).parent / "plots" / "shap" / "waterfall"

        plot_dirs = {
            "medoid": base_plots_dir / "medoid",
            "conf_missclass": base_plots_dir / "conf_missclass",
            "borderline": base_plots_dir / "borderline",
        }

        # Create all directories
        for plot_dir in plot_dirs.values():
            plot_dir.mkdir(parents=True, exist_ok=True)

        self._generate_medoid_plots(plot_dirs["medoid"])
        self._generate_misclassification_plots(plot_dirs["conf_missclass"])
        self._generate_borderline_plots(plot_dirs["borderline"])

    def _save_waterfall_plot(
        self, shap_values: Any, filename: str, output_dir: Path
    ) -> None:
        """Save a SHAP waterfall plot to the specified directory.
        
        Args:
            shap_values: SHAP values for a single sample
            filename: Name of the output file (including .png extension)
            output_dir: Directory where the plot will be saved
        """
        shap.plots.waterfall(shap_values, max_display=MAX_DISPLAY, show=False)
        plot_path = output_dir / filename
        plt.savefig(plot_path, dpi=PLOT_DPI, bbox_inches=PLOT_BBOX_INCHES)
        plt.close()

    def _generate_medoid_plots(self, output_dir: Path) -> None:
        """Generate waterfall plots for medoid samples."""
        # For medoid samples, explain the class that matches the true class (consistent with LIME)
        medoid_plots = [
            (
                self.shap_values_fault[self.sample_selector.medoid_fault_idx],
                f"{self.model_name}_medoid_fault_{self.random_state}.png",
            ),
            (
                self.shap_values_normal[self.sample_selector.medoid_normal_idx],
                f"{self.model_name}_medoid_normal_{self.random_state}.png",
            ),
        ]

        for shap_values, filename in medoid_plots:
            self._save_waterfall_plot(shap_values, filename, output_dir)

    def _generate_misclassification_plots(self, output_dir: Path) -> None:
        """Generate waterfall plots for confident misclassification samples."""
        if (
            self.sample_selector.misclass_fault_idx is None
            and self.sample_selector.misclass_normal_idx is None
        ):
            print("⚠️  No misclassifications found - skipping plots")
            return

        # For misclassified samples, explain what the model predicted (consistent with LIME)
        misclass_plots = [
            (
                self.shap_values_normal[self.sample_selector.misclass_fault_idx],  # True fault, predicted normal
                f"{self.model_name}_conf_misclass_fault_{self.random_state}.png",
                self.sample_selector.misclass_fault_idx is not None,
            ),
            (
                self.shap_values_fault[self.sample_selector.misclass_normal_idx],  # True normal, predicted fault
                f"{self.model_name}_conf_misclass_normal_{self.random_state}.png",
                self.sample_selector.misclass_normal_idx is not None,
            ),
        ]

        for shap_values, filename, should_generate in misclass_plots:
            if should_generate:
                self._save_waterfall_plot(shap_values, filename, output_dir)

    def _generate_borderline_plots(self, output_dir: Path) -> None:
        """Generate waterfall plots for borderline samples."""
        if (
            self.sample_selector.borderline_fault_idx is None
            or self.sample_selector.borderline_normal_idx is None
        ):
            print("⚠️  No borderline samples found - skipping plots")
            return

        # For borderline samples, explain the true class (consistent with LIME)
        borderline_plots = [
            (
                self.shap_values_fault[self.sample_selector.borderline_fault_idx],
                f"{self.model_name}_borderline_fault_{self.random_state}.png",
            ),
            (
                self.shap_values_normal[self.sample_selector.borderline_normal_idx],
                f"{self.model_name}_borderline_normal_{self.random_state}.png",
            ),
        ]

        for shap_values, filename in borderline_plots:
            self._save_waterfall_plot(shap_values, filename, output_dir)
