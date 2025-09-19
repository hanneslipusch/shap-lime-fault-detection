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

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from lime.lime_tabular import LimeTabularExplainer
from scipy.stats import spearmanr

from .sample_selector import SampleSelector

PLOT_DPI = 300
PLOT_BBOX_INCHES = "tight"


@dataclass
class LIMEParameters:
    """Configuration parameters for LIME explanations optimized for fault detection."""
    
    # Core explainer configuration
    mode: str = "classification"
    discretize_continuous: bool = True
    sample_around_instance: bool = True

    # Explanation generation
    num_features: int = 22
    num_samples: int = 5000
    top_labels: int | None = None
    distance_metric: str = "euclidean"
    feature_selection: str = "auto"
    verbose: bool = False
    
    # Kernel width optimization
    kernel_width_candidates: list[float] = field(
        default_factory=lambda: [2.0, 2.33, 2.67, 3.0, 3.33, 3.67, 4.0, 4.33, 4.67, 5.0]
    )

    # Stability evaluation
    stability_runs: int = 10
    fidelity_weight: float = 0.7
    stability_weight: float = 0.3


@dataclass
class OptimalKernelWidths:
    """Optimized kernel widths for each sample type, computed via fidelity-stability analysis."""
    medoid_normal: float
    medoid_fault: float
    borderline_normal: float
    borderline_fault: float
    misclass_normal: float
    misclass_fault: float


class LIMEExplainer:
    """LIME-based explainer with adaptive kernel width optimization.
    
    Automatically optimizes LIME kernel widths for each sample type using
    a combined fidelity-stability score to ensure reliable explanations.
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
        """Initialize LIME explainer with model and samples.
        
        Args:
            model: Trained classifier with predict() and predict_proba() methods
            model_name: Model identifier for tracking
            sample_selector: Pre-computed sample selection for explanations
            random_state: Random seed for reproducible explanations
            pos_label: Label representing fault class
            neg_label: Label representing normal operation class
        """
        self.model = model
        self.model_name = model_name
        self.sample_selector = sample_selector
        self.lime_params = LIMEParameters()
        self.random_state = random_state
        self.pos_label = pos_label
        self.neg_label = neg_label

        # Data access through sample selector
        self.X_train = sample_selector.X_train
        self.X_test = sample_selector.X_test
        self.y_train = sample_selector.y_train
        self.y_test = sample_selector.y_test

        # Optimization results
        self.optimal_widths: OptimalKernelWidths | None = None

        # Performance tracking
        self.timing_data: dict[str, Any] = {
            "total_time": 0.0,
            "kernel_optimization_time": 0.0,
            "optimization_details": {},
            "explanation_generation_time": 0.0,
            "samples": {},
        }

        # Generated explanations
        self.exp_medoid_normal: Any | None = None
        self.exp_medoid_fault: Any | None = None
        self.exp_borderline_normal: Any | None = None
        self.exp_borderline_fault: Any | None = None
        self.exp_misclass_normal: Any | None = None
        self.exp_misclass_fault: Any | None = None

    def _get_target_label_for_sample_type(self, sample_type: str) -> int:
        """Get explanation target label for each sample type.
        
        Strategy:
        - Medoid/Borderline: Explain the true class (understand correct decisions)
        - Misclassified: Explain the predicted class (understand wrong decisions)
        """
        label_mapping = {
            "medoid_normal": self.neg_label,
            "medoid_fault": self.pos_label,
            "borderline_normal": self.neg_label,
            "borderline_fault": self.pos_label,
            "misclass_normal": self.pos_label,  # Why predicted fault (incorrect)
            "misclass_fault": self.neg_label,   # Why predicted normal (incorrect)
        }
        
        if sample_type not in label_mapping:
            raise ValueError(f"Unknown sample type: {sample_type}")
        
        return label_mapping[sample_type]


    def explain(self, plots: bool = False) -> None:
        """Generate LIME explanations for all sample types.
        
        Performs kernel width optimization followed by explanation generation
        for medoid, borderline, and misclassified samples.
        
        Args:
            plots: Whether to generate and save explanation plots (currently unused)
        """
        start_time = time.perf_counter()
        
        print(f"🔍 Optimizing LIME kernel widths for {self.model_name}...")
        optimization_start = time.perf_counter()
        self.optimal_widths = self._optimize_kernel_widths()
        self.timing_data["kernel_optimization_time"] = time.perf_counter() - optimization_start
        self._print_optimization_summary()
        
        feature_names = list(self.X_train.columns)

        def _predict_proba_df(X: np.ndarray) -> np.ndarray:
            """Adapter function to convert numpy arrays back to DataFrames for model prediction."""
            # LIME passes a 2D np.ndarray; wrap it back to a DataFrame
            X_df = pd.DataFrame(X, columns=feature_names)
            return self.model.predict_proba(X_df)

        # Define all explanations to generate with their optimal kernel widths
        explanations_to_generate = [
            ("exp_medoid_normal", self.sample_selector.medoid_normal_sample, self.optimal_widths.medoid_normal),
            ("exp_medoid_fault", self.sample_selector.medoid_fault_sample, self.optimal_widths.medoid_fault),
            ("exp_borderline_normal", self.sample_selector.borderline_normal_sample, self.optimal_widths.borderline_normal),
            ("exp_borderline_fault", self.sample_selector.borderline_fault_sample, self.optimal_widths.borderline_fault),
            ("exp_misclass_normal", self.sample_selector.misclass_normal_sample, self.optimal_widths.misclass_normal),
            ("exp_misclass_fault", self.sample_selector.misclass_fault_sample, self.optimal_widths.misclass_fault),
        ]

        # Generate explanations for all sample types with their optimal kernel widths
        explanation_start = time.perf_counter()
        for attr_name, sample, kernel_width in explanations_to_generate:
            if sample is None:
                raise ValueError(f"Sample {attr_name.replace('exp_', '')} is None. All samples must be available for explanation generation.")
            
            sample_start = time.perf_counter()
            explainer = self._create_explainer(feature_names, kernel_width)
            explanation = self._explain_sample(explainer, sample, _predict_proba_df)
            setattr(self, attr_name, explanation)
            
            # Store individual sample timing
            sample_type = attr_name.replace('exp_', '')
            self.timing_data["samples"][sample_type] = time.perf_counter() - sample_start

        self.timing_data["explanation_generation_time"] = time.perf_counter() - explanation_start
        self.timing_data["total_time"] = time.perf_counter() - start_time

        print(f"✅ LIME explanations completed for {self.model_name}")

        if plots:
            self._generate_plots()

    def _optimize_kernel_widths(self) -> OptimalKernelWidths:
        """Optimize kernel width for each sample type using combined fidelity and stability scores."""
        # Use kernel width candidates from parameters
        candidates = self.lime_params.kernel_width_candidates
        
        # Sample types and their corresponding samples
        sample_types = [
            ("medoid_normal", self.sample_selector.medoid_normal_sample),
            ("medoid_fault", self.sample_selector.medoid_fault_sample),
            ("borderline_normal", self.sample_selector.borderline_normal_sample),
            ("borderline_fault", self.sample_selector.borderline_fault_sample),
            ("misclass_normal", self.sample_selector.misclass_normal_sample),
            ("misclass_fault", self.sample_selector.misclass_fault_sample),
        ]
        
        optimal_widths = {}
        fidelity_scores = {}
        stability_scores = {}
        
        for sample_type, sample in sample_types:
            if sample is None:
                raise ValueError(f"Sample {sample_type} is None. All sample types must be available for kernel width optimization.")
            
            sample_opt_start = time.perf_counter()
            optimal_width, best_combined_score, best_fidelity, best_stability = self._find_optimal_kernel_width(sample, candidates, sample_type)
            self.timing_data["optimization_details"][sample_type] = time.perf_counter() - sample_opt_start
            
            optimal_widths[sample_type] = optimal_width
            fidelity_scores[sample_type] = best_fidelity
            stability_scores[sample_type] = best_stability
        
        # Store scores for summary
        self._fidelity_scores = fidelity_scores
        self._stability_scores = stability_scores
        
        return OptimalKernelWidths(
            medoid_normal=optimal_widths["medoid_normal"],
            medoid_fault=optimal_widths["medoid_fault"],
            borderline_normal=optimal_widths["borderline_normal"],
            borderline_fault=optimal_widths["borderline_fault"],
            misclass_normal=optimal_widths["misclass_normal"],
            misclass_fault=optimal_widths["misclass_fault"],
        )
    
    def _compute_stability_score(self, sample: pd.Series, kernel_width: float, sample_type: str) -> float:
        """Compute stability by comparing explanations across different random seeds."""
        feature_names = list(self.X_train.columns)
        target_label = self._get_target_label_for_sample_type(sample_type)
        
        def _predict_proba_df(X: np.ndarray) -> np.ndarray:
            X_df = pd.DataFrame(X, columns=feature_names)
            return self.model.predict_proba(X_df)
        
        explanations = []
        for i in range(self.lime_params.stability_runs):
            explainer = self._create_explainer(
                feature_names, kernel_width, 
                seed=self.random_state + i
            )
            explanation = self._explain_sample_single_label(explainer, sample, _predict_proba_df, target_label)
            # Use the correct target label for this sample type
            feature_importances = dict(explanation.as_list(label=target_label))
            explanations.append(feature_importances)
        
        # Compute pairwise correlations
        correlations = []
        for i in range(len(explanations)):
            for j in range(i + 1, len(explanations)):
                common_features = set(explanations[i].keys()) & set(explanations[j].keys())
                if len(common_features) >= 3:
                    values_i = [explanations[i][f] for f in common_features]
                    values_j = [explanations[j][f] for f in common_features]
                    corr, _ = spearmanr(values_i, values_j)
                    if not np.isnan(corr):
                        correlations.append(max(0, corr))
        
        return np.mean(correlations) if correlations else 0.0

    def _find_optimal_kernel_width(self, sample: pd.Series, candidates: list[float], sample_type: str) -> tuple[float, float, float, float]:
        """Find optimal kernel width using combined fidelity and stability score."""
        best_width = candidates[0]
        best_combined_score = -1
        best_fidelity = 0.0
        best_stability = 0.0
        
        # Get the correct target label for this sample type
        target_label = self._get_target_label_for_sample_type(sample_type)
        
        # Prepare background data for LIME
        feature_names = list(self.X_train.columns)
        
        def _predict_proba_df(X: np.ndarray) -> np.ndarray:
            X_df = pd.DataFrame(X, columns=feature_names)
            return self.model.predict_proba(X_df)
        
        for width in candidates:
            # Compute fidelity using single-label explanation with the correct target label
            explainer = self._create_explainer(feature_names, width)
            explanation = self._explain_sample_single_label(explainer, sample, _predict_proba_df, target_label)
            fidelity = explanation.score
            
            # Compute stability using the same target label
            stability = self._compute_stability_score(sample, width, sample_type)
            
            # Combined score using configured weights
            combined_score = (self.lime_params.fidelity_weight * fidelity + 
                            self.lime_params.stability_weight * stability)
            
            if combined_score > best_combined_score:
                best_combined_score = combined_score
                best_width = width
                best_fidelity = fidelity
                best_stability = stability
        
        return best_width, best_combined_score, best_fidelity, best_stability
    
    def _print_optimization_summary(self) -> None:
        """Print optimization results summary."""
        if not self.optimal_widths:
            return
            
        print(f"✅ LIME optimization results (fidelity weight: {self.lime_params.fidelity_weight}, stability weight: {self.lime_params.stability_weight}):")
        print(f"   Representative Normal: width={self.optimal_widths.medoid_normal}, fidelity={self._fidelity_scores.get('medoid_normal', 0):.3f}, stability={self._stability_scores.get('medoid_normal', 0):.3f}")
        print(f"   Representative Fault: width={self.optimal_widths.medoid_fault}, fidelity={self._fidelity_scores.get('medoid_fault', 0):.3f}, stability={self._stability_scores.get('medoid_fault', 0):.3f}")
        print(f"   Borderline Normal: width={self.optimal_widths.borderline_normal}, fidelity={self._fidelity_scores.get('borderline_normal', 0):.3f}, stability={self._stability_scores.get('borderline_normal', 0):.3f}")
        print(f"   Borderline Fault: width={self.optimal_widths.borderline_fault}, fidelity={self._fidelity_scores.get('borderline_fault', 0):.3f}, stability={self._stability_scores.get('borderline_fault', 0):.3f}")
        print(f"   Misclassified Normal: width={self.optimal_widths.misclass_normal}, fidelity={self._fidelity_scores.get('misclass_normal', 0):.3f}, stability={self._stability_scores.get('misclass_normal', 0):.3f}")
        print(f"   Misclassified Fault: width={self.optimal_widths.misclass_fault}, fidelity={self._fidelity_scores.get('misclass_fault', 0):.3f}, stability={self._stability_scores.get('misclass_fault', 0):.3f}")

    def _create_explainer(
        self, 
        feature_names: list[str], 
        kernel_width: float,
        seed: int | None = None
    ) -> LimeTabularExplainer:
        """Create a LIME explainer with specified kernel width."""
        random_state = seed if seed is not None else self.random_state

        return LimeTabularExplainer(
            training_data=self.X_train.values,
            feature_names=feature_names,
            class_names=self.model.classes_,
            mode=self.lime_params.mode,
            random_state=random_state,
            kernel_width=kernel_width,
            discretize_continuous=self.lime_params.discretize_continuous,
            sample_around_instance=self.lime_params.sample_around_instance,
            feature_selection=self.lime_params.feature_selection,
            verbose=self.lime_params.verbose,
        )
    
    def _explain_sample(
        self, explainer: LimeTabularExplainer, sample: pd.Series, predict_fn: Any
    ) -> Any:
        """Generate LIME explanation for a single sample."""
        # For fault detection, we want to explain both classes to understand the model's reasoning
        model_classes = tuple(self.model.classes_)
        
        # https://lime-ml.readthedocs.io/en/latest/lime.html#lime.lime_tabular.LimeTabularExplainer.explain_instance
        explanation = explainer.explain_instance(
            data_row=sample.values,
            predict_fn=predict_fn,
            labels=model_classes,  # Explain both classes: (-1, 1)
            num_features=self.lime_params.num_features,
            num_samples=self.lime_params.num_samples,
            top_labels=self.lime_params.top_labels,
            distance_metric=self.lime_params.distance_metric
        )
        
        return explanation

    def _explain_sample_single_label(
        self, explainer: LimeTabularExplainer, sample: pd.Series, predict_fn: Any, target_label: int
    ) -> Any:
        """Generate LIME explanation for a single sample focusing on one specific label.
        
        This method is used for kernel width optimization where we need the fidelity score
        for a specific label, not the last processed label from multi-label explanation.
        """
        explanation = explainer.explain_instance(
            data_row=sample.values,
            predict_fn=predict_fn,
            labels=[target_label],  # Explain only the target label
            num_features=self.lime_params.num_features,
            num_samples=self.lime_params.num_samples,
            top_labels=self.lime_params.top_labels,
            distance_metric=self.lime_params.distance_metric
        )
        
        return explanation

    def _generate_plots(self) -> None:
        """Generate all LIME explanation plots."""
        # Define all explanations that should exist
        explanations_to_check = [
            ("medoid normal", self.exp_medoid_normal),
            ("medoid fault", self.exp_medoid_fault),
            ("borderline normal", self.exp_borderline_normal),
            ("borderline fault", self.exp_borderline_fault),
            ("misclassified normal", self.exp_misclass_normal),
            ("misclassified fault", self.exp_misclass_fault),
        ]

        # Check which explanations exist
        existing_explanations = [
            (desc, exp) for desc, exp in explanations_to_check if exp is not None
        ]
        
        if not existing_explanations:
            print("⚠️  No explanations available for plotting")
            return

        base_plots_dir = Path(__file__).parent / "plots" / "lime"

        plot_dirs = {
            "medoid": base_plots_dir / "medoid",
            "conf_missclass": base_plots_dir / "conf_missclass",
            "borderline": base_plots_dir / "borderline",
        }

        # Create all directories
        for plot_dir in plot_dirs.values():
            plot_dir.mkdir(parents=True, exist_ok=True)

        self._generate_medoid_plots(plot_dirs["medoid"])
        self._generate_conf_missclass_plots(plot_dirs["conf_missclass"])
        self._generate_borderline_plots(plot_dirs["borderline"])

    def _save_explanation_plot(
        self, explanation: Any, filename: str, output_dir: Path, target_class: int
    ) -> None:
        """Helper method to save a LIME explanation plot for the specified class."""
        # Check if the target class is available in the explanation
        if target_class not in explanation.available_labels():
            raise ValueError(
                f"Target class label {target_class} not available in LIME explanation. "
                f"Available labels: {explanation.available_labels()}"
            )
        
        # Generate the plot
        explanation.as_pyplot_figure(label=target_class)
        
        # LIME always shows "Local explanation for class 1" 
        # regardless of the actual label parameter. We fix the title manually.
        # Also include the fidelity score in the title
        fidelity_score = explanation.score
        correct_title = f"Local explanation for class {target_class} (Fidelity: {fidelity_score:.3f})"
        plt.title(correct_title)
        
        plt.tight_layout()
        plot_path = output_dir / filename
        plt.savefig(plot_path, dpi=PLOT_DPI, bbox_inches=PLOT_BBOX_INCHES)
        plt.close()

    def _generate_medoid_plots(self, output_dir: Path) -> None:
        """Generate LIME plots for medoid samples."""
        # For medoid samples, explain the class the model predicted (which should match the true class)
        medoid_plots = [
            (
                "medoid fault",
                self.exp_medoid_fault,
                f"{self.model_name}_medoid_fault_{self.random_state}.png",
                self._get_target_label_for_sample_type("medoid_fault"),
            ),
            (
                "medoid normal", 
                self.exp_medoid_normal,
                f"{self.model_name}_medoid_normal_{self.random_state}.png",
                self._get_target_label_for_sample_type("medoid_normal"),
            ),
        ]

        for description, explanation, filename, target_class in medoid_plots:
            if explanation is not None:
                self._save_explanation_plot(explanation, filename, output_dir, target_class)

    def _generate_conf_missclass_plots(self, output_dir: Path) -> None:
        """Generate LIME plots for confident misclassification samples."""
        if (
            self.exp_misclass_fault is None
            and self.exp_misclass_normal is None
        ):
            print("⚠️  No misclassifications found - skipping plots")
            return

        # For misclassified samples, explain what the model actually predicted (not the true class)
        misclass_plots = [
            (
                "misclassified fault",
                self.exp_misclass_fault,
                f"{self.model_name}_conf_misclass_fault_{self.random_state}.png",
                self._get_target_label_for_sample_type("misclass_fault"),
            ),
            (
                "misclassified normal",
                self.exp_misclass_normal,
                f"{self.model_name}_conf_misclass_normal_{self.random_state}.png",
                self._get_target_label_for_sample_type("misclass_normal"),
            ),
        ]

        for description, explanation, filename, target_class in misclass_plots:
            if explanation is not None:
                self._save_explanation_plot(explanation, filename, output_dir, target_class)

    def _generate_borderline_plots(self, output_dir: Path) -> None:
        """Generate LIME plots for borderline samples."""
        if (
            self.exp_borderline_fault is None
            and self.exp_borderline_normal is None
        ):
            print("⚠️  No borderline samples found - skipping plots")
            return

        # For borderline samples, explain the true class since they are correctly classified
        # but close to the decision boundary
        
        borderline_plots = [
            (
                "borderline fault",
                self.exp_borderline_fault,
                f"{self.model_name}_borderline_fault_{self.random_state}.png",
                self._get_target_label_for_sample_type("borderline_fault"),
            ),
            (
                "borderline normal",
                self.exp_borderline_normal,
                f"{self.model_name}_borderline_normal_{self.random_state}.png", 
                self._get_target_label_for_sample_type("borderline_normal"),
            ),
        ]

        for description, explanation, filename, target_class in borderline_plots:
            if explanation is not None:
                self._save_explanation_plot(explanation, filename, output_dir, target_class)
