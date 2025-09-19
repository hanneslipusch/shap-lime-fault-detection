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

from typing import Any
import numpy as np
import pandas as pd
from sklearn.metrics import pairwise_distances


class SampleSelector:
    """Centralized sample selection for local XAI explanations.
    
    Computes representative samples for three explanation strategies:
    - Medoid: Most representative instance of each class (fault detection focus)
    - Borderline: Instances near decision boundary (uncertainty analysis)
    - Misclassified: Most confident incorrect predictions (error analysis)
    """
    
    def __init__(
        self, 
        model: Any,
        X_train: pd.DataFrame, 
        y_train: np.ndarray, 
        X_test: pd.DataFrame, 
        y_test: np.ndarray, 
        pos_label: int = -1,  # fault detected
        neg_label: int = 1,   # normal operation
    ) -> None:
        """Initialize sample selector and compute all sample indices.
        
        Args:
            model: Trained classifier with predict() and predict_proba() methods
            X_train: Training features 
            y_train: Training labels
            X_test: Test features
            y_test: Test labels  
            pos_label: Label representing fault class
            neg_label: Label representing normal operation class
        """
        self.model = model
        self.X_train = X_train
        self.y_train = y_train
        self.X_test = X_test
        self.y_test = y_test
        self.pos_label = pos_label
        self.neg_label = neg_label
        
        self._compute_all_samples()
        self.validate_indices()
        self._print_sample_summary()
    
    def _print_sample_summary(self) -> None:
        """Print a concise summary of selected samples."""
        fault_count = len(np.where(self.y_test == self.pos_label)[0])
        normal_count = len(np.where(self.y_test == self.neg_label)[0])
        
        y_pred = self.model.predict(self.X_test)
        false_neg = len(np.where((self.y_test == self.pos_label) & (y_pred == self.neg_label))[0])
        false_pos = len(np.where((self.y_test == self.neg_label) & (y_pred == self.pos_label))[0])
        
        print(f"📊 Sample selection: {fault_count} fault, {normal_count} normal | Wrong predictions: {false_neg} FN, {false_pos} FP")
    
    def _compute_all_samples(self) -> None:
        """Compute sample indices and extract corresponding data for all selection strategies."""
        # Medoid samples: most representative of each class
        self.medoid_fault_idx, self.medoid_normal_idx = self._medoid_indices()
        self.medoid_fault_sample = self.X_test.iloc[self.medoid_fault_idx]
        self.medoid_normal_sample = self.X_test.iloc[self.medoid_normal_idx]
        
        # Misclassified samples: most confident incorrect predictions
        self.misclass_fault_idx, self.misclass_normal_idx = self._confident_misclassification_indices()
        self.misclass_fault_sample = self.X_test.iloc[self.misclass_fault_idx]
        self.misclass_normal_sample = self.X_test.iloc[self.misclass_normal_idx]
        
        # Borderline samples: closest to decision boundary
        self.borderline_fault_idx, self.borderline_normal_idx = self._borderline_indices()
        self.borderline_fault_sample = self.X_test.iloc[self.borderline_fault_idx]
        self.borderline_normal_sample = self.X_test.iloc[self.borderline_normal_idx]
    
    def _medoid_indices(self) -> tuple[int, int]:
        """Compute medoid indices for fault and normal classes.
        
        Medoid is the sample that minimizes sum of distances to all other samples
        in its class, providing the most representative instance.
        """
        fault_indices = np.where(self.y_test == self.pos_label)[0]
        normal_indices = np.where(self.y_test == self.neg_label)[0]

        if len(fault_indices) == 0 or len(normal_indices) == 0:
            raise ValueError("Missing samples for fault or normal class")
        
        # Find fault medoid
        fault_subset = self.X_test.iloc[fault_indices]
        fault_distances = pairwise_distances(fault_subset, metric="euclidean")
        fault_medoid_local = np.argmin(fault_distances.sum(axis=1))
        fault_idx = fault_indices[fault_medoid_local]
        
        # Find normal medoid  
        normal_subset = self.X_test.iloc[normal_indices]
        normal_distances = pairwise_distances(normal_subset, metric="euclidean")
        normal_medoid_local = np.argmin(normal_distances.sum(axis=1))
        normal_idx = normal_indices[normal_medoid_local]
        
        return fault_idx, normal_idx
    
    def _confident_misclassification_indices(self) -> tuple[int, int]:
        """Find most confident misclassifications for error analysis.
        
        Returns samples where the model made wrong predictions with highest confidence,
        useful for understanding systematic model failures.
        """
        y_pred = self.model.predict(self.X_test)
        
        false_negatives = np.where((self.y_test == self.pos_label) & (y_pred == self.neg_label))[0]
        false_positives = np.where((self.y_test == self.neg_label) & (y_pred == self.pos_label))[0]
        
        if len(false_negatives) == 0:
            raise ValueError("No false negatives found - perfect fault detection")
        if len(false_positives) == 0:
            raise ValueError("No false positives found - perfect normal classification")
        
        # Most confident false negative (fault predicted as normal)
        fn_probabilities = self.model.predict_proba(self.X_test.iloc[false_negatives])
        normal_class_idx = list(self.model.classes_).index(self.neg_label)
        most_confident_fn = np.argmax(fn_probabilities[:, normal_class_idx])
        fault_idx = false_negatives[most_confident_fn]
        
        # Most confident false positive (normal predicted as fault)
        fp_probabilities = self.model.predict_proba(self.X_test.iloc[false_positives])
        fault_class_idx = list(self.model.classes_).index(self.pos_label)
        most_confident_fp = np.argmax(fp_probabilities[:, fault_class_idx])
        normal_idx = false_positives[most_confident_fp]
        
        return fault_idx, normal_idx
    
    def _borderline_indices(self) -> tuple[int, int]:
        """Find samples closest to decision boundary for uncertainty analysis.
        
        Identifies correctly classified samples with prediction probabilities
        nearest to 0.5, indicating maximum model uncertainty.
        """
        fault_indices = np.where(self.y_test == self.pos_label)[0]
        normal_indices = np.where(self.y_test == self.neg_label)[0]

        if len(fault_indices) == 0 or len(normal_indices) == 0:
            raise ValueError("Missing samples for fault or normal class")
        
        probabilities = self.model.predict_proba(self.X_test)
        fault_class_idx = list(self.model.classes_).index(self.pos_label)
        
        # Find fault sample closest to decision boundary
        fault_probabilities = probabilities[fault_indices, fault_class_idx]
        borderline_fault_local = np.argmin(np.abs(fault_probabilities - 0.5))
        fault_idx = fault_indices[borderline_fault_local]
        
        # Find normal sample closest to decision boundary
        normal_probabilities = probabilities[normal_indices, fault_class_idx]
        borderline_normal_local = np.argmin(np.abs(normal_probabilities - 0.5))
        normal_idx = normal_indices[borderline_normal_local]
        
        # Warn if samples are not truly borderline
        fault_prob = fault_probabilities[borderline_fault_local]
        normal_prob = normal_probabilities[borderline_normal_local]
        
        if fault_prob < 0.1 or fault_prob > 0.9:
            print(f"Warning: Fault sample probability {fault_prob:.3f} is far from boundary")
        if normal_prob < 0.1 or normal_prob > 0.9:
            print(f"Warning: Normal sample probability {normal_prob:.3f} is far from boundary")
        
        return fault_idx, normal_idx
    
    def validate_indices(self) -> None:
        """Validate that all sample indices are computed and within valid range."""
        required_indices = [
            self.medoid_fault_idx, self.medoid_normal_idx,
            self.misclass_fault_idx, self.misclass_normal_idx,
            self.borderline_fault_idx, self.borderline_normal_idx,
        ]
        
        if any(idx is None for idx in required_indices):
            raise ValueError("Sample index computation incomplete")
        
        max_idx = len(self.X_test) - 1
        if any(idx < 0 or idx > max_idx for idx in required_indices):
            raise ValueError("Sample indices out of valid range")
        
