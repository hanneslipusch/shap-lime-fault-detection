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

import os
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import warnings

# Image processing
from PIL import Image
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.gridspec import GridSpec

# Suppress matplotlib warnings
warnings.filterwarnings("ignore", category=UserWarning, module="matplotlib")


class PlotLoader:
    """Handles loading and preprocessing of PNG plot images."""
    
    def __init__(self, plots_dir: Path):
        self.plots_dir = plots_dir
        self.target_size = (700, 500)  # Smaller size to fit better in reduced figure
        
    def load_plot(self, plot_path: Path) -> Optional[np.ndarray]:
        """Load a PNG plot and resize it to standard dimensions while preserving aspect ratio."""
        try:
            if not plot_path.exists():
                return None
                
            img = Image.open(plot_path)
            
            # Calculate aspect ratio and resize accordingly to prevent distortion
            original_width, original_height = img.size
            target_width, target_height = self.target_size
            
            # Calculate scaling factors
            width_ratio = target_width / original_width
            height_ratio = target_height / original_height
            
            # Use the smaller ratio to maintain aspect ratio
            scale_ratio = min(width_ratio, height_ratio)
            
            new_width = int(original_width * scale_ratio)
            new_height = int(original_height * scale_ratio)
            
            img = img.resize((new_width, new_height), Image.Resampling.LANCZOS)
            
            # Create a canvas of target size and paste the resized image centered
            canvas = Image.new('RGB', self.target_size, (255, 255, 255))
            paste_x = (target_width - new_width) // 2
            paste_y = (target_height - new_height) // 2
            canvas.paste(img, (paste_x, paste_y))
            
            return np.array(canvas)
            
        except Exception as e:
            print(f"Warning: Could not load {plot_path}: {e}")
            return None
    
    def create_placeholder_plot(self, text: str = "Plot Not Found") -> np.ndarray:
        """Create a placeholder image when a plot is missing."""
        # Create a simple placeholder with text
        fig, ax = plt.subplots(figsize=(8, 6))
        ax.text(0.5, 0.5, text, ha='center', va='center', 
                transform=ax.transAxes, fontsize=14, 
                bbox=dict(boxstyle="round,pad=0.3", facecolor="lightgray"))
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.axis('off')
        
        # Convert to numpy array
        fig.canvas.draw()
        img_array = np.frombuffer(fig.canvas.tostring_rgb(), dtype=np.uint8)
        img_array = img_array.reshape(fig.canvas.get_width_height()[::-1] + (3,))
        plt.close(fig)
        
        return img_array


class DashboardComposer:
    """Creates grid layouts and composes final dashboard images."""
    
    def __init__(self, output_dir: Path):
        self.output_dir = output_dir
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Model order for consistent layout
        self.models = ['lr100', 'lr1000', 'dt', 'rf', 'mlp']
        
        # Sample type mapping for better titles
        self.sample_type_titles = {
            'medoid_normal': 'Medoid - Normal',
            'medoid_fault': 'Medoid - Fault',
            'borderline_normal': 'Borderline - Normal',
            'borderline_fault': 'Borderline - Fault',
            'conf_misclass_normal': 'Misclassified - Normal',
            'conf_misclass_fault': 'Misclassified - Fault'
        }
    
    def create_sample_type_dashboard(self, 
                                   sample_type: str, 
                                   plots_data: Dict[str, Dict[str, np.ndarray]]) -> str:
        """Create a dashboard for one sample type showing all models."""
        
        # Create figure with 5 rows (models) and 2 columns (SHAP, LIME)
        # Use smaller figure size to reduce spacing
        fig = plt.figure(figsize=(12, 20))
        gs = GridSpec(5, 2, figure=fig, hspace=0.05, wspace=0.02, top=0.92, bottom=0.05, left=0.08, right=0.95)
        
        # Add main title - position it closer to plots
        title = self.sample_type_titles.get(sample_type, sample_type.replace('_', ' ').title())
        fig.suptitle(f"{title}\nSHAP vs LIME", fontsize=18, y=0.96)
        
        # Create grid of plots
        for row_idx, model in enumerate(self.models):
            # Get plots for this model
            model_plots = plots_data.get(model, {})
            shap_plot = model_plots.get('shap')
            lime_plot = model_plots.get('lime')
            
            # SHAP plot (left column)
            ax_shap = fig.add_subplot(gs[row_idx, 0])
            if shap_plot is not None:
                ax_shap.imshow(shap_plot)
            else:
                ax_shap.text(0.5, 0.5, f"{model.upper()}\nSHAP Plot Not Found", 
                            ha='center', va='center', transform=ax_shap.transAxes,
                            fontsize=12, bbox=dict(boxstyle="round,pad=0.3", facecolor="lightcoral"))
            ax_shap.axis('off')
            
            # LIME plot (right column)
            ax_lime = fig.add_subplot(gs[row_idx, 1])
            if lime_plot is not None:
                ax_lime.imshow(lime_plot)
            else:
                ax_lime.text(0.5, 0.5, f"{model.upper()}\nLIME Plot Not Found", 
                            ha='center', va='center', transform=ax_lime.transAxes,
                            fontsize=12, bbox=dict(boxstyle="round,pad=0.3", facecolor="lightcoral"))
            ax_lime.axis('off')
            
            # Add row label - position to align with plot centers
            # Use GridSpec coordinates for proper alignment and position closer to plots
            row_center = gs[row_idx, 0].get_position(fig).y0 + (gs[row_idx, 0].get_position(fig).y1 - gs[row_idx, 0].get_position(fig).y0) / 2
            # Position label just to the left of the leftmost plot
            label_x = gs[row_idx, 0].get_position(fig).x0 - 0.02
            fig.text(label_x, row_center, f"{model.upper()}", 
                    fontsize=14, fontweight='bold', rotation=90, 
                    ha='center', va='center')
        
        # Column labels removed for cleaner appearance
        
        # Save dashboard
        output_path = self.output_dir / f"{sample_type}_dashboard.png"
        plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
        plt.close()
        
        return str(output_path)
    
    def create_summary_dashboard(self, all_dashboards: Dict[str, str]) -> str:
        """Create a summary dashboard showing all sample types."""

        # Filter to only include the 6 sample type dashboards
        sample_dashboards = {
            k: v for k, v in all_dashboards.items() 
            if k in self.sample_type_titles
        }
        
        # Define a specific order for the dashboard layout
        display_order = [
            'medoid_normal', 'medoid_fault',
            'borderline_normal', 'borderline_fault',
            'conf_misclass_normal', 'conf_misclass_fault'
        ]
        
        # Filter and sort the available dashboards according to the desired order
        sorted_sample_types = [st for st in display_order if st in sample_dashboards]
        
        n_types = len(sorted_sample_types)
        if n_types == 0:
            # This part can be improved by creating a placeholder image
            print("Warning: No sample dashboards found to generate the overview.")
            return ""

        # Layout: 3 rows, 2 columns
        nrows, ncols = 3, 2

        # Adjust figure size to better match aspect ratio of dashboard images (approx 12:20 or 3:5)
        # (2 columns * 12 width) = 24, (3 rows * 20 height) = 60. Let's scale this down.
        # A figsize of (16, 24) gives a similar aspect ratio.
        fig, axes = plt.subplots(nrows, ncols, figsize=(16, 24))
        
        # Adjust spacing: hspace for vertical gap, wspace for horizontal.
        # top moves the plots down from the top edge, making space for the suptitle.
        fig.subplots_adjust(hspace=0.2, wspace=-0.55, top=0.92)
        
        fig.suptitle(
            "Explanations Across All Models\nSHAP vs LIME",
            fontsize=24,
            fontweight='bold',
            y=0.98,  # Position title slightly higher
            x=0.5,   # Center the title horizontally
            ha='center',  # Explicitly center align
        )

        axes_flat = axes.flatten()

        for idx, sample_type in enumerate(sorted_sample_types):
            ax = axes_flat[idx]
            dashboard_path = Path(sample_dashboards[sample_type])

            if dashboard_path.exists():
                img = Image.open(dashboard_path)
                ax.imshow(img)
                ax.set_title(
                    self.sample_type_titles.get(sample_type, sample_type.replace("_", " ").title()),
                    fontsize=20,
                    fontweight="bold",
                    pad=10, # Add padding to title
                )
            else:
                ax.text(
                    0.5,
                    0.5,
                    f"{sample_type.replace('_', ' ').title()}\nDashboard Not Found",
                    ha="center",
                    va="center",
                    transform=ax.transAxes,
                    fontsize=14,
                    bbox=dict(boxstyle="round,pad=0.5", facecolor="lightcoral"),
                )
            ax.axis("off")

        # Hide any unused subplots if the number of dashboards is less than grid size
        for i in range(n_types, len(axes_flat)):
            axes_flat[i].axis("off")

        output_path = self.output_dir / "complete_overview_dashboard.png"
        # Use high DPI for sharpness
        plt.savefig(output_path, dpi=300, bbox_inches="tight", facecolor="white")
        plt.close(fig)

        return str(output_path)


class PlotAggregator:
    """Orchestrates the entire dashboard generation process."""
    
    def __init__(self, plots_dir: Path, output_dir: Path):
        self.plots_dir = plots_dir
        self.output_dir = output_dir
        
        self.plot_loader = PlotLoader(plots_dir)
        self.dashboard_composer = DashboardComposer(output_dir)
        
        # Define sample types and their directory mappings
        self.sample_types = {
            'medoid_normal': 'medoid',
            'medoid_fault': 'medoid', 
            'borderline_normal': 'borderline',
            'borderline_fault': 'borderline',
            'conf_misclass_normal': 'conf_missclass',
            'conf_misclass_fault': 'conf_missclass'
        }
        
        # Model names for file matching
        self.models = ['lr100', 'lr1000', 'dt', 'rf', 'mlp']
        
    def find_plot_paths(self) -> Dict[str, Dict[str, Dict[str, Path]]]:
        """Find all plot file paths organized by sample type, model, and method."""
        
        plot_paths = {}
        
        for sample_type, subdir in self.sample_types.items():
            plot_paths[sample_type] = {}
            
            for model in self.models:
                plot_paths[sample_type][model] = {}
                
                # SHAP plot path
                shap_dir = self.plots_dir / 'shap' / 'waterfall' / subdir
                if sample_type.endswith('_normal'):
                    shap_filename = f"{model}_medoid_normal_42.png" if 'medoid' in subdir else \
                                  f"{model}_borderline_normal_42.png" if 'borderline' in subdir else \
                                  f"{model}_conf_misclass_normal_42.png"
                else:  # fault
                    shap_filename = f"{model}_medoid_fault_42.png" if 'medoid' in subdir else \
                                  f"{model}_borderline_fault_42.png" if 'borderline' in subdir else \
                                  f"{model}_conf_misclass_fault_42.png"
                
                shap_path = shap_dir / shap_filename
                plot_paths[sample_type][model]['shap'] = shap_path
                
                # LIME plot path
                lime_dir = self.plots_dir / 'lime' / subdir
                if sample_type.endswith('_normal'):
                    lime_filename = f"{model}_medoid_normal_42.png" if 'medoid' in subdir else \
                                  f"{model}_borderline_normal_42.png" if 'borderline' in subdir else \
                                  f"{model}_conf_misclass_normal_42.png"
                else:  # fault
                    lime_filename = f"{model}_medoid_fault_42.png" if 'medoid' in subdir else \
                                  f"{model}_borderline_fault_42.png" if 'borderline' in subdir else \
                                  f"{model}_conf_misclass_fault_42.png"
                
                lime_path = lime_dir / lime_filename
                plot_paths[sample_type][model]['lime'] = lime_path
        
        return plot_paths
    
    def load_plots_for_sample_type(self, sample_type: str, 
                                  plot_paths: Dict[str, Dict[str, Path]]) -> Dict[str, Dict[str, np.ndarray]]:
        """Load all plots for one sample type."""
        
        plots_data = {}
        sample_paths = plot_paths[sample_type]
        
        for model in self.models:
            plots_data[model] = {}
            
            # Load SHAP plot
            shap_path = sample_paths[model]['shap']
            shap_plot = self.plot_loader.load_plot(shap_path)
            plots_data[model]['shap'] = shap_plot
            
            # Load LIME plot
            lime_path = sample_paths[model]['lime']
            lime_plot = self.plot_loader.load_plot(lime_path)
            plots_data[model]['lime'] = lime_plot
        
        return plots_data
    
    def generate_all_dashboards(self) -> Dict[str, str]:
        """Generate dashboards for all sample types."""
        
        print("🔍 Finding plot files...")
        plot_paths = self.find_plot_paths()
        
        print("📊 Generating individual sample type dashboards...")
        dashboard_paths = {}
        
        for sample_type in self.sample_types.keys():
            print(f"  📋 Processing {sample_type}...")
            
            # Load plots for this sample type
            plots_data = self.load_plots_for_sample_type(sample_type, plot_paths)
            
            # Create dashboard
            dashboard_path = self.dashboard_composer.create_sample_type_dashboard(sample_type, plots_data)
            dashboard_paths[sample_type] = dashboard_path
            
            print(f"    ✅ Created: {Path(dashboard_path).name}")
        
        print("🎯 Generating complete overview dashboard...")
        summary_path = self.dashboard_composer.create_summary_dashboard(dashboard_paths)
        dashboard_paths['summary'] = summary_path
        
        print(f"    ✅ Created: {Path(summary_path).name}")
        
        return dashboard_paths
    
    def print_summary(self, dashboard_paths: Dict[str, str]):
        """Print a summary of generated dashboards."""
        
        print("\n" + "="*80)
        print("🎉 DASHBOARD GENERATION COMPLETE!")
        print("="*80)
        
        print("\n📁 Generated Dashboards:")
        for sample_type, path in dashboard_paths.items():
            if sample_type != 'summary':
                title = sample_type.replace('_', ' ').title()
                print(f"  📊 {title}: {Path(path).name}")
        
        print(f"\n📋 Complete Overview: {Path(dashboard_paths['summary']).name}")
        
        print(f"\n📍 Output Directory: {self.output_dir.absolute()}")
        print(f"📊 Total Dashboards: {len(dashboard_paths)}")
        
        print("\n💡 Usage Tips:")
        print("  • Each dashboard shows SHAP vs LIME for all 5 models")
        print("  • Use individual dashboards for detailed analysis")
        print("  • Use overview dashboard for thesis presentation")
        print("  • All plots maintain original quality and readability")


def main():
    """Main function to run the dashboard generation."""
    
    # Define paths
    project_root = Path(__file__).parent.parent
    plots_dir = project_root / "fehlernen" / "local_explanations" / "plots"
    output_dir = project_root / "dashboards" / "output"
    
    # Check if plots directory exists
    if not plots_dir.exists():
        print(f"❌ Error: Plots directory not found: {plots_dir}")
        print("Please run the explanation generation first with: --explain flag")
        sys.exit(1)
    
    print("🚀 XAI Fault Diagnosis Dashboard Generator")
    print("="*50)
    print(f"📂 Plots Directory: {plots_dir}")
    print(f"📁 Output Directory: {output_dir}")
    print()
    
    # Create aggregator and generate dashboards
    aggregator = PlotAggregator(plots_dir, output_dir)
    
    try:
        dashboard_paths = aggregator.generate_all_dashboards()
        aggregator.print_summary(dashboard_paths)
        
    except Exception as e:
        print(f"❌ Error during dashboard generation: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
