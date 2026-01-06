"""
run_analysis.py

Master script to run analysis and generate all figures.
"""

import os
import pandas as pd
from src.analyze.phase_diagram import load_all_experiment_data
from src.visualize.plots import (
    create_figure_1_phase_diagram,
    create_figure_2_theory_validation,
    create_figure_3_decay_comparison,
    create_figure_4_schedules_comparison
)

import os
import glob
import json
import pandas as pd
import numpy as np
from src.analyze.phase_diagram import load_all_experiment_data
from src.visualize.plots import (
    create_figure_1_phase_diagram,
    create_figure_2_theory_validation,
    create_figure_3_decay_comparison,
    create_figure_4_schedules_comparison
)

def aggregate_results(results_dir='./results'):
    """
    Scan results directory, aggregate results.json files, and save master CSV.
    """
    print(f"Scanning {results_dir} for results...")
    
    data = []
    
    # Walk through all subdirectories
    results_path = os.path.abspath(results_dir)
    json_files = glob.glob(f"{results_path}/*/results.json")
    
    if not json_files:
        print("No results.json files found.")
        return False
        
    for file_path in json_files:
        try:
            with open(file_path, 'r') as f:
                res = json.load(f)
            
            # Extract config
            config = res.get('config', {})
            
            # Extract metrics
            # We need: num_blocks, skip_weight, best_test_acc, decay_type, gradient_snr, gradient_uniformity
            
            # Get latest periodic measurement for gradient stats (or initial)
            # Usually we analyze stats from the beginning or early training
            gradient_stats = {}
            
            # Try to get initial measurements (iter 500 or similar)
            periodic = res.get('periodic_measurements', {})
            # Sort keys to get the earliest measurement? Or specific one?
            # Analysis usually looks at initialization or early dynamics. 
            # Let's look for known keys like 'iter_100' or 'iter_500'
            
            meas = None
            for k in ['iter_100', 'iter_500', 'iter_1000']:
                if k in periodic:
                    meas = periodic[k]
                    break
            
            if not meas and periodic:
                # Take the first one available
                meas = list(periodic.values())[0]
                
            if meas:
                gradient_stats = {
                    'gradient_snr': meas.get('gradient_snr', np.nan),
                    'gradient_uniformity': meas.get('gradient_uniformity', np.nan),
                    'decay_type': 'neither'
                }
                
                # Determine decay type from fit
                decay_fit = meas.get('decay_fit', {})
                if decay_fit:
                    r2_exp = decay_fit.get('exponential', {}).get('r_squared', 0)
                    r2_pow = decay_fit.get('power_law', {}).get('r_squared', 0)
                    
                    if r2_exp > 0.9 and r2_exp > r2_pow:
                        gradient_stats['decay_type'] = 'exponential'
                    elif r2_pow > 0.9 and r2_pow > r2_exp:
                        gradient_stats['decay_type'] = 'power_law'
                        
                    # Save R-squared for contour plots
                    gradient_stats['decay_r_squared'] = max(r2_exp, r2_pow)
            
            # Flatten into row
            row = {
                'experiment_id': config.get('name', os.path.basename(os.path.dirname(file_path))),
                'architecture': config.get('architecture'),
                'num_blocks': config.get('num_blocks'),
                'skip_weight': config.get('skip_weight'),
                'best_test_acc': res.get('best_test_acc', 0.0),
                'final_test_acc': res.get('final_test_acc', 0.0),
                **gradient_stats
            }
            
            data.append(row)
            
        except Exception as e:
            print(f"Error processing {file_path}: {e}")
            
    if not data:
        return False
        
    df = pd.DataFrame(data)
    
    # Save to CSV expected by load_all_experiment_data
    os.makedirs(f"{results_dir}/data", exist_ok=True)
    csv_path = f"{results_dir}/data/master_results.csv"
    df.to_csv(csv_path, index=False)
    print(f"Aggregated {len(df)} experiments to {csv_path}")
    
    return True

def prepare_phase4_data(df):
    """
    Extract Phase 4 (Schedules) data from the master DataFrame 
    and format it for create_figure_4_schedules_comparison.
    """
    # Filter for Phase 4 experiments (B* and S* outputs)
    # The 'experiment_id' column should contain IDs like B1-27, S1-54, etc.
    
    # We need to construct a dictionary where keys are config names (e.g. 'B1-27')
    # and values are dicts with metrics.
    
    phase4_results = {}
    
    # Identify Phase 4 rows
    # Logic: IDs starting with B or S and having a schedule
    # Or just check IDs in the known Phase 4 set
    
    for _, row in df.iterrows():
        exp_id = row['experiment_id']
        
        # Check if this is likely a Phase 4 experiment
        if not (exp_id.startswith('B') or exp_id.startswith('S')):
            continue
            
        # Extract metrics
        result = {
            'best_test_acc': row['best_test_acc'],
            'gradient_uniformity': row['gradient_uniformity'],
            'extra_params': 0 # Simplified; in real learned implementation this would vary
        }
        
        # Add schedule info if available (this might require loading the config/model or inferring)
        # For visualization purposes, we can regenerate the schedule based on the ID/Config
        # But create_figure_4 expects 'schedule' key as a list of alpha values.
        
        # We can implement a simple helper to reconstruct the schedule from the ID
        result['schedule'] = reconstruct_schedule(exp_id)
        
        phase4_results[exp_id] = result
        
    return phase4_results

def reconstruct_schedule(exp_id):
    """
    Reconstruct the alpha schedule list based on experiment ID.
    Used for visualization in Figure 4.
    """
    # Parse ID: TYPE-DEPTH (e.g., S1-27)
    try:
        type_code, depth_str = exp_id.split('-')
        depth = int(depth_str)
    except:
        return []
        
    xs = range(depth)
    
    if type_code == 'B1': # Uniform optimal
        val = 1.0 / (depth ** 0.5)
        return [val] * depth
    elif type_code == 'B2': # Standard
        return [1.0] * depth
    elif type_code == 'B3': # Learned
        # Placeholder: learned weights are not static, but start at 0 or 1 usually
        return [0.1] * depth # Visual placeholder
    elif type_code == 'S1': # Linear Increase 0.1->2.0
        return [0.1 + (2.0 - 0.1) * (i / max(1, depth-1)) for i in xs]
    elif type_code == 'S2': # Linear Decrease 2.0->0.1
        return [2.0 - (2.0 - 0.1) * (i / max(1, depth-1)) for i in xs]
    elif type_code == 'S3': # U-shaped
        return [2.0 * (2*(i/max(1, depth-1) - 0.5))**2 + 0.1 for i in xs]
    elif type_code == 'S4': # Exp decay
        return [2.0 * (0.1/2.0)**(i / max(1, depth-1)) for i in xs]
    elif type_code == 'S5': # Inverse depth
        return [1.0 / ((depth - i)**0.5) for i in xs]
    
    return []

def main():
    print("Step 1: Aggregating results...")
    if not aggregate_results(results_dir='./results'):
        print("Warning: Could not aggregate results. Proceeding with existing CSV if any.")
        
    print("Step 2: Loading experiment data...")
    try:
        df = load_all_experiment_data(results_dir='./results')
        if df is None:
            raise FileNotFoundError("Could not load DataFrame")
    except Exception as e:
        print("No results found in ./results. Run experiments first!")
        return
    except Exception as e:
        print(f"Error loading data: {e}")
        # Allow running with empty/mock data or fail?
        # Better to fail if no data.
        return

    print("Generating Figure 1: Phase Diagram...")
    create_figure_1_phase_diagram(df)
    
    print("Generating Figure 2: Theory Validation...")
    create_figure_2_theory_validation(df)
    
    print("Generating Figure 3: Decay Comparison...")
    # Filter for Phase 1C experiments (E-series) for cleaner plots?
    # The function handles filtering by depth/alpha.
    create_figure_3_decay_comparison(df)
    
    print("Generating Figure 4: Schedules Comparison...")
    phase4_data = prepare_phase4_data(df)
    if phase4_data:
        create_figure_4_schedules_comparison(phase4_data)
    else:
        print("Skipping Figure 4 (No Phase 4 data found)")

    print("\nAnalysis complete! Plots saved to results/plots/")

if __name__ == '__main__':
    main()
