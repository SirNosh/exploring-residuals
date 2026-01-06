"""
code/visualize/tables.py

Functions to generate result tables for the paper
"""

import pandas as pd
import numpy as np

def generate_summary_table(df):
    """
    Generate a summary table of best results per depth
    
    Returns:
        pd.DataFrame: Summary table
    """
    summary_data = []
    
    for depth in [9, 15, 27, 54]:
        depth_df = df[df['num_blocks'] == depth]
        if depth_df.empty:
            continue
            
        # Find best performing skip weight
        best_idx = depth_df['best_test_acc'].idxmax()
        best_row = depth_df.loc[best_idx]
        
        # Get transition point if available
        # This assumes phase boundaries have been detected or we just list the regime
        
        summary_data.append({
            'Depth (L)': depth,
            'Optimal α': best_row['skip_weight'],
            'Test Accuracy (%)': f"{best_row['best_test_acc']:.2f}",
            'Decay Regime': best_row['decay_type'],
            'Gradient SNR': f"{best_row['gradient_snr']:.2f}"
        })
        
    summary_df = pd.DataFrame(summary_data)
    
    return summary_df

def export_table_latex(df, filepath):
    """
    Export DataFrame to LaTeX table
    """
    latex_str = df.to_latex(index=False, escape=False)
    with open(filepath, 'w') as f:
        f.write(latex_str)
    print(f"Saved LaTeX table to {filepath}")

def export_table_markdown(df, filepath):
    """
    Export DataFrame to Markdown table
    """
    md_str = df.to_markdown(index=False)
    with open(filepath, 'w') as f:
        f.write(md_str)
    print(f"Saved Markdown table to {filepath}")
