"""
code/analyze/phase_diagram.py

Functions to generate phase diagrams and analyze edge of chaos
"""

import pandas as pd
import numpy as np
import os
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from scipy.interpolate import griddata
from scipy.stats import pearsonr
from scipy.optimize import curve_fit

def load_all_experiment_data(results_dir='./results'):
    """
    Load all experiment results into a unified DataFrame
    """
    
    # Load master CSV
    try:
        df = pd.read_csv(f'{results_dir}/data/master_results.csv')
    except FileNotFoundError:
        print("Master results CSV not found.")
        return None
    
    # Add computed columns
    df['depth_category'] = pd.Categorical(
        df['num_blocks'], 
        categories=[9, 15, 27, 54],
        ordered=True
    )
    
    df['skip_weight_category'] = pd.Categorical(
        df['skip_weight'],
        categories=[0.0, 0.1, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0],
        ordered=True
    )
    
    # Compute normalized metrics
    df['accuracy_normalized'] = df.groupby('num_blocks')['best_test_acc'].transform(
        lambda x: (x - x.min()) / (x.max() - x.min())
    )
    
    return df

def detect_phase_boundaries(df):
    """
    Detect transition boundaries between gradient flow regimes
    
    Returns:
        boundaries: dict with transition skip weights per depth
    """
    
    boundaries = {
        'vanishing_to_stable': {},
        'stable_to_distorted': {},
        'optimal': {}
    }
    
    for depth in [9, 15, 27, 54]:
        depth_df = df[df['num_blocks'] == depth].sort_values('skip_weight')
        
        if depth_df.empty:
            continue
            
        # Find vanishing → stable transition (exponential → power law)
        for i in range(len(depth_df) - 1):
            curr = depth_df.iloc[i]
            next_row = depth_df.iloc[i+1]
            
            if curr['decay_type'] == 'exponential' and next_row['decay_type'] == 'power_law':
                # Transition occurs between these two skip weights
                alpha_low = curr['skip_weight']
                alpha_high = next_row['skip_weight']
                transition_alpha = (alpha_low + alpha_high) / 2
                boundaries['vanishing_to_stable'][depth] = transition_alpha
                break
        
        # Find optimal (highest accuracy)
        if not depth_df['best_test_acc'].empty:
            optimal_idx = depth_df['best_test_acc'].idxmax()
            optimal_row = depth_df.loc[optimal_idx]
            boundaries['optimal'][depth] = optimal_row['skip_weight']
        
        # Find stable → distorted transition (SNR drops below threshold)
        SNR_THRESHOLD = 0.5
        for i in range(len(depth_df) - 1):
            curr = depth_df.iloc[i]
            if curr['gradient_snr'] < SNR_THRESHOLD:
                boundaries['stable_to_distorted'][depth] = curr['skip_weight']
                break
    
    return boundaries

def create_3d_phase_diagram(df, metric='decay_r_squared', save_path=None):
    """
    Create 3D surface plot of metric vs (skip_weight, depth)
    
    This is THE MONEY PLOT
    """
    
    # Extract data
    skip_weights = df['skip_weight'].values
    depths = df['num_blocks'].values
    values = df[metric].values
    
    # Create regular grid for interpolation
    sw_grid = np.linspace(0, 2.0, 100)
    depth_grid = np.linspace(9, 54, 100)
    SW, D = np.meshgrid(sw_grid, depth_grid)
    
    # Interpolate
    try:
        Z = griddata(
            (skip_weights, depths),
            values,
            (SW, D),
            method='cubic'
        )
    except Exception as e:
        print(f"Interpolation failed: {e}")
        return None
    
    # Create figure
    fig = plt.figure(figsize=(16, 12))
    
    # Main 3D plot
    ax1 = fig.add_subplot(221, projection='3d')
    
    surf = ax1.plot_surface(SW, D, Z, cmap='viridis', 
                           alpha=0.8, edgecolor='none')
    
    # Overlay experimental points
    ax1.scatter(skip_weights, depths, values, 
               c='red', s=50, alpha=0.6, label='Experiments')
    
    # Overlay boundaries
    boundaries = detect_phase_boundaries(df)
    
    # Plot vanishing→stable transition
    if boundaries['vanishing_to_stable']:
        depths_trans = list(boundaries['vanishing_to_stable'].keys())
        alphas_trans = list(boundaries['vanishing_to_stable'].values())
        z_trans = []
        for d, a in zip(depths_trans, alphas_trans):
            # Approximate Z value
            subset = df[(df['num_blocks']==d) & (df['skip_weight']>=a)]
            if not subset.empty:
                z_trans.append(subset[metric].iloc[0])
            else:
                 z_trans.append(0) # Fallback

        ax1.plot(alphas_trans, depths_trans, z_trans, 
                'r-', linewidth=4, label='Vanishing→Stable')
    
    # Plot optimal ridge
    if boundaries['optimal']:
        depths_opt = list(boundaries['optimal'].keys())
        alphas_opt = list(boundaries['optimal'].values())
        z_opt = []
        for d, a in zip(depths_opt, alphas_opt):
             subset = df[(df['num_blocks']==d) & (df['skip_weight']==a)]
             if not subset.empty:
                 z_opt.append(subset[metric].iloc[0])
             else:
                 z_opt.append(0)

        ax1.plot(alphas_opt, depths_opt, z_opt,
                'g-', linewidth=4, label='Optimal Ridge')
    
    ax1.set_xlabel('Skip Weight α', fontsize=12)
    ax1.set_ylabel('Network Depth (Blocks)', fontsize=12)
    ax1.set_zlabel(metric.replace('_', ' ').title(), fontsize=12)
    ax1.set_title('Gradient Flow Phase Diagram', fontsize=14, fontweight='bold')
    ax1.legend()
    
    plt.colorbar(surf, ax=ax1, shrink=0.5)
    
    # 2D contour plot with iso-accuracy
    ax2 = fig.add_subplot(222)
    
    # Create accuracy contour
    acc_values = df['best_test_acc'].values
    try:
        ACC_Z = griddata(
            (skip_weights, depths),
            acc_values,
            (SW, D),
            method='cubic'
        )
        
        contourf = ax2.contourf(SW, D, ACC_Z, levels=20, cmap='RdYlGn')
        contour = ax2.contour(SW, D, ACC_Z, levels=10, colors='black', 
                             alpha=0.3, linewidths=0.5)
        ax2.clabel(contour, inline=True, fontsize=8)
    except:
        pass
    
    # Overlay boundaries
    if boundaries['vanishing_to_stable']:
        ax2.plot(alphas_trans, depths_trans, 'r--', linewidth=2, 
                label='Vanishing→Stable')
    if boundaries['optimal']:
        ax2.plot(alphas_opt, depths_opt, 'g-', linewidth=3,
                label='Optimal Ridge')
    
    # Theoretical prediction: α = 1/√L
    depth_range = np.linspace(9, 54, 100)
    alpha_theory = 1.0 / np.sqrt(depth_range)
    ax2.plot(alpha_theory, depth_range, 'b:', linewidth=2,
            label='Theory: α=1/√L')
    
    ax2.set_xlabel('Skip Weight α', fontsize=12)
    ax2.set_ylabel('Network Depth (Blocks)', fontsize=12)
    ax2.set_title('Test Accuracy with Regime Boundaries', fontsize=14)
    ax2.legend(fontsize=10)
    ax2.grid(True, alpha=0.3)
    
    try:
        plt.colorbar(contourf, ax=ax2, label='Test Accuracy (%)')
    except:
        pass
    
    # Decay type heatmap
    ax3 = fig.add_subplot(223)
    
    # Create pivot table for decay type
    decay_pivot = df.pivot_table(
        index='num_blocks',
        columns='skip_weight',
        values='decay_type',
        aggfunc=lambda x: 1 if x.iloc[0] == 'power_law' else 0
    )
    
    im = ax3.imshow(decay_pivot, aspect='auto', cmap='RdYlGn',
                   extent=[0, 2.0, 9, 54], origin='lower')
    ax3.set_xlabel('Skip Weight α', fontsize=12)
    ax3.set_ylabel('Network Depth (Blocks)', fontsize=12)
    ax3.set_title('Gradient Decay Regime (Green=Power Law, Red=Exponential)', 
                 fontsize=12)
    
    # Gradient uniformity heatmap
    ax4 = fig.add_subplot(224)
    
    uniformity_pivot = df.pivot_table(
        index='num_blocks',
        columns='skip_weight',
        values='gradient_uniformity'
    )
    
    im2 = ax4.imshow(uniformity_pivot, aspect='auto', cmap='viridis',
                    extent=[0, 2.0, 9, 54], origin='lower')
    ax4.set_xlabel('Skip Weight α', fontsize=12)
    ax4.set_ylabel('Network Depth (Blocks)', fontsize=12)
    ax4.set_title('Gradient Uniformity', fontsize=12)
    
    plt.colorbar(im2, ax=ax4, label='Uniformity')
    
    plt.tight_layout()
    
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved phase diagram to {save_path}")
    
    return fig

def validate_mean_field_theory(df):
    """
    Test if optimal skip weight follows α ≈ 1/√L
    
    Returns:
        validation_results: dict with fit parameters and statistics
    """
    
    # Extract optimal skip weight for each depth
    optimal_data = []
    
    for depth in [9, 15, 27, 54]:
        depth_df = df[df['num_blocks'] == depth]
        if depth_df.empty:
            continue
        optimal_idx = depth_df['best_test_acc'].idxmax()
        optimal_alpha = depth_df.loc[optimal_idx, 'skip_weight']
        
        optimal_data.append({
            'depth': depth,
            'optimal_alpha': optimal_alpha
        })
    
    opt_df = pd.DataFrame(optimal_data)
    
    depths = opt_df['depth'].values
    alphas_empirical = opt_df['optimal_alpha'].values
    
    # Theoretical prediction: pure 1/√L
    alphas_pure_theory = 1.0 / np.sqrt(depths)
    
    # Fitted prediction: a/√L + b
    def fitted_theory(L, a, b):
        return a / np.sqrt(L) + b
    
    try:
        params, covariance = curve_fit(
            fitted_theory, depths, alphas_empirical,
            p0=[1.0, 0.0]
        )
    except:
        params = [1.0, 0.0]

    alphas_fitted_theory = fitted_theory(depths, *params)
    
    # Compute R² for fitted theory
    ss_res = np.sum((alphas_empirical - alphas_fitted_theory) ** 2)
    ss_tot = np.sum((alphas_empirical - np.mean(alphas_empirical)) ** 2)
    r_squared = 1 - (ss_res / ss_tot)
    
    # Pearson correlation
    correlation, p_value = pearsonr(alphas_empirical, alphas_fitted_theory)
    
    # Mean absolute error
    mae = np.mean(np.abs(alphas_empirical - alphas_fitted_theory))
    
    # Interpretation
    if r_squared > 0.90:
        interpretation = "VALIDATED: Theory predicts optimal skip weight with high accuracy"
    elif r_squared > 0.80:
        interpretation = "SUPPORTED: Theory shows strong correlation but with deviations"
    else:
        interpretation = "LIMITED SUPPORT: Theory shows weak correlation"
    
    results = {
        'fitted_params': {
            'a': params[0],
            'b': params[1]
        },
        'r_squared': r_squared,
        'correlation': correlation,
        'p_value': p_value,
        'mean_absolute_error': mae,
        'interpretation': interpretation,
        'data': {
            'depths': depths.tolist(),
            'empirical_optimal': alphas_empirical.tolist(),
            'pure_theory': alphas_pure_theory.tolist(),
            'fitted_theory': alphas_fitted_theory.tolist()
        }
    }
    
    # Plot
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    
    # Left: Data vs theory
    ax1.plot(depths, alphas_empirical, 'o', markersize=12, 
            label='Empirical Optimum', color='red')
    ax1.plot(depths, alphas_pure_theory, '--', linewidth=2,
            label='Pure Theory: α=1/√L', color='blue')
    ax1.plot(depths, alphas_fitted_theory, '-', linewidth=3,
            label=f'Fitted: α={params[0]:.2f}/√L + {params[1]:.2f}', 
            color='green')
    ax1.axhline(1.0, color='gray', linestyle=':', 
               label='Standard ResNet (α=1.0)')
    
    ax1.set_xlabel('Network Depth L (blocks)', fontsize=12)
    ax1.set_ylabel('Optimal Skip Weight α', fontsize=12)
    ax1.set_title(f'Mean Field Theory Validation (R²={r_squared:.3f})', 
                 fontsize=14, fontweight='bold')
    ax1.legend(fontsize=10)
    ax1.grid(True, alpha=0.3)
    
    # Right: Residuals
    residuals = alphas_empirical - alphas_fitted_theory
    ax2.plot(depths, residuals, 'o-', markersize=10, linewidth=2)
    ax2.axhline(0, color='red', linestyle='--', linewidth=2)
    ax2.fill_between(depths, -mae, mae, alpha=0.2, color='gray',
                    label=f'MAE = {mae:.3f}')
    
    ax2.set_xlabel('Network Depth L (blocks)', fontsize=12)
    ax2.set_ylabel('Residual (Empirical - Theory)', fontsize=12)
    ax2.set_title('Theory Deviations', fontsize=14)
    ax2.legend(fontsize=10)
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    save_path = 'results/plots/mean_field_validation.png'
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()
    
    return results

def analyze_edge_of_chaos(df):
    """
    Test hypothesis: Optimal performance occurs at phase transition boundary
    
    Hypothesis: α_optimal ≈ α_transition (vanishing → stable)
    """
    
    boundaries = detect_phase_boundaries(df)
    
    results = []
    
    for depth in [9, 15, 27, 54]:
        if depth not in boundaries['vanishing_to_stable']:
            continue
        if depth not in boundaries['optimal']:
            continue
        
        alpha_transition = boundaries['vanishing_to_stable'][depth]
        alpha_optimal = boundaries['optimal'][depth]
        
        distance = abs(alpha_optimal - alpha_transition)
        relative_distance = distance / alpha_optimal
        
        results.append({
            'depth': depth,
            'alpha_transition': alpha_transition,
            'alpha_optimal': alpha_optimal,
            'distance': distance,
            'relative_distance': relative_distance
        })
    
    results_df = pd.DataFrame(results)
    
    # Statistical test: Are transition and optimal significantly correlated?
    
    if len(results) >= 3:
        correlation, p_value = pearsonr(
            results_df['alpha_transition'],
            results_df['alpha_optimal']
        )
    else:
        correlation = np.nan
        p_value = np.nan
    
    # Average distance
    avg_distance = results_df['distance'].mean()
    avg_relative_distance = results_df['relative_distance'].mean()
    
    # Interpretation
    if avg_relative_distance < 0.15:
        interpretation = "CONFIRMED: Optimal occurs at edge of chaos (<15% deviation)"
    elif avg_relative_distance < 0.30:
        interpretation = "SUPPORTED: Optimal near edge of chaos (15-30% deviation)"
    else:
        interpretation = "NOT SUPPORTED: Optimal differs from edge (>30% deviation)"
    
    analysis = {
        'hypothesis': 'Optimal performance at phase transition boundary',
        'correlation': correlation,
        'p_value': p_value,
        'avg_distance': avg_distance,
        'avg_relative_distance': avg_relative_distance,
        'interpretation': interpretation,
        'per_depth_results': results
    }
    
    # Visualization
    fig, ax = plt.subplots(figsize=(10, 6))
    
    ax.scatter(results_df['alpha_transition'], results_df['alpha_optimal'],
              s=200, c=results_df['depth'], cmap='viridis',
              edgecolors='black', linewidth=2)
    
    # Diagonal line (perfect agreement)
    try:
        lims = [0, max(results_df[['alpha_transition', 'alpha_optimal']].max().max(), 1.5)]
    except:
        lims = [0, 2.0]
    ax.plot(lims, lims, 'r--', linewidth=2, label='Perfect Agreement')
    
    # Add depth labels
    for _, row in results_df.iterrows():
        ax.annotate(f"L={int(row['depth'])}", 
                   (row['alpha_transition'], row['alpha_optimal']),
                   xytext=(5, 5), textcoords='offset points',
                   fontsize=10)
    
    ax.set_xlabel('Phase Transition α (Vanishing→Stable)', fontsize=12)
    ax.set_ylabel('Optimal α (Highest Accuracy)', fontsize=12)
    ax.set_title(f'Edge of Chaos Hypothesis\\n{interpretation}', 
                fontsize=14, fontweight='bold')
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    ax.set_aspect('equal')
    
    plt.colorbar(ax.collections[0], ax=ax, label='Network Depth (blocks)')
    plt.tight_layout()
    save_path = 'results/plots/edge_of_chaos_analysis.png'
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()
    
    return analysis
