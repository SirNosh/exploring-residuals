"""
code/analyze/statistics.py

Statistical hypothesis tests
"""

import numpy as np
from scipy.stats import linregress, t, ttest_rel, ttest_1samp
from .phase_diagram import detect_phase_boundaries

def test_hypothesis_1_scaling_law(df, alpha=0.05):
    """
    H0: Optimal skip weight does NOT follow 1/√L
    H1: Optimal skip weight follows 1/√L
    
    Method: Linear regression on log-log scale
    """
    # Extract optimal skip weights
    optimal_data = []
    for depth in [9, 15, 27, 54]:
        depth_df = df[df['num_blocks'] == depth]
        if depth_df.empty:
            continue
        optimal_idx = depth_df['best_test_acc'].idxmax()
        optimal_alpha = depth_df.loc[optimal_idx, 'skip_weight']
        optimal_data.append((depth, optimal_alpha))
    
    if len(optimal_data) < 3:
        print("Not enough data points for hypothesis test 1")
        return None

    depths, alphas = zip(*optimal_data)
    
    # Log-log regression: log(α) = -0.5*log(L) + log(c)
    # If follows 1/√L, slope should be -0.5
    
    log_depths = np.log(depths)
    log_alphas = np.log(alphas)
    
    slope, intercept, r_value, p_value, std_err = linregress(log_depths, log_alphas)
    
    # Test if slope significantly different from -0.5
    n = len(depths)
    # t-statistic for slope = equivalent to t-test for regression coefficient
    # We want to test against -0.5
    t_stat = (slope - (-0.5)) / std_err
    p_value_slope = 2 * (1 - t.cdf(abs(t_stat), n-2))
    
    result = {
        'hypothesis': 'Optimal α follows 1/√L',
        'slope': slope,
        'expected_slope': -0.5,
        'r_squared': r_value ** 2,
        'p_value': p_value_slope,
        'reject_null': p_value_slope > alpha,  # If True, slope != -0.5 (Wait, logic check)
        # H0: slope = -0.5
        # If p < alpha, we REJECT H0, meaning slope is DIFFERENT from -0.5
        # If p > alpha, we fail to reject, meaning data supports slope = -0.5
        # The text says: "If True, slope ≈ -0.5".
        # Standard interpretation: 
        #   p > alpha => cannot reject H0 (slope is -0.5). Supported.
        #   p < alpha => reject H0 (slope is not -0.5). Not supported.
        'interpretation': 'SUPPORTED' if p_value_slope > alpha else 'NOT SUPPORTED'
    }
    
    print(f"Hypothesis Test: α ∝ 1/√L")
    print(f"  Slope: {slope:.3f} (expected: -0.5)")
    print(f"  R²: {r_value**2:.3f}")
    print(f"  p-value: {p_value_slope:.4f}")
    print(f"  Result: {result['interpretation']}")
    
    return result

def test_hypothesis_2_edge_of_chaos(df, alpha=0.05):
    """
    H0: Optimal α is NOT at phase transition boundary
    H1: Optimal α IS at phase transition boundary
    
    Method: Paired t-test
    """
    boundaries = detect_phase_boundaries(df)
    
    transition_alphas = []
    optimal_alphas = []
    
    for depth in [9, 15, 27, 54]:
        if depth in boundaries['vanishing_to_stable'] and depth in boundaries['optimal']:
            transition_alphas.append(boundaries['vanishing_to_stable'][depth])
            optimal_alphas.append(boundaries['optimal'][depth])
    
    if len(transition_alphas) < 3:
        print("Not enough data points for hypothesis test 2")
        return None

    transition_alphas = np.array(transition_alphas)
    optimal_alphas = np.array(optimal_alphas)
    
    # Paired t-test
    # H0: mean(optimal - transition) = 0
    t_stat, p_value = ttest_rel(optimal_alphas, transition_alphas)
    
    # Mean difference
    mean_diff = np.mean(optimal_alphas - transition_alphas)
    
    result = {
        'hypothesis': 'Optimal occurs at edge of chaos',
        'mean_difference': mean_diff,
        't_statistic': t_stat,
        'p_value': p_value,
        # H0: diff = 0.
        # If p > alpha, fail to reject H0 => diff is approx 0 => Supported.
        'reject_null': p_value > alpha,  # If True, no significant difference
        'interpretation': 'SUPPORTED' if p_value > alpha else 'NOT SUPPORTED'
    }
    
    print(f"Hypothesis Test: Optimal at Edge of Chaos")
    print(f"  Mean difference: {mean_diff:.3f}")
    print(f"  t-statistic: {t_stat:.3f}")
    print(f"  p-value: {p_value:.4f}")
    print(f"  Result: {result['interpretation']}")
    
    return result

def test_hypothesis_3_nonuniform(phase4_results, alpha=0.05):
    """
    H0: Non-uniform skip weights do NOT improve over uniform optimal
    H1: Non-uniform skip weights DO improve over uniform optimal
    
    Method: One-sample t-test
    """
    
    if 'uniform_optimal' not in phase4_results:
         return None

    # Get uniform optimal accuracy (baseline)
    uniform_acc = phase4_results['uniform_optimal']['best_test_acc']
    
    # Get all non-uniform accuracies
    nonuniform_configs = ['linear_increase', 'linear_decrease', 'u_shaped',
                         'exponential_decay', 'inverse_depth']
    
    nonuniform_accs = [phase4_results[c]['best_test_acc'] 
                      for c in nonuniform_configs
                      if c in phase4_results]
    
    if not nonuniform_accs:
        return None

    # Test if non-uniform accuracies significantly different from uniform
    # H0: mean(nonuniform) = uniform_acc
    t_stat, p_value = ttest_1samp(nonuniform_accs, uniform_acc)
    
    mean_improvement = np.mean(nonuniform_accs) - uniform_acc
    
    # We want improvement > 0 and significant
    is_supported = (p_value < alpha) and (mean_improvement > 0)

    result = {
        'hypothesis': 'Non-uniform improves over uniform',
        'uniform_baseline': uniform_acc,
        'nonuniform_mean': np.mean(nonuniform_accs),
        'mean_improvement': mean_improvement,
        't_statistic': t_stat,
        'p_value': p_value,
        'reject_null': is_supported,
        'interpretation': 'SUPPORTED' if is_supported
                         else 'NOT SUPPORTED'
    }
    
    print(f"Hypothesis Test: Non-Uniform Improvement")
    print(f"  Uniform baseline: {uniform_acc:.2f}%")
    print(f"  Non-uniform mean: {np.mean(nonuniform_accs):.2f}%")
    print(f"  Mean improvement: {mean_improvement:.2f}%")
    print(f"  p-value: {p_value:.4f}")
    print(f"  Result: {result['interpretation']}")
    
    return result
