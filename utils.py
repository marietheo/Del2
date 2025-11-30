import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats
from typing import Tuple, Optional


def ci_mean_normal_approx(data: np.ndarray, alpha: float = 0.05) -> Tuple[float, Tuple[float, float]]:
    """
    Calculate confidence interval for the mean using normal approximation.
    
    Parameters
    ----------
    data : array-like
        Sample data
    alpha : float, default=0.05
        Significance level (e.g., 0.05 for 95% CI)
    
    Returns
    -------
    tuple
        (mean, (lower_bound, upper_bound))
    
    Notes
    -----
    Uses the formula: CI = x̄ ± z_(α/2) · (s/√n)
    where z_(α/2) is the critical value from the standard normal distribution.
    
    Examples
    --------
    >>> data = np.array([120, 125, 130, 135, 140])
    >>> mean, (lower, upper) = ci_mean_normal_approx(data)
    >>> print(f"Mean: {mean:.2f}, 95% CI: [{lower:.2f}, {upper:.2f}]")
    """
    data = np.asarray(data)
    n = len(data)
    mean = np.mean(data)
    std = np.std(data, ddof=1)
    z = stats.norm.ppf(1 - alpha / 2)
    se = std / np.sqrt(n)
    return mean, (mean - z * se, mean + z * se)


def ci_mean_bootstrap(data: np.ndarray, 
                     alpha: float = 0.05, 
                     n_boot: int = 5000, 
                     random_state: Optional[int] = None) -> Tuple[float, Tuple[float, float], np.ndarray]:
    """
    Calculate bootstrap confidence interval for the mean.
    
    Parameters
    ----------
    data : array-like
        Sample data
    alpha : float, default=0.05
        Significance level
    n_boot : int, default=5000
        Number of bootstrap samples
    random_state : int, optional
        Random seed for reproducibility
    
    Returns
    -------
    tuple
        (mean, (lower_bound, upper_bound), bootstrap_means)
    
    Notes
    -----
    Bootstrap resampling creates empirical distribution of the statistic.
    The percentile method uses quantiles of bootstrap distribution as CI bounds.
    
    References
    ----------
    - Efron, B., & Tibshirani, R. J. (1994). An Introduction to the Bootstrap.
    
    Examples
    --------
    >>> mean, (lower, upper), boot_means = ci_mean_bootstrap(data, random_state=42)
    """
    rng = np.random.default_rng(random_state)
    data = np.asarray(data)
    n = len(data)
    boot_means = np.empty(n_boot)
    
    for i in range(n_boot):
        sample = rng.choice(data, size=n, replace=True)
        boot_means[i] = np.mean(sample)
    
    lower = np.percentile(boot_means, 100 * (alpha / 2))
    upper = np.percentile(boot_means, 100 * (1 - alpha / 2))
    
    return np.mean(data), (lower, upper), boot_means


def welch_ttest_one_sided(group1: np.ndarray, 
                         group2: np.ndarray, 
                         alternative: str = 'greater',
                         alpha: float = 0.05) -> dict:
    """
    Perform Welch's t-test (unequal variances) with one-sided alternative.
    
    Parameters
    ----------
    group1 : array-like
        First group (e.g., smokers)
    group2 : array-like
        Second group (e.g., non-smokers)
    alternative : str, default='greater'
        'greater' if H1: group1 > group2, 'less' if H1: group1 < group2
    alpha : float, default=0.05
        Significance level
    
    Returns
    -------
    dict
        Test results including t-statistic, p-value, and decision
    
    Notes
    -----
    Welch's t-test does not assume equal variances between groups.
    The test statistic is: t = (x̄₁ - x̄₂) / √(s₁²/n₁ + s₂²/n₂)
    
    References
    ----------
    - Welch, B. L. (1947). The generalization of "Student's" problem.
      Biometrika, 34(1/2), 28-35.
    
    Examples
    --------
    >>> smokers = np.array([150, 155, 160])
    >>> non_smokers = np.array([140, 145, 148])
    >>> results = welch_ttest_one_sided(smokers, non_smokers)
    """
    group1 = np.asarray(group1)
    group2 = np.asarray(group2)
    
    t_stat, p_two = stats.ttest_ind(group1, group2, equal_var=False)
    
    # P-värde, ensidigt
    if alternative == 'greater':
        p_one = p_two / 2 if t_stat > 0 else 1 - p_two / 2
    elif alternative == 'less':
        p_one = p_two / 2 if t_stat < 0 else 1 - p_two / 2
    else:
        raise ValueError("alternative must be 'greater' or 'less'")
    
    return {
        't_statistic': t_stat,
        'p_value': p_one,
        'reject_H0': p_one < alpha,
        'alpha': alpha,
        'mean_group1': np.mean(group1),
        'mean_group2': np.mean(group2),
        'alternative': alternative
    }


def power_simulation(group1: np.ndarray,
                    group2: np.ndarray,
                    n_sim: int = 1000,
                    alpha: float = 0.05,
                    alternative: str = 'greater',
                    random_state: Optional[int] = None) -> float:
    """
    Estimate statistical power through simulation.
    
    Power is the probability of correctly rejecting H0 when it is false.
    
    Parameters
    ----------
    group1, group2 : array-like
        Sample data from two groups
    n_sim : int, default=1000
        Number of simulations
    alpha : float, default=0.05
        Significance level
    alternative : str, default='greater'
        Alternative hypothesis direction
    random_state : int, optional
        Random seed
    
    Returns
    -------
    float
        Estimated power (proportion of rejections)
    
    Notes
    -----
    Power = P(reject H0 | H1 is true)
    Higher power means better ability to detect true effects.
    Typically, power ≥ 0.8 is considered adequate.
    
    References
    ----------
    - Cohen, J. (1988). Statistical Power Analysis for the Behavioral Sciences.
    
    Examples
    --------
    >>> power = power_simulation(smokers_bp, nonsmokers_bp, n_sim=1000)
    >>> print(f"Estimated power: {power:.3f}")
    """
    rng = np.random.default_rng(random_state)
    group1 = np.asarray(group1)
    group2 = np.asarray(group2)
    
    n1 = len(group1)
    n2 = len(group2)
    rejections = 0
    
    for _ in range(n_sim):
        sample1 = rng.choice(group1, size=n1, replace=True)
        sample2 = rng.choice(group2, size=n2, replace=True)
        
        t_stat, p_two = stats.ttest_ind(sample1, sample2, equal_var=False)
        
        if alternative == 'greater':
            p_one = p_two / 2 if t_stat > 0 else 1 - p_two / 2
        else:
            p_one = p_two / 2 if t_stat < 0 else 1 - p_two / 2
        
        if p_one < alpha:
            rejections += 1
    
    return rejections / n_sim


def plot_histogram_with_normal(data: np.ndarray, 
                               title: str = "Histogram with Normal Curve",
                               xlabel: str = "Value",
                               bins: int = 30):
    """
    Plot histogram overlaid with fitted normal distribution curve.
    
    Parameters
    ----------
    data : array-like
        Data to plot
    title : str
        Plot title
    xlabel : str
        X-axis label
    bins : int, default=30
        Number of histogram bins
    
    Examples
    --------
    >>> plot_histogram_with_normal(df['systolic_bp'], 
    ...                           title='Systolic BP Distribution',
    ...                           xlabel='Systolic BP (mmHg)')
    """
    data = np.asarray(data)
    mean = np.mean(data)
    std = np.std(data, ddof=1)
    
    plt.figure(figsize=(10, 6))
    
    # Histogram
    counts, bin_edges, patches = plt.hist(data, bins=bins, density=True, 
                                          alpha=0.7, edgecolor='black',
                                          label='Data')
    
    # Kurva
    x = np.linspace(data.min(), data.max(), 200)
    plt.plot(x, stats.norm.pdf(x, mean, std), 'r-', linewidth=2,
            label=f'Normal(μ={mean:.1f}, σ={std:.1f})')
    
    plt.xlabel(xlabel, fontsize=12)
    plt.ylabel('Density', fontsize=12)
    plt.title(title, fontsize=14)
    plt.legend(fontsize=11)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()


def compare_distributions(group1: np.ndarray,
                         group2: np.ndarray,
                         label1: str = "Group 1",
                         label2: str = "Group 2",
                         title: str = "Distribution Comparison"):
    """
    Compare two distributions with overlaid histograms and box plots.
    
    Parameters
    ----------
    group1, group2 : array-like
        Data from two groups
    label1, label2 : str
        Labels for the groups
    title : str
        Plot title
    
    Examples
    --------
    >>> compare_distributions(smokers_bp, nonsmokers_bp,
    ...                      label1='Smokers', label2='Non-smokers',
    ...                      title='Blood Pressure Comparison')
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Histogram
    axes[0].hist(group1, bins=20, alpha=0.6, label=label1, edgecolor='black')
    axes[0].hist(group2, bins=20, alpha=0.6, label=label2, edgecolor='black')
    axes[0].set_xlabel('Value', fontsize=12)
    axes[0].set_ylabel('Frequency', fontsize=12)
    axes[0].set_title(f'{title} - Histograms', fontsize=13)
    axes[0].legend()
    axes[0].grid(True, alpha=0.3, axis='y')
    
    # Boxplots
    axes[1].boxplot([group1, group2], labels=[label1, label2])
    axes[1].set_ylabel('Value', fontsize=12)
    axes[1].set_title(f'{title} - Box Plots', fontsize=13)
    axes[1].grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    plt.show()


def calculate_effect_size(group1: np.ndarray, group2: np.ndarray) -> dict:
    """
    Calculate Cohen's d effect size for two groups.
    
    Parameters
    ----------
    group1, group2 : array-like
        Data from two groups
    
    Returns
    -------
    dict
        Effect size (d) and interpretation
    
    Notes
    -----
    Cohen's d = (μ₁ - μ₂) / pooled_std
    
    Interpretation:
    - Small: |d| ≈ 0.2
    - Medium: |d| ≈ 0.5
    - Large: |d| ≈ 0.8
    
    References
    ----------
    - Cohen, J. (1988). Statistical Power Analysis for the Behavioral Sciences.
    
    Examples
    --------
    >>> effect = calculate_effect_size(smokers_bp, nonsmokers_bp)
    >>> print(f"Cohen's d: {effect['cohens_d']:.3f} ({effect['interpretation']})")
    """
    group1 = np.asarray(group1)
    group2 = np.asarray(group2)
    
    n1, n2 = len(group1), len(group2)
    var1, var2 = np.var(group1, ddof=1), np.var(group2, ddof=1)
    
    # STD
    pooled_std = np.sqrt(((n1 - 1) * var1 + (n2 - 1) * var2) / (n1 + n2 - 2))
    
    # Cohen's d
    d = (np.mean(group1) - np.mean(group2)) / pooled_std
    
    # Interpretation
    abs_d = abs(d)
    if abs_d < 0.2:
        interpretation = "negligible"
    elif abs_d < 0.5:
        interpretation = "small"
    elif abs_d < 0.8:
        interpretation = "medium"
    else:
        interpretation = "large"
    
    return {
        'cohens_d': d,
        'interpretation': interpretation,
        'mean_difference': np.mean(group1) - np.mean(group2),
        'pooled_std': pooled_std
    }