import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from sklearn.linear_model import LinearRegression
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from typing import Tuple, Dict, Optional, List


class HealthAnalyzer:
    """
    A comprehensive analyzer for health study datasets.
    
    This class provides methods for:
    - Loading and preprocessing data
    - Descriptive statistics and visualizations
    - Linear regression analysis (simple and multiple)
    - Principal Component Analysis (PCA)
    - Hypothesis testing
    - Advanced relationship analysis
    
    Attributes
    ----------
    data : pd.DataFrame
        The health study dataset
    scaler : StandardScaler
        Scaler for normalizing features
    pca_model : PCA
        Fitted PCA model (if PCA has been performed)
    regression_models : dict
        Dictionary storing fitted regression models
    
    Examples
    --------
    >>> analyzer = HealthAnalyzer('data/health_study_dataset.csv')
    >>> analyzer.descriptive_stats(['age', 'systolic_bp'])
    >>> analyzer.simple_linear_regression('age', 'systolic_bp')
    """
    
    def __init__(self, data_path: Optional[str] = None, data: Optional[pd.DataFrame] = None):
        """
        Initialize the HealthAnalyzer.
        
        Parameters
        ----------
        data_path : str, optional
            Path to CSV file containing health data
        data : pd.DataFrame, optional
            Pre-loaded DataFrame (alternative to data_path)
        
        Raises
        ------
        ValueError
            If neither data_path nor data is provided
        """
        if data is not None:
            self.data = data.copy()
        elif data_path is not None:
            self.data = pd.read_csv(data_path)
        else:
            raise ValueError("Either data_path or data must be provided")
        
        self.scaler = StandardScaler()
        self.pca_model = None
        self.regression_models = {}
        
        print(f"✓ Loaded dataset with {len(self.data)} rows and {len(self.data.columns)} columns")
    
    def descriptive_stats(self, columns: List[str]) -> pd.DataFrame:
        """
        Calculate descriptive statistics for specified columns.
        
        Parameters
        ----------
        columns : list of str
            Column names to analyze
        
        Returns
        -------
        pd.DataFrame
            DataFrame with mean, median, std, min, and max for each column
        
        Examples
        --------
        >>> stats = analyzer.descriptive_stats(['age', 'weight', 'height'])
        """
        return self.data[columns].agg(['mean', 'median', 'std', 'min', 'max']).T
    
    def simple_linear_regression(self, x_col: str, y_col: str, plot: bool = True) -> Dict:
        """
        Perform simple linear regression: y = β₀ + β₁·x
        
        Uses matrix operations: β = (X'X)⁻¹X'y
        
        Parameters
        ----------
        x_col : str
            Name of predictor variable
        y_col : str
            Name of response variable
        plot : bool, default=True
            Whether to plot the regression line
        
        Returns
        -------
        dict
            Dictionary containing:
            - 'coefficients': (intercept, slope)
            - 'r_squared': coefficient of determination
            - 'predictions': predicted y values
            - 'residuals': y - ŷ
        
        Notes
        -----
        The regression is computed using linear algebra:
        X is the design matrix [1, x], and we solve for β in:
        β = (X'X)⁻¹X'y
        
        References
        ----------
        - Hastie, T., Tibshirani, R., & Friedman, J. (2009). 
          The Elements of Statistical Learning. Springer.
        
        Examples
        --------
        >>> results = analyzer.simple_linear_regression('age', 'systolic_bp')
        >>> print(f"R² = {results['r_squared']:.3f}")
        """
        # Ta bort saknade värden
        df_clean = self.data[[x_col, y_col]].dropna()
        
        # Förbered datan
        X = df_clean[x_col].values.reshape(-1, 1)
        y = df_clean[y_col].values
        
        # Lägg till kolumn: X_design = [1, X]
        n = len(X)
        X_design = np.column_stack([np.ones(n), X])
        
        # Linjär algebra: β = (X'X)⁻¹X'y
        XtX = X_design.T @ X_design  # Matrix multiplication
        Xty = X_design.T @ y
        beta = np.linalg.solve(XtX, Xty)  # Solve linear system
        
        intercept, slope = beta
        
        # Predictions & residue
        y_pred = X_design @ beta
        residuals = y - y_pred
        
        # R
        ss_tot = np.sum((y - np.mean(y)) ** 2)
        ss_res = np.sum(residuals ** 2)
        r_squared = 1 - (ss_res / ss_tot)
        
        # Modell
        model_name = f"{y_col}~{x_col}"
        self.regression_models[model_name] = {
            'coefficients': beta,
            'X_col': x_col,
            'y_col': y_col,
            'r_squared': r_squared
        }
        
        # Plot
        if plot:
            plt.figure(figsize=(10, 6))
            plt.scatter(X, y, alpha=0.5, s=30, label='Data')
            plt.plot(X, y_pred, 'r-', linewidth=2, label=f'y = {intercept:.2f} + {slope:.2f}·x')
            plt.xlabel(x_col, fontsize=12)
            plt.ylabel(y_col, fontsize=12)
            plt.title(f'Simple Linear Regression: {y_col} vs {x_col}\nR² = {r_squared:.3f}', 
                     fontsize=14)
            plt.legend()
            plt.grid(True, alpha=0.3)
            plt.tight_layout()
            plt.show()
        
        return {
            'coefficients': (intercept, slope),
            'r_squared': r_squared,
            'predictions': y_pred,
            'residuals': residuals,
            'equation': f'y = {intercept:.2f} + {slope:.2f}·x'
        }
    
    def multiple_linear_regression(self, 
                                   x_cols: List[str], 
                                   y_col: str, 
                                   plot_residuals: bool = True) -> Dict:
        """
        Perform multiple linear regression: y = β₀ + β₁·x₁ + β₂·x₂ + ... + βₖ·xₖ
        
        Uses matrix algebra: β = (X'X)⁻¹X'y where X is the design matrix.
        
        Parameters
        ----------
        x_cols : list of str
            Names of predictor variables
        y_col : str
            Name of response variable
        plot_residuals : bool, default=True
            Whether to plot residual diagnostics
        
        Returns
        -------
        dict
            Dictionary containing:
            - 'coefficients': array of β values
            - 'r_squared': coefficient of determination
            - 'adjusted_r_squared': adjusted R²
            - 'predictions': predicted values
            - 'residuals': residuals
            - 'feature_names': list of predictor names
        
        Notes
        -----
        Multiple regression extends simple regression to multiple predictors.
        The model minimizes the sum of squared residuals using the normal equation:
        β = (X'X)⁻¹X'y
        
        Adjusted R² accounts for the number of predictors:
        R²_adj = 1 - (1 - R²)(n - 1)/(n - k - 1)
        
        References
        ----------
        - Montgomery, D. C., Peck, E. A., & Vining, G. G. (2012).
          Introduction to Linear Regression Analysis. Wiley.
        
        Examples
        --------
        >>> results = analyzer.multiple_linear_regression(['age', 'weight'], 'systolic_bp')
        >>> print(f"Adjusted R² = {results['adjusted_r_squared']:.3f}")
        """
        # Ta bort saknade värden
        df_clean = self.data[x_cols + [y_col]].dropna()
        
        # Förbered data
        X = df_clean[x_cols].values
        y = df_clean[y_col].values
        n, k = X.shape
        
        # Add intercept: X_design = [1, X₁, X₂, ..., Xₖ]
        X_design = np.column_stack([np.ones(n), X])
        
        # Solve normal equation: β = (X'X)⁻¹X'y
        XtX = X_design.T @ X_design
        Xty = X_design.T @ y
        beta = np.linalg.solve(XtX, Xty)
        
        # Predictions and residuals
        y_pred = X_design @ beta
        residuals = y - y_pred
        
        # R-squared
        ss_tot = np.sum((y - np.mean(y)) ** 2)
        ss_res = np.sum(residuals ** 2)
        r_squared = 1 - (ss_res / ss_tot)
        
        # Adjusted R-squared
        adjusted_r_squared = 1 - (1 - r_squared) * (n - 1) / (n - k - 1)
        
        # Store model
        model_name = f"{y_col}~{'+'.join(x_cols)}"
        self.regression_models[model_name] = {
            'coefficients': beta,
            'X_cols': x_cols,
            'y_col': y_col,
            'r_squared': r_squared,
            'adjusted_r_squared': adjusted_r_squared
        }
        
        # Plot residuals
        if plot_residuals:
            fig, axes = plt.subplots(1, 2, figsize=(14, 5))
            
            # Residuals vs Fitted
            axes[0].scatter(y_pred, residuals, alpha=0.5, s=30)
            axes[0].axhline(y=0, color='r', linestyle='--', linewidth=2)
            axes[0].set_xlabel('Fitted values', fontsize=12)
            axes[0].set_ylabel('Residuals', fontsize=12)
            axes[0].set_title('Residuals vs Fitted', fontsize=13)
            axes[0].grid(True, alpha=0.3)
            
            # Q-Q plot
            stats.probplot(residuals, dist="norm", plot=axes[1])
            axes[1].set_title('Normal Q-Q Plot', fontsize=13)
            axes[1].grid(True, alpha=0.3)
            
            plt.tight_layout()
            plt.show()
        
        return {
            'coefficients': beta,
            'feature_names': ['Intercept'] + x_cols,
            'r_squared': r_squared,
            'adjusted_r_squared': adjusted_r_squared,
            'predictions': y_pred,
            'residuals': residuals,
            'n_observations': n,
            'n_predictors': k
        }
    
    def perform_pca(self, 
                   columns: List[str], 
                   n_components: Optional[int] = None,
                   plot: bool = True) -> Dict:
        """
        Perform Principal Component Analysis (PCA) to find patterns in data.
        
        PCA is a dimensionality reduction technique that transforms correlated
        variables into uncorrelated principal components using eigenvalue decomposition
        of the covariance matrix.
        
        Parameters
        ----------
        columns : list of str
            Columns to include in PCA
        n_components : int, optional
            Number of principal components to compute (default: all)
        plot : bool, default=True
            Whether to plot the explained variance
        
        Returns
        -------
        dict
            Dictionary containing:
            - 'principal_components': transformed data
            - 'explained_variance_ratio': proportion of variance explained by each PC
            - 'cumulative_variance': cumulative explained variance
            - 'loadings': component loadings (eigenvectors)
        
        Notes
        -----
        PCA works by:
        1. Standardizing the data (mean=0, std=1)
        2. Computing the covariance matrix Σ = (X'X)/(n-1)
        3. Finding eigenvalues λ and eigenvectors v: Σv = λv
        4. Projecting data onto eigenvectors: Z = Xv
        
        The principal components are ordered by explained variance.
        
        References
        ----------
        - Jolliffe, I. T. (2002). Principal Component Analysis. Springer.
        - Hastie et al. (2009). The Elements of Statistical Learning.
        
        Examples
        --------
        >>> pca_results = analyzer.perform_pca(['age', 'weight', 'height', 'systolic_bp'])
        >>> print(f"First PC explains {pca_results['explained_variance_ratio'][0]:.1%}")
        """
        # Ta bort saknade värden
        df_clean = self.data[columns].dropna()
        
        # Standardisera
        X_scaled = self.scaler.fit_transform(df_clean[columns])
        
        # PCA
        if n_components is None:
            n_components = len(columns)
        
        self.pca_model = PCA(n_components=n_components)
        principal_components = self.pca_model.fit_transform(X_scaled)
        
        # Skapa df
        pc_columns = [f'PC{i+1}' for i in range(n_components)]
        pca_df = pd.DataFrame(
            data=principal_components,
            columns=pc_columns
        )
        
        # Cumulativ beräkning
        explained_var = self.pca_model.explained_variance_ratio_
        cumulative_var = np.cumsum(explained_var)
        
        # Plot
        if plot:
            fig, axes = plt.subplots(1, 2, figsize=(14, 5))
            
            # Scree plot
            axes[0].bar(range(1, n_components + 1), explained_var, alpha=0.7, color='steelblue')
            axes[0].set_xlabel('Principal Component', fontsize=12)
            axes[0].set_ylabel('Explained Variance Ratio', fontsize=12)
            axes[0].set_title('Scree Plot', fontsize=13)
            axes[0].set_xticks(range(1, n_components + 1))
            axes[0].grid(True, alpha=0.3, axis='y')
            # Cumulativ
            axes[1].plot(range(1, n_components + 1), cumulative_var, marker='o', 
                        linewidth=2, markersize=8, color='darkred')
            axes[1].axhline(y=0.8, color='gray', linestyle='--', label='80% threshold')
            axes[1].set_xlabel('Number of Components', fontsize=12)
            axes[1].set_ylabel('Cumulative Explained Variance', fontsize=12)
            axes[1].set_title('Cumulative Explained Variance', fontsize=13)
            axes[1].set_xticks(range(1, n_components + 1))
            axes[1].legend()
            axes[1].grid(True, alpha=0.3)
            
            plt.tight_layout()
            plt.show()
        
        # Komponenter
        loadings = pd.DataFrame(
            self.pca_model.components_.T,
            columns=pc_columns,
            index=columns
        )
        
        return {
            'principal_components': pca_df,
            'explained_variance_ratio': explained_var,
            'cumulative_variance': cumulative_var,
            'loadings': loadings,
            'n_components': n_components
        }
    
    def plot_correlation_heatmap(self, columns: List[str], figsize: Tuple[int, int] = (10, 8)):
        """
        Plot a correlation heatmap for specified columns.
        
        The correlation matrix is computed as: R = (X'X) / (n-1)
        after standardizing X. This shows linear relationships between variables.
        
        Parameters
        ----------
        columns : list of str
            Columns to include in correlation analysis
        figsize : tuple, default=(10, 8)
            Figure size
        
        Notes
        -----
        Correlation coefficient r ranges from -1 to 1:
        - r = 1: perfect positive correlation
        - r = 0: no linear correlation
        - r = -1: perfect negative correlation
        
        Examples
        --------
        >>> analyzer.plot_correlation_heatmap(['age', 'weight', 'systolic_bp', 'cholesterol'])
        """
        df_clean = self.data[columns].dropna()
        correlation_matrix = df_clean.corr()
        
        plt.figure(figsize=figsize)
        sns.heatmap(correlation_matrix, annot=True, fmt='.2f', cmap='coolwarm', 
                   center=0, square=True, linewidths=1, cbar_kws={"shrink": 0.8})
        plt.title('Correlation Matrix', fontsize=15, fontweight='bold')
        plt.tight_layout()
        plt.show()
    
    def analyze_bp_by_age_groups(self, age_bins: List[int] = [0, 40, 60, 100], 
                                 bp_col: str = 'systolic_bp',
                                 plot: bool = True):
        """
        Analyze blood pressure across age groups.
        
        Parameters
        ----------
        age_bins : list of int
            Age boundaries for grouping
        bp_col : str, default='systolic_bp'
            Blood pressure column name
        plot : bool, default=True
            Whether to show visualization
        
        Returns
        -------
        pd.DataFrame
            Summary statistics by age group
        
        Examples
        --------
        >>> summary = analyzer.analyze_bp_by_age_groups([0, 40, 60, 100])
        """
        df = self.data[['age', bp_col]].dropna()
        
        # Åldersgrupper
        df['age_group'] = pd.cut(df['age'], bins=age_bins, 
                                labels=[f'{age_bins[i]}-{age_bins[i+1]}' 
                                       for i in range(len(age_bins)-1)])
        
        # stat/grupp
        summary = df.groupby('age_group', observed=False)[bp_col].agg(['count', 'mean', 'std', 'min', 'max'])
        
        # Visualisering
        if plot:
            plt.figure(figsize=(10, 6))
            df.boxplot(column=bp_col, by='age_group', figsize=(10, 6))
            plt.xlabel('Age Group', fontsize=12)
            plt.ylabel(bp_col, fontsize=12)
            plt.title(f'Blood Pressure Distribution by Age Group', fontsize=14)
            plt.suptitle('')
            plt.grid(True, alpha=0.3, axis='y')
            plt.tight_layout()
            plt.show()
        
        return summary
    
    def analyze_disease_by_gender(self, disease_col: str = 'disease', 
                                  gender_col: str = 'gender',
                                  plot: bool = True):
        """
        Analyze disease prevalence by gender with statistical testing.
        
        Performs a chi-square test to determine if disease prevalence differs
        significantly between genders.
        
        Parameters
        ----------
        disease_col : str, default='disease'
            Disease indicator column
        gender_col : str, default='gender'
            Gender column
        plot : bool, default=True
            Whether to show visualization
        
        Returns
        -------
        dict
            Chi-square test results and prevalence by gender
        
        Notes
        -----
        The chi-square test evaluates:
        H₀: Disease prevalence is independent of gender
        H₁: Disease prevalence depends on gender
        
        References
        ----------
        - Agresti, A. (2002). Categorical Data Analysis. Wiley.
        
        Examples
        --------
        >>> results = analyzer.analyze_disease_by_gender()
        >>> print(f"p-value: {results['p_value']:.4f}")
        """
        df = self.data[[gender_col, disease_col]].dropna()
        
        # Contingency tabell
        contingency_table = pd.crosstab(df[gender_col], df[disease_col])
        
        # Chi-square test
        chi2, p_value, dof, expected = stats.chi2_contingency(contingency_table)
        
        # Prevalence 
        prevalence = df.groupby(gender_col)[disease_col].mean()
        
        # Visualisering
        if plot:
            fig, axes = plt.subplots(1, 2, figsize=(14, 5))
            
            # Barplot
            prevalence.plot(kind='bar', ax=axes[0], color=['steelblue', 'coral'], 
                           edgecolor='black', alpha=0.8)
            axes[0].set_ylabel('Disease Prevalence', fontsize=12)
            axes[0].set_xlabel('Gender', fontsize=12)
            axes[0].set_title('Disease Prevalence by Gender', fontsize=13)
            axes[0].set_xticklabels(axes[0].get_xticklabels(), rotation=0)
            axes[0].grid(True, alpha=0.3, axis='y')
            
            # Stacked barplot
            contingency_norm = contingency_table.div(contingency_table.sum(axis=1), axis=0)
            contingency_norm.plot(kind='bar', stacked=True, ax=axes[1], 
                                color=['lightgreen', 'salmon'], edgecolor='black')
            axes[1].set_ylabel('Proportion', fontsize=12)
            axes[1].set_xlabel('Gender', fontsize=12)
            axes[1].set_title('Disease Distribution by Gender', fontsize=13)
            axes[1].set_xticklabels(axes[1].get_xticklabels(), rotation=0)
            axes[1].legend(title='Disease', labels=['No', 'Yes'])
            
            plt.tight_layout()
            plt.show()
        
        return {
            'contingency_table': contingency_table,
            'chi2_statistic': chi2,
            'p_value': p_value,
            'degrees_of_freedom': dof,
            'prevalence_by_gender': prevalence,
            'significant': p_value < 0.05
        }
    
    def comprehensive_report(self):
        """
        Generate a comprehensive analysis report.
        
        This method runs multiple analyses and creates a summary report
        demonstrating the full capabilities of the HealthAnalyzer class.
        
        Examples
        --------
        >>> analyzer.comprehensive_report()
        """
        print("=" * 70)
        print("COMPREHENSIVE HEALTH ANALYSIS REPORT")
        print("=" * 70)
        print()
        
        # 1. Statistik
        print("1. DESCRIPTIVE STATISTICS")
        print("-" * 70)
        numeric_cols = ['age', 'weight', 'height', 'systolic_bp', 'cholesterol']
        stats = self.descriptive_stats(numeric_cols)
        print(stats.round(2))
        print()
        
        # 2. Korrelation
        print("2. CORRELATION ANALYSIS")
        print("-" * 70)
        self.plot_correlation_heatmap(numeric_cols)
        print()
        
        # 3. Enkel regression
        print("3. SIMPLE LINEAR REGRESSION: Systolic BP vs Age")
        print("-" * 70)
        simple_reg = self.simple_linear_regression('age', 'systolic_bp')
        print(f"Equation: {simple_reg['equation']}")
        print(f"R² = {simple_reg['r_squared']:.4f}")
        print()
        
        # 4. Multipel regression
        print("4. MULTIPLE LINEAR REGRESSION: Systolic BP vs Age + Weight")
        print("-" * 70)
        multi_reg = self.multiple_linear_regression(['age', 'weight'], 'systolic_bp')
        print(f"R² = {multi_reg['r_squared']:.4f}")
        print(f"Adjusted R² = {multi_reg['adjusted_r_squared']:.4f}")
        print()
        
        # 5. PCA
        print("5. PRINCIPAL COMPONENT ANALYSIS")
        print("-" * 70)
        pca_results = self.perform_pca(numeric_cols)
        print(f"First 2 PCs explain {pca_results['cumulative_variance'][1]:.1%} of variance")
        print()
        
        # 6. Åldersgruppanalys
        print("6. BLOOD PRESSURE BY AGE GROUP")
        print("-" * 70)
        age_summary = self.analyze_bp_by_age_groups()
        print(age_summary.round(2))
        print()
        
        # 7. Sjukdom mellan kön
        print("7. DISEASE PREVALENCE BY GENDER")
        print("-" * 70)
        if 'gender' in self.data.columns and 'disease' in self.data.columns:
            disease_results = self.analyze_disease_by_gender()
            print(f"Chi-square statistic: {disease_results['chi2_statistic']:.4f}")
            print(f"p-value: {disease_results['p_value']:.4f}")
            print(f"Significant difference: {disease_results['significant']}")
        print()
        
        print("=" * 70)
        print("REPORT COMPLETE")
        print("=" * 70)
