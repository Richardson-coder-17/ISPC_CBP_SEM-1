"""
================================================================================
ISPC Course-Based Project: Fitting Normal Distribution to Daily Returns of NSE Stocks (v2)
================================================================================
Subject: Introduction to Statistics, Probability, and Calculus (ISPC)

Target Stocks (NSE Tickers):
- Automobile: MARUTI.NS (Maruti Suzuki India Ltd.)
- Group/Conglomerate: RELIANCE.NS (Reliance Industries Ltd.)
- Pharmaceuticals: MANKIND.NS (Mankind Pharma Ltd.)
- Banking: SBIN.NS (State Bank of India)
- Consumer Goods: TATACONSUM.NS (Tata Consumer Products Ltd.)
================================================================================

Author: ISPC Course Project
Date: 2025
Version: 2.0
================================================================================
"""

import pandas as pd
import numpy as np
import scipy.stats as stats
import matplotlib.pyplot as plt
import seaborn as sns
import yfinance as yf
import argparse
from datetime import datetime
import warnings
import os

# Suppress warnings for cleaner output
warnings.filterwarnings('ignore')

# ============================================================================
# CONFIGURATION SECTION
# ============================================================================
CONFIG = {
    'tickers': {
        'Automobile': 'MARUTI.NS',
        'Reliance Group': 'RELIANCE.NS',
        'Pharma': 'MANKIND.NS',
        'Banking': 'SBIN.NS',
        'Consumer Goods': 'TATACONSUM.NS'
    },
    'start_date': '2022-01-01',
    'end_date': '2025-01-01',
    'risk_free_rate': 0.065,  # 6.5% annual risk-free rate (India 10Y G-Sec)
    'confidence_level': 0.95,
    'min_samples': 30,
    'alpha': 0.05,
    'output_dir': 'analysis_output',
    'fig_dpi': 300,
    'volatility_windows': [30, 60, 90]  # Rolling window periods in days
}

# ============================================================================
# HELPER FUNCTIONS
# ============================================================================

def fetch_historical_data(tickers, start_date, end_date):
    """
    Fetch historical market data from Yahoo Finance.
    
    Args:
        tickers: List of ticker symbols
        start_date: Start date string (YYYY-MM-DD)
        end_date: End date string (YYYY-MM-DD)
    
    Returns:
        pandas.DataFrame: Adjusted closing prices
    """
    print(f"\nFetching data from {start_date} to {end_date}...")
    try:
        data = yf.download(tickers, start=start_date, end=end_date, progress=False)
        if data.empty:
            raise ValueError("No data retrieved from Yahoo Finance")
        return data['Close']
    except Exception as e:
        print(f"⚠️  Error fetching data: {e}")
        return None

def calculate_returns(prices):
    """
    Calculate daily logarithmic returns.
    R_t = ln(P_t / P_{t-1})
    
    Args:
        prices: pandas.Series of closing prices
    
    Returns:
        pandas.Series: Daily log returns
    """
    returns = np.log(prices / prices.shift(1)).dropna()
    return returns

def calculate_rolling_metrics(returns, windows):
    """
    Calculate rolling volatility and returns for different time windows.
    
    Args:
        returns: pandas.Series of daily returns
        windows: List of window periods in days
    
    Returns:
        dict: Rolling metrics for each window
    """
    rolling_metrics = {}
    for window in windows:
        rolling_vol = returns.rolling(window=window).std() * np.sqrt(252)  # Annualized
        rolling_ret = returns.rolling(window=window).mean() * 252  # Annualized
        rolling_metrics[window] = {
            'volatility': rolling_vol,
            'return': rolling_ret
        }
    return rolling_metrics

def calculate_var_cvar(returns, confidence_level):
    """
    Calculate Value at Risk (VaR) and Conditional VaR (CVaR/Expected Shortfall).
    
    Args:
        returns: pandas.Series of daily returns
        confidence_level: Confidence level (e.g., 0.95)
    
    Returns:
        dict: VaR and CVaR values
    """
    alpha = 1 - confidence_level
    var = np.percentile(returns, alpha * 100)
    cvar = returns[returns <= var].mean()  # Expected shortfall
    return {'var': var, 'cvar': cvar}

def calculate_sharpe_ratio(returns, risk_free_rate):
    """
    Calculate annualized Sharpe ratio.
    
    Args:
        returns: pandas.Series of daily returns
        risk_free_rate: Annual risk-free rate
    
    Returns:
        float: Annualized Sharpe ratio
    """
    daily_rf = risk_free_rate / 252
    excess_returns = returns - daily_rf
    sharpe = excess_returns.mean() / returns.std() * np.sqrt(252)
    return sharpe

def calculate_max_drawdown(prices):
    """
    Calculate maximum drawdown from price series.
    
    Args:
        prices: pandas.Series of closing prices
    
    Returns:
        float: Maximum drawdown percentage
    """
    cumulative = (1 + returns_from_prices(prices)).cumprod()
    running_max = cumulative.cummax()
    drawdown = (cumulative - running_max) / running_max
    return drawdown.min()

def returns_from_prices(prices):
    """Convert prices to returns."""
    return prices / prices.shift(1) - 1

def run_normality_tests(returns, alpha=0.05):
    """
    Run comprehensive normality tests on return series.
    
    Args:
        returns: pandas.Series of returns
        alpha: Significance level
    
    Returns:
        dict: Results from all normality tests
    """
    n = len(returns)
    mu, sigma = returns.mean(), returns.std()
    
    # Descriptive statistics
    skewness = stats.skew(returns)
    kurtosis = stats.kurtosis(returns)
    
    # Normality tests
    jb_stat, jb_p = stats.jarque_bera(returns)
    shapiro_stat, shapiro_p = stats.shapiro(returns)
    anderson_stat, anderson_critical, anderson_sig = stats.anderson(returns, dist='norm')
    ks_stat, ks_p = stats.kstest(returns, lambda x: stats.norm.cdf(x, mu, sigma))
    # Note: lilliefors test removed - use K-S test with fitted parameters instead
    
    # Determine normality based on multiple tests
    normality_results = {
        'sample_size': n,
        'skewness': skewness,
        'kurtosis': kurtosis,
        'jb_stat': jb_stat,
        'jb_p': jb_p,
        'shapiro_stat': shapiro_stat,
        'shapiro_p': shapiro_p,
        'anderson_stat': anderson_stat,
        'anderson_critical': anderson_critical,
        'anderson_sig': anderson_sig,
        'ks_stat': ks_stat,
        'ks_p': ks_p,
        'is_normal': jb_p > alpha and shapiro_p > alpha and anderson_stat < anderson_critical[-1]
    }
    
    return normality_results

def calculate_all_metrics(returns, config):
    """
    Calculate all statistical metrics for a return series.
    
    Args:
        returns: pandas.Series of daily returns
        config: Configuration dictionary
    
    Returns:
        dict: All calculated metrics
    """
    mu = returns.mean()
    sigma = returns.std()
    
    # Normality tests
    normality = run_normality_tests(returns, config['alpha'])
    
    # Risk metrics
    var_cvar = calculate_var_cvar(returns, config['confidence_level'])
    
    # Performance metrics
    sharpe = calculate_sharpe_ratio(returns, config['risk_free_rate'])
    
    # Annualized metrics
    annualized_return = mu * 252
    annualized_volatility = sigma * np.sqrt(252)
    
    # Max drawdown
    max_dd = calculate_max_drawdown(returns_from_prices(returns).cumsum() + 1)
    
    return {
        'mean_daily': mu,
        'std_daily': sigma,
        'annualized_return': annualized_return,
        'annualized_volatility': annualized_volatility,
        'sharpe_ratio': sharpe,
        'skewness': normality['skewness'],
        'kurtosis': normality['kurtosis'],
        'var_95': var_cvar['var'],
        'cvar_95': var_cvar['cvar'],
        'max_drawdown': max_dd,
        'is_normal': normality['is_normal'],
        'jb_p': normality['jb_p'],
        'shapiro_p': normality['shapiro_p'],
        'anderson_stat': normality['anderson_stat'],
        'anderson_critical': normality['anderson_critical'][-1]
    }

# ============================================================================
# PLOTTING FUNCTIONS
# ============================================================================

def plot_histograms_with_pdf(returns, tickers, config):
    """
    Plot empirical histograms with fitted normal PDF curves.
    
    Args:
        returns: pandas.DataFrame of returns
        tickers: dict of sector to ticker
        config: Configuration dictionary
    """
    n_plots = len([t for t in tickers.values() if t in returns.columns])
    n_cols = min(3, n_plots)
    n_rows = (n_plots + n_cols - 1) // n_cols
    
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(16, 5 * n_rows))
    if n_plots == 1:
        axes = np.array([[axes]])
    elif n_rows == 1:
        axes = axes.reshape(1, -1)
    else:
        axes = axes.reshape(n_rows, -1)
    
    color_palette = sns.color_palette('husl', n_plots)
    
    for idx, (sector, ticker) in enumerate(tickers.items()):
        if ticker not in returns.columns:
            continue
        
        ax = axes[idx // n_cols, idx % n_cols]
        r = returns[ticker]
        mu, sigma = r.mean(), r.std()
        
        # Histogram
        sns.histplot(r, kde=False, stat="density", bins=40, 
                    color=color_palette[idx], edgecolor='black', alpha=0.6, ax=ax)
        
        # Normal PDF
        x = np.linspace(r.min(), r.max(), 200)
        pdf = stats.norm.pdf(x, mu, sigma)
        ax.plot(x, pdf, 'r-', lw=2.5, label=f'N({mu:.4f}, {sigma:.4f}²)')
        
        # Add skewness and kurtosis info
        skew = stats.skew(r)
        kurt = stats.kurtosis(r)
        ax.text(0.02, 0.98, f'Skew: {skew:.3f}\nKurt: {kurt:.3f}', 
               transform=ax.transAxes, fontsize=9, verticalalignment='top',
               bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
        
        ax.set_title(f'{sector} ({ticker})', fontsize=11, fontweight='bold')
        ax.set_xlabel('Daily Log Return')
        ax.set_ylabel('Probability Density')
        ax.legend(loc='upper right', fontsize=8)
        ax.grid(True, linestyle='--', alpha=0.5)
    
    # Hide unused subplots
    for idx in range(n_plots, n_rows * n_cols):
        fig.delaxes(axes[idx // n_cols, idx % n_cols])
    
    plt.suptitle('Empirical Return Distributions vs. Fitted Normal Curves', 
                fontsize=14, fontweight='bold', y=0.98)
    plt.tight_layout()
    plt.savefig(f'{config["output_dir"]}/histograms_with_pdf.png', dpi=config['fig_dpi'])
    print("✓ Saved: histograms_with_pdf.png")
    plt.close()

def plot_qq_plots(returns, tickers, config):
    """
    Generate Q-Q plots for normality verification.
    
    Args:
        returns: pandas.DataFrame of returns
        tickers: dict of sector to ticker
        config: Configuration dictionary
    """
    n_plots = len([t for t in tickers.values() if t in returns.columns])
    n_cols = min(3, n_plots)
    n_rows = (n_plots + n_cols - 1) // n_cols
    
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(16, 5 * n_rows))
    if n_plots == 1:
        axes = np.array([[axes]])
    elif n_rows == 1:
        axes = axes.reshape(1, -1)
    else:
        axes = axes.reshape(n_rows, -1)
    
    for idx, (sector, ticker) in enumerate(tickers.items()):
        if ticker not in returns.columns:
            continue
        
        ax = axes[idx // n_cols, idx % n_cols]
        stats.probplot(returns[ticker], dist="norm", plot=ax)
        ax.set_title(f'{sector} ({ticker})', fontsize=11, fontweight='bold')
        ax.grid(True, linestyle='--', alpha=0.5)
    
    # Hide unused subplots
    for idx in range(n_plots, n_rows * n_cols):
        fig.delaxes(axes[idx // n_cols, idx % n_cols])
    
    plt.suptitle('Q-Q Plots: Theoretical Quantiles vs. Sample Quantiles', 
                fontsize=14, fontweight='bold', y=0.98)
    plt.tight_layout()
    plt.savefig(f'{config["output_dir"]}/qq_plots.png', dpi=config['fig_dpi'])
    print("✓ Saved: qq_plots.png")
    plt.close()

def plot_combined_qq_plot(returns, tickers, config):
    """
    Create a combined Q-Q plot for all stocks.
    
    Args:
        returns: pandas.DataFrame of returns
        tickers: dict of sector to ticker
        config: Configuration dictionary
    """
    fig, ax = plt.subplots(figsize=(10, 10))
    
    color_palette = sns.color_palette('husl', len(tickers))
    
    for idx, (sector, ticker) in enumerate(tickers.items()):
        if ticker not in returns.columns:
            continue
        # Use different line styles for each stock
        stats.probplot(returns[ticker], dist="norm", plot=ax)
    
    ax.set_title('Combined Q-Q Plots: All Stocks', fontsize=14, fontweight='bold')
    ax.grid(True, linestyle='--', alpha=0.5)
    
    # Create custom legend
    handles = [plt.Line2D([0], [0], marker='o', color='w', 
                         markerfacecolor=color_palette[idx], markersize=8)
              for idx in range(len(tickers))]
    labels = [f"{sector} ({ticker})" for sector, ticker in tickers.items() 
             if ticker in returns.columns]
    ax.legend(handles, labels, title="Sectors", loc='lower right')
    
    plt.tight_layout()
    plt.savefig(f'{config["output_dir"]}/combined_qq_plot.png', dpi=config['fig_dpi'])
    print("✓ Saved: combined_qq_plot.png")
    plt.close()

def plot_rolling_volatility(returns, rolling_metrics, tickers, config):
    """
    Plot rolling volatility over time.
    
    Args:
        returns: pandas.DataFrame of returns
        rolling_metrics: dict of rolling metrics
        tickers: dict of sector to ticker
        config: Configuration dictionary
    """
    fig, axes = plt.subplots(len(tickers), 1, figsize=(14, 4 * len(tickers)))
    if len(tickers) == 1:
        axes = [axes]
    
    color_palette = sns.color_palette('husl', len(tickers))
    
    for idx, (sector, ticker) in enumerate(tickers.items()):
        if ticker not in returns.columns:
            continue
        
        ax = axes[idx] if len(tickers) > 1 else axes[0]
        r = returns[ticker]
        
        # Plot returns
        ax.plot(r.index, r, 'b-', alpha=0.5, label='Daily Returns', linewidth=0.5)
        ax.axhline(0, color='black', linestyle='--', alpha=0.3)
        
        # Plot rolling volatility
        if 30 in rolling_metrics:
            ax_twin = ax.twinx()
            ax_twin.plot(rolling_metrics[30]['volatility'].index, 
                        rolling_metrics[30]['volatility'], 
                        'r-', linewidth=2, label='30-day Rolling Vol (Annualized)')
            ax_twin.set_ylabel('Volatility', color='r')
            ax_twin.tick_params(axis='y', labelcolor='r')
        
        ax.set_title(f'{sector} ({ticker})', fontsize=11, fontweight='bold')
        ax.set_xlabel('Date')
        ax.set_ylabel('Daily Returns')
        ax.grid(True, linestyle='--', alpha=0.3)
        
        if idx == 0:
            ax.legend(loc='upper left')
            if 30 in rolling_metrics:
                ax_twin.legend(loc='upper right')
    
    plt.suptitle('Daily Returns with Rolling Volatility', 
                fontsize=14, fontweight='bold', y=0.98)
    plt.tight_layout()
    plt.savefig(f'{config["output_dir"]}/rolling_volatility.png', dpi=config['fig_dpi'])
    print("✓ Saved: rolling_volatility.png")
    plt.close()

def plot_correlation_heatmap(returns, config):
    """
    Plot correlation heatmap of returns.
    
    Args:
        returns: pandas.DataFrame of returns
        config: Configuration dictionary
    """
    available_tickers = [t for t in CONFIG['tickers'].values() if t in returns.columns]
    if len(available_tickers) < 2:
        print("⚠️  Not enough data for correlation heatmap")
        return
    
    corr_matrix = returns[available_tickers].corr()
    
    fig, ax = plt.subplots(figsize=(10, 8))
    mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
    
    sns.heatmap(corr_matrix, mask=mask, annot=True, cmap='RdBu_r', center=0,
               square=True, linewidths=1, cbar_kws={"shrink": 0.8},
               fmt='.2f', ax=ax, vmin=-1, vmax=1)
    
    ax.set_title('Correlation Matrix of Daily Returns', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(f'{config["output_dir"]}/correlation_heatmap.png', dpi=config['fig_dpi'])
    print("✓ Saved: correlation_heatmap.png")
    plt.close()

def plot_returns_comparison(returns, tickers, config):
    """
    Plot returns comparison across all stocks.
    
    Args:
        returns: pandas.DataFrame of returns
        tickers: dict of sector to ticker
        config: Configuration dictionary
    """
    fig, ax = plt.subplots(figsize=(14, 8))
    
    color_palette = sns.color_palette('husl', len(tickers))
    
    for idx, (sector, ticker) in enumerate(tickers.items()):
        if ticker not in returns.columns:
            continue
        r = returns[ticker]
        ax.plot(r.index, r.cumsum() * 100, label=f'{sector} ({ticker})', 
               linewidth=1.5, color=color_palette[idx % len(color_palette)])
    
    ax.axhline(0, color='black', linestyle='--', alpha=0.3)
    ax.set_title('Cumulative Returns Over Time', fontsize=14, fontweight='bold')
    ax.set_xlabel('Date')
    ax.set_ylabel('Cumulative Return (%)')
    ax.legend(loc='upper left', fontsize=9)
    ax.grid(True, linestyle='--', alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(f'{config["output_dir"]}/cumulative_returns.png', dpi=config['fig_dpi'])
    print("✓ Saved: cumulative_returns.png")
    plt.close()

# ============================================================================
# MAIN ANALYSIS FUNCTION
# ============================================================================

def main():
    """Main function to run the complete analysis."""
    print("=" * 80)
    print(" " * 20 + "ISPC Course Project: Normal Distribution Analysis v2.0")
    print("=" * 80)
    
    # Create output directory
    os.makedirs(CONFIG['output_dir'], exist_ok=True)
    
    # Fetch data
    print("\n" + "=" * 80)
    print(" 1. FETCHING HISTORICAL MARKET DATA")
    print("=" * 80)
    
    raw_data = fetch_historical_data(
        list(CONFIG['tickers'].values()),
        CONFIG['start_date'],
        CONFIG['end_date']
    )
    
    if raw_data is None or raw_data.empty:
        print("❌ Failed to fetch data. Exiting...")
        return
    
    # Calculate returns
    returns = calculate_returns(raw_data)
    
    # Calculate rolling metrics
    print("\nCalculating rolling volatility metrics...")
    rolling_metrics = calculate_rolling_metrics(returns, CONFIG['volatility_windows'])
    
    # Calculate all metrics for each stock
    print("\n" + "=" * 80)
    print(" 2. CALCULATING DESCRIPTIVE STATISTICS & NORMALITY TESTS")
    print("=" * 80)
    
    all_metrics = []
    
    for sector, ticker in CONFIG['tickers'].items():
        if ticker not in returns.columns:
            print(f"\n⚠️  {ticker} data not available, skipping...")
            continue
        
        r = returns[ticker]
        
        if len(r) < CONFIG['min_samples']:
            print(f"\n⚠️  {ticker} has insufficient data ({len(r)} samples), skipping...")
            continue
        
        metrics = calculate_all_metrics(r, CONFIG)
        metrics['sector'] = sector
        metrics['ticker'] = ticker
        metrics['sample_size'] = len(r)
        all_metrics.append(metrics)
        
        print(f"\n{sector} ({ticker}):")
        print(f"  Sample Size: {metrics['sample_size']}")
        print(f"  Mean Daily Return: {metrics['mean_daily']*100:.4f}%")
        print(f"  Annualized Return: {metrics['annualized_return']*100:.2f}%")
        print(f"  Annualized Volatility: {metrics['annualized_volatility']*100:.2f}%")
        print(f"  Sharpe Ratio: {metrics['sharpe_ratio']:.4f}")
        print(f"  Skewness: {metrics['skewness']:.4f}")
        print(f"  Kurtosis: {metrics['kurtosis']:.4f}")
        print(f"  VaR (95%): {metrics['var_95']*100:.2f}%")
        print(f"  CVaR (95%): {metrics['cvar_95']*100:.2f}%")
        print(f"  Max Drawdown: {metrics['max_drawdown']*100:.2f}%")
        print(f"  Normal Distribution: {'✓ Yes' if metrics['is_normal'] else '✗ No (Fat-Tailed)'}")
    
    # Create summary DataFrame
    summary_df = pd.DataFrame(all_metrics)
    print("\n" + "=" * 80)
    print(" 3. SUMMARY STATISTICS TABLE")
    print("=" * 80)
    print(summary_df.to_string(index=False))
    
    # Save summary to CSV
    summary_df.to_csv(f'{CONFIG["output_dir"]}/summary_statistics.csv', index=False)
    print(f"\n✓ Saved: summary_statistics.csv")
    
    # Save raw data
    returns.to_csv(f'{CONFIG["output_dir"]}/daily_returns.csv')
    print(f"✓ Saved: daily_returns.csv")
    
    # Generate visualizations
    print("\n" + "=" * 80)
    print(" 4. GENERATING VISUALIZATIONS")
    print("=" * 80)
    
    plot_histograms_with_pdf(returns, CONFIG['tickers'], CONFIG)
    plot_qq_plots(returns, CONFIG['tickers'], CONFIG)
    plot_combined_qq_plot(returns, CONFIG['tickers'], CONFIG)
    plot_rolling_volatility(returns, rolling_metrics, CONFIG['tickers'], CONFIG)
    plot_correlation_heatmap(returns, CONFIG)
    plot_returns_comparison(returns, CONFIG['tickers'], CONFIG)
    
    print("\n" + "=" * 80)
    print(" " * 25 + "ANALYSIS COMPLETE!")
    print("=" * 80)
    print(f"\nAll output files saved to: {CONFIG['output_dir']}/")
    print("\nGenerated files:")
    print("  - summary_statistics.csv")
    print("  - daily_returns.csv")
    print("  - histograms_with_pdf.png")
    print("  - qq_plots.png")
    print("  - combined_qq_plot.png")
    print("  - rolling_volatility.png")
    print("  - correlation_heatmap.png")
    print("  - cumulative_returns.png")

# ============================================================================
# COMMAND LINE INTERFACE
# ============================================================================

def parse_arguments():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description='ISPC Course Project: Normal Distribution Analysis for NSE Stocks',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python nse_normal_curve_analysis_v2.py
  python nse_normal_curve_analysis_v2.py --start 2023-01-01 --end 2024-12-31
  python nse_normal_curve_analysis_v2.py --output custom_output
        """
    )
    
    parser.add_argument('--start', type=str, default=CONFIG['start_date'],
                       help=f'Start date (YYYY-MM-DD). Default: {CONFIG["start_date"]}')
    parser.add_argument('--end', type=str, default=CONFIG['end_date'],
                       help=f'End date (YYYY-MM-DD). Default: {CONFIG["end_date"]}')
    parser.add_argument('--output', type=str, default=CONFIG['output_dir'],
                       help=f'Output directory. Default: {CONFIG["output_dir"]}')
    parser.add_argument('--risk-free', type=float, default=CONFIG['risk_free_rate'],
                       help=f'Annual risk-free rate. Default: {CONFIG["risk_free_rate"]}')
    parser.add_argument('--alpha', type=float, default=CONFIG['alpha'],
                       help=f'Significance level for normality tests. Default: {CONFIG["alpha"]}')
    
    return parser.parse_args()

if __name__ == '__main__':
    # Parse command line arguments
    args = parse_arguments()
    
    # Update configuration with command line arguments
    CONFIG['start_date'] = args.start
    CONFIG['end_date'] = args.end
    CONFIG['output_dir'] = args.output
    CONFIG['risk_free_rate'] = args.risk_free
    CONFIG['alpha'] = args.alpha
    
    # Run main analysis
    main()
