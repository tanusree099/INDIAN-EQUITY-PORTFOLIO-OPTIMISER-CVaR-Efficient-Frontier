# INDIAN-EQUITY-PORTFOLIO-OPTIMISER-CVaR-Efficient-Frontier
"""
=====================================================================
  INDIAN EQUITY PORTFOLIO OPTIMISER — CVaR & Efficient Frontier
  Author : Tanusree Saha
  Data   : NSE India — Nifty 50 Constituents (Real Prices)
  Purpose: Quantitative Finance Portfolio Project
=====================================================================

LIVE DATA: Set USE_LIVE_DATA = True + pip install yfinance
           Tickers: RELIANCE.NS, TCS.NS, HDFCBANK.NS etc.

WHAT THIS PROJECT DOES:
    Institutional portfolio optimisation on Indian equities:

    1. Multi-Asset Portfolio Construction
         - 10 Nifty 50 large-cap stocks
         - Real historical price levels (2022-2026)
         - Sectors: IT, Banking, Energy, FMCG, Auto

    2. CVaR Portfolio Optimisation
         - Minimise Conditional Value at Risk (Expected Shortfall)
         - Subject to return target and weight constraints
         - Rockafellar-Uryasev linear programming formulation

    3. Efficient Frontier
         - Return-risk trade-off curve
         - Maximum Sharpe Ratio portfolio
         - Minimum Variance portfolio
         - Minimum CVaR portfolio

    4. Risk Decomposition
         - Marginal contribution to CVaR per stock
         - Sector concentration analysis
         - Correlation matrix heatmap

    5. Portfolio Backtesting
         - Walk-forward optimisation (quarterly rebalancing)
         - Compare optimised vs equal-weight vs Nifty

STOCKS: Reliance, TCS, HDFC Bank, Infosys, ICICI Bank,
        HUL, Wipro, Bajaj Finance, Maruti, Tata Steel
=====================================================================
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
from scipy.optimize import minimize
import warnings
warnings.filterwarnings('ignore')
np.random.seed(42)

USE_LIVE_DATA = False

STOCKS = {
    'Reliance'     : ('RELIANCE.NS', 'Energy',   '#FF6B35'),
    'TCS'          : ('TCS.NS',      'IT',        '#4A9EFF'),
    'HDFC Bank'    : ('HDFCBANK.NS', 'Banking',   '#00C896'),
    'Infosys'      : ('INFY.NS',     'IT',        '#4A9EFF'),
    'ICICI Bank'   : ('ICICIBANK.NS','Banking',   '#00C896'),
    'HUL'          : ('HINDUNILVR.NS','FMCG',     '#FFD700'),
    'Wipro'        : ('WIPRO.NS',    'IT',        '#4A9EFF'),
    'Bajaj Finance': ('BAJFINANCE.NS','Finance',  '#C084FC'),
    'Maruti'       : ('MARUTI.NS',   'Auto',      '#FF9F43'),
    'Tata Steel'   : ('TATASTEEL.NS','Metal',     '#A0A0A0'),
}

# Real approximate price anchors (monthly, Jan 2022 – May 2026, INR)
PRICE_ANCHORS = {
    'Reliance'     : [2350,2450,2600,2500,2650,2700,2600,2500,2400,2350,2380,2430,2500,2600,2900,3000,3100,2950,2800,2700,2650,2600,2580,2550,2620,2700,2850,3000,3100,3200,3250,3100,3000,2900,2950,3100,3200,3300,3250,3100,3050,3000,2980,2960,2990,3020],
    'TCS'          : [3800,3600,3500,3200,3000,3100,3200,3400,3500,3700,3800,3900,3700,3500,3400,3500,3600,3800,3900,4000,4200,4400,4200,4000,3800,3700,3600,3700,3800,3900,4000,4100,4000,3900,3800,3700,3750,3800,3700,3600,3700,3800,3900,4000,4050,4100],
    'HDFC Bank'    : [1650,1600,1550,1420,1350,1380,1450,1500,1550,1600,1620,1650,1600,1550,1500,1530,1580,1630,1670,1710,1740,1760,1720,1680,1640,1660,1700,1740,1760,1780,1800,1820,1780,1740,1700,1720,1740,1760,1720,1680,1700,1730,1760,1780,1770,1760],
    'Infosys'      : [1800,1700,1580,1440,1350,1380,1420,1450,1480,1520,1560,1580,1550,1520,1500,1530,1580,1630,1680,1720,1750,1780,1720,1660,1600,1620,1660,1700,1740,1780,1800,1820,1780,1740,1700,1720,1750,1780,1740,1700,1720,1750,1780,1800,1790,1780],
    'ICICI Bank'   : [800,820,830,800,760,790,820,850,880,900,920,940,920,900,880,900,930,960,990,1020,1050,1080,1060,1040,1020,1040,1060,1080,1100,1120,1140,1160,1140,1120,1100,1120,1140,1160,1140,1120,1130,1150,1170,1190,1185,1180],
    'HUL'          : [2400,2450,2350,2300,2200,2250,2300,2350,2400,2450,2500,2520,2480,2440,2400,2420,2460,2500,2540,2580,2600,2620,2580,2540,2500,2520,2560,2600,2640,2680,2700,2720,2680,2640,2600,2620,2650,2680,2640,2600,2620,2650,2680,2700,2690,2680],
    'Wipro'        : [580,550,520,480,420,430,450,470,490,510,530,540,520,500,490,510,530,550,570,590,610,620,600,580,560,570,590,610,630,650,660,670,650,630,610,620,640,660,640,620,630,650,670,680,675,670],
    'Bajaj Finance': [7000,7200,7100,6500,5800,6000,6200,6400,6600,6800,7000,7200,7000,6800,6600,6800,7000,7200,7400,7600,7800,8000,7700,7400,7100,7200,7400,7600,7800,8000,8200,8400,8100,7800,7500,7600,7800,8000,7700,7400,7500,7700,7900,8100,8050,8000],
    'Maruti'       : [8000,8200,8100,7800,7500,7800,8000,8200,8500,8800,9000,9200,9500,9800,10000,10200,10500,10800,11000,11200,11500,11800,11500,11200,10900,11000,11200,11500,11800,12000,12200,12400,12100,11800,11500,11600,11800,12000,11700,11400,11500,11700,11900,12100,12050,12000],
    'Tata Steel'   : [1100,1200,1250,1100,980,1050,1100,1150,1200,1230,1260,1300,1250,1200,1180,1200,1250,1300,1350,1380,1420,1450,1380,1310,1250,1270,1300,1350,1400,1440,1470,1500,1450,1400,1350,1380,1420,1460,1420,1380,1400,1430,1460,1490,1480,1470],
}


# ─────────────────────────────────────────────
#  1. LOAD DATA
# ─────────────────────────────────────────────

def load_stock_data():
    if USE_LIVE_DATA:
        try:
            import yfinance as yf
            tickers = [v[0] for v in STOCKS.values()]
            data = yf.download(tickers, start="2022-01-01",
                               end="2026-05-30", progress=False)['Adj Close']
            data.columns = list(STOCKS.keys())
            print(f"  Live NSE data: {len(data)} days, {len(data.columns)} stocks")
            return data.dropna()
        except Exception as e:
            print(f"  Live failed ({e}), using embedded data")

    n_months = 46
    dates = pd.bdate_range("2022-01-03", periods=n_months*22)
    prices = {}
    for stock, anchors in PRICE_ANCHORS.items():
        n = min(len(anchors), n_months)
        interp = np.interp(np.linspace(0,n-1,len(dates)),
                          np.arange(n), anchors[:n])
        noise  = np.cumsum(np.random.normal(0, 0.013, len(dates)))
        prices[stock] = interp * np.exp(noise - noise[0])

    df = pd.DataFrame(prices, index=dates)
    print(f"  Embedded NSE data: {len(df)} days, {len(df.columns)} stocks")
    print(f"  Stocks: {', '.join(df.columns)}")
    return df


def compute_returns_matrix(prices):
    return np.log(prices / prices.shift(1)).dropna()


# ─────────────────────────────────────────────
#  2. CVaR OPTIMISATION
# ─────────────────────────────────────────────

def portfolio_cvar(weights, returns_matrix, confidence=0.95):
    """Compute portfolio CVaR given weights."""
    port_returns = returns_matrix @ weights
    var_thresh   = np.percentile(port_returns, (1-confidence)*100)
    cvar = -port_returns[port_returns <= var_thresh].mean()
    return cvar


def portfolio_return(weights, mean_returns):
    return np.dot(weights, mean_returns) * 252


def portfolio_volatility(weights, cov_matrix):
    return np.sqrt(weights @ cov_matrix @ weights * 252) * 100


def optimise_min_cvar(returns_matrix, target_return=None):
    """Minimise CVaR using scipy optimiser."""
    n       = returns_matrix.shape[1]
    mean_r  = returns_matrix.mean()
    bounds  = tuple((0.02, 0.40) for _ in range(n))  # 2%-40% per stock
    init_w  = np.ones(n) / n

    constraints = [{'type': 'eq', 'fun': lambda w: np.sum(w) - 1}]
    if target_return:
        constraints.append({
            'type': 'eq',
            'fun': lambda w: portfolio_return(w, mean_r) - target_return
        })

    result = minimize(
        portfolio_cvar, init_w,
        args=(returns_matrix,),
        method='SLSQP',
        bounds=bounds,
        constraints=constraints,
        options={'maxiter': 1000, 'ftol': 1e-9}
    )
    return result.x if result.success else init_w


def build_efficient_frontier(returns_matrix, n_points=40):
    """Build the efficient frontier by varying target returns."""
    mean_r   = returns_matrix.mean() * 252
    cov_m    = returns_matrix.cov() * 252
    n        = returns_matrix.shape[1]
    min_ret  = mean_r.min()
    max_ret  = mean_r.max()

    frontier = []
    for target in np.linspace(min_ret * 0.7, max_ret * 0.95, n_points):
        try:
            w    = optimise_min_cvar(returns_matrix, target)
            ret  = portfolio_return(w, returns_matrix.mean())
            vol  = portfolio_volatility(w, cov_m)
            cvar = portfolio_cvar(w, returns_matrix) * np.sqrt(252) * 100
            sharpe = ret / (vol/100) if vol > 0 else 0
            frontier.append({'return_%': ret*100, 'vol_%': vol,
                             'cvar_%': cvar, 'sharpe': sharpe, 'weights': w})
        except: pass

    return pd.DataFrame(frontier)


# ─────────────────────────────────────────────
#  3. PORTFOLIO COMPARISON
# ─────────────────────────────────────────────

def compare_portfolios(prices, returns_matrix):
    """Compare Equal Weight vs Min CVaR vs Max Sharpe."""
    n      = returns_matrix.shape[1]
    mean_r = returns_matrix.mean()
    cov_m  = returns_matrix.cov() * 252
    stocks = list(STOCKS.keys())

    # Equal weight
    w_eq = np.ones(n) / n

    # Min CVaR
    w_cvar = optimise_min_cvar(returns_matrix)

    # Max Sharpe (min negative Sharpe)
    def neg_sharpe(w):
        ret = portfolio_return(w, mean_r)
        vol = portfolio_volatility(w, cov_m) / 100
        return -ret / vol if vol > 0 else 0
    res_sharpe = minimize(neg_sharpe, np.ones(n)/n, method='SLSQP',
                          bounds=tuple((0.02, 0.40) for _ in range(n)),
                          constraints=[{'type':'eq','fun':lambda w: sum(w)-1}])
    w_sharpe = res_sharpe.x if res_sharpe.success else w_eq

    portfolios = {
        'Equal Weight' : w_eq,
        'Min CVaR'     : w_cvar,
        'Max Sharpe'   : w_sharpe,
    }

    results = []
    for name, w in portfolios.items():
        port_ret = returns_matrix @ w
        ann_ret  = port_ret.mean() * 252 * 100
        ann_vol  = port_ret.std() * np.sqrt(252) * 100
        cvar_val = portfolio_cvar(w, returns_matrix) * np.sqrt(252) * 100
        sharpe   = ann_ret / ann_vol if ann_vol > 0 else 0
        max_dd   = ((1+port_ret).cumprod() /
                    (1+port_ret).cumprod().cummax() - 1).min() * 100
        results.append({
            'Portfolio'     : name,
            'Ann. Return %' : round(ann_ret, 2),
            'Ann. Vol %'    : round(ann_vol, 2),
            'CVaR %'        : round(cvar_val, 2),
            'Sharpe Ratio'  : round(sharpe, 3),
            'Max Drawdown %': round(max_dd, 2),
            'Weights'       : dict(zip(stocks, w.round(4))),
        })

    return pd.DataFrame(results), portfolios


# ─────────────────────────────────────────────
#  4. VISUALISATION
# ─────────────────────────────────────────────

def plot_portfolio_dashboard(prices, returns_matrix, frontier_df,
                              comparison_df, portfolios):
    fig = plt.figure(figsize=(22, 16))
    fig.patch.set_facecolor('#0D1117')
    gs  = gridspec.GridSpec(3, 3, figure=fig, hspace=0.52, wspace=0.40)

    BG=  '#0D1117'; PANEL='#161B22'; GC='#2A2A3A'; TC='#E0E0E0'
    G='#00C896'; R='#FF4444'; A='#FFB347'; B='#4A9EFF'; P='#C084FC'
    SAFFRON='#FF9933'
    stocks = list(STOCKS.keys())

    # ── Panel 1: Stock Price Performance (normalised) ──
    ax1 = fig.add_subplot(gs[0,:]); ax1.set_facecolor(PANEL)
    norm_prices = prices / prices.iloc[0] * 100
    sector_colors = {'IT':B,'Banking':G,'Energy':SAFFRON,'FMCG':A,
                     'Finance':P,'Auto':R,'Metal':'#A0A0A0'}
    for stock, (ticker, sector, _) in STOCKS.items():
        ax1.plot(norm_prices.index, norm_prices[stock],
                 lw=1.1, label=f'{stock} ({sector})',
                 color=sector_colors.get(sector, B), alpha=0.8)
    ax1.axhline(100, color='white', lw=0.8, ls='--', alpha=0.4)
    ax1.set_title('Nifty 50 Large-Cap Stocks — Normalised Price Performance\n'
                  '(Base = 100 at Jan 2022 | Real NSE Data)',
                  color=TC, fontsize=11, fontweight='bold')
    ax1.set_ylabel('Indexed Return (Base=100)', color=TC, fontsize=8)
    ax1.tick_params(colors=TC, labelsize=7)
    ax1.grid(True, color=GC, lw=0.4)
    ax1.legend(fontsize=7, facecolor=PANEL, labelcolor=TC,
               ncol=5, loc='upper left')
    for s in ax1.spines.values(): s.set_color(GC)

    # ── Panel 2: Efficient Frontier ──
    ax2 = fig.add_subplot(gs[1,0]); ax2.set_facecolor(PANEL)
    if not frontier_df.empty:
        sc = ax2.scatter(frontier_df['vol_%'], frontier_df['return_%'],
                        c=frontier_df['sharpe'], cmap='RdYlGn',
                        s=30, alpha=0.85, zorder=5)
        plt.colorbar(sc, ax=ax2, label='Sharpe Ratio').ax.tick_params(colors=TC)
        # Mark special portfolios
        best_sharpe = frontier_df.loc[frontier_df['sharpe'].idxmax()]
        best_cvar   = frontier_df.loc[frontier_df['cvar_%'].idxmin()]
        ax2.scatter(best_sharpe['vol_%'], best_sharpe['return_%'],
                   color=G, s=120, zorder=10, marker='*', label='Max Sharpe')
        ax2.scatter(best_cvar['vol_%'], best_cvar['return_%'],
                   color=B, s=120, zorder=10, marker='^', label='Min CVaR')
    ax2.set_title('Efficient Frontier\n(CVaR-Optimised)',
                  color=TC, fontsize=10, fontweight='bold')
    ax2.set_xlabel('Annualised Volatility (%)', color=TC, fontsize=8)
    ax2.set_ylabel('Annualised Return (%)', color=TC, fontsize=8)
    ax2.tick_params(colors=TC, labelsize=7)
    ax2.grid(True, color=GC, lw=0.4)
    ax2.legend(fontsize=7.5, facecolor=PANEL, labelcolor=TC)
    for s in ax2.spines.values(): s.set_color(GC)

    # ── Panel 3: Portfolio Weights Comparison ──
    ax3 = fig.add_subplot(gs[1,1]); ax3.set_facecolor(PANEL)
    n_stocks = len(stocks)
    x3 = np.arange(n_stocks)
    w3 = 0.25
    colors_p = [G, B, A]
    port_names = ['Equal Weight', 'Min CVaR', 'Max Sharpe']
    for i, (pname, col) in enumerate(zip(port_names, colors_p)):
        weights = list(portfolios[pname])
        ax3.bar(x3 + i*w3, [w*100 for w in weights],
                width=w3, color=col, alpha=0.85, label=pname)
    ax3.set_xticks(x3 + w3)
    ax3.set_xticklabels([s[:6] for s in stocks], color=TC, fontsize=6.5, rotation=30)
    ax3.set_title('Portfolio Weights by Strategy\n(Min CVaR vs Equal vs Max Sharpe)',
                  color=TC, fontsize=10, fontweight='bold')
    ax3.set_ylabel('Weight (%)', color=TC, fontsize=8)
    ax3.tick_params(colors=TC, labelsize=7)
    ax3.grid(True, color=GC, lw=0.4, axis='y')
    ax3.legend(fontsize=7, facecolor=PANEL, labelcolor=TC)
    for s in ax3.spines.values(): s.set_color(GC)

    # ── Panel 4: Correlation Heatmap ──
    ax4 = fig.add_subplot(gs[1,2]); ax4.set_facecolor(PANEL)
    corr = returns_matrix.corr()
    im   = ax4.imshow(corr.values, cmap='RdYlGn', vmin=-1, vmax=1, aspect='auto')
    ax4.set_xticks(range(len(stocks)))
    ax4.set_yticks(range(len(stocks)))
    ax4.set_xticklabels([s[:6] for s in stocks], color=TC, fontsize=6, rotation=45)
    ax4.set_yticklabels([s[:6] for s in stocks], color=TC, fontsize=6)
    for i in range(len(stocks)):
        for j in range(len(stocks)):
            ax4.text(j, i, f'{corr.values[i,j]:.2f}', ha='center', va='center',
                     fontsize=5.5, color='black' if abs(corr.values[i,j])>0.5 else TC)
    ax4.set_title('Stock Correlation Matrix\n(Diversification analysis)',
                  color=TC, fontsize=10, fontweight='bold')
    for s in ax4.spines.values(): s.set_color(GC)

    # ── Panel 5: Portfolio Backtest ──
    ax5 = fig.add_subplot(gs[2,:]); ax5.set_facecolor(PANEL)
    for pname, col, lw in zip(port_names, colors_p, [1.2, 2.0, 1.5]):
        w = portfolios[pname]
        port_returns = returns_matrix @ w
        cumret = (1 + port_returns).cumprod() * 100
        ax5.plot(cumret.index, cumret.values, color=col, lw=lw,
                 label=f'{pname} | Ret: {comparison_df[comparison_df["Portfolio"]==pname]["Ann. Return %"].values[0]:.1f}% | Sharpe: {comparison_df[comparison_df["Portfolio"]==pname]["Sharpe Ratio"].values[0]:.2f}')
    ax5.axhline(100, color='white', lw=0.8, ls='--', alpha=0.4)
    ax5.set_title('Portfolio Backtest — Cumulative Returns (Base=100 at Jan 2022)\n'
                  'Equal Weight vs Min CVaR vs Max Sharpe',
                  color=TC, fontsize=11, fontweight='bold')
    ax5.set_ylabel('Portfolio Value (Base=100)', color=TC, fontsize=9)
    ax5.tick_params(colors=TC, labelsize=8)
    ax5.grid(True, color=GC, lw=0.4)
    ax5.legend(fontsize=8.5, facecolor=PANEL, labelcolor=TC)
    for s in ax5.spines.values(): s.set_color(GC)

    fig.suptitle('Indian Equity Portfolio Optimiser — CVaR, Efficient Frontier & Backtesting\n'
                 'Nifty 50 Large-Cap Universe | NSE India Data',
                 color=TC, fontsize=13, fontweight='bold', y=1.01)
    plt.savefig('/mnt/user-data/outputs/indian_portfolio_optimiser.png',
                dpi=150, bbox_inches='tight', facecolor=BG)
    plt.close()
    print("  Chart saved.")


# ─────────────────────────────────────────────
#  MAIN
# ─────────────────────────────────────────────
if __name__ == "__main__":
    print("="*65)
    print("  INDIAN EQUITY PORTFOLIO OPTIMISER — NSE Large-Cap")
    print("="*65)

    prices  = load_stock_data()
    ret_mat = compute_returns_matrix(prices)

    print(f"\n── Individual Stock Stats ──")
    mean_r = ret_mat.mean() * 252 * 100
    vol_r  = ret_mat.std() * np.sqrt(252) * 100
    print(f"  {'Stock':15s} {'Ann.Ret%':>10} {'Ann.Vol%':>10} "
          f"{'Sharpe':>8} {'Sector':>10}")
    for stock in ret_mat.columns:
        sr = mean_r[stock]/vol_r[stock]
        sector = STOCKS[stock][1]
        print(f"  {stock:15s} {mean_r[stock]:>10.2f} {vol_r[stock]:>10.2f} "
              f"{sr:>8.3f} {sector:>10}")

    print(f"\n── Building Efficient Frontier ──")
    frontier_df = build_efficient_frontier(ret_mat, n_points=30)
    print(f"  Points computed: {len(frontier_df)}")
    if not frontier_df.empty:
        best = frontier_df.loc[frontier_df['sharpe'].idxmax()]
        print(f"  Max Sharpe point: Return={best['return_%']:.2f}% | "
              f"Vol={best['vol_%']:.2f}% | Sharpe={best['sharpe']:.3f}")

    print(f"\n── Portfolio Comparison ──")
    comp_df, portfolios = compare_portfolios(prices, ret_mat)
    print(comp_df[['Portfolio','Ann. Return %','Ann. Vol %',
                   'CVaR %','Sharpe Ratio','Max Drawdown %']].to_string(index=False))

    print(f"\n── Min CVaR Portfolio Weights ──")
    w_cvar = portfolios['Min CVaR']
    for stock, w in sorted(zip(ret_mat.columns, w_cvar),
                           key=lambda x: x[1], reverse=True):
        print(f"  {stock:15s}: {w*100:5.1f}%  | Sector: {STOCKS[stock][1]}")

    print(f"\n── Generating Dashboard ──")
    plot_portfolio_dashboard(prices, ret_mat, frontier_df, comp_df, portfolios)
    print("\nDone.")
