"""
中际旭创(300308.SZ) 分钟级数据回测交易策略

策略: 双均线交叉 + RSI 过滤
- 短期均线(MA5)上穿长期均线(MA20) 且 RSI < 70 -> 买入
- 短期均线(MA5)下穿长期均线(MA20) 且 RSI > 30 -> 卖出

对比基准: 期初买入、期末卖出的 Buy & Hold 策略
"""

import os
import sys
import warnings
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from dotenv import load_dotenv

warnings.filterwarnings("ignore")

# ─── 配置 ───────────────────────────────────────────────────────
STOCK_CODE = "300308.SZ"
STOCK_NAME = "中际旭创"
FREQ = "5min"  # 5分钟线
INITIAL_CAPITAL = 1_000_000  # 初始资金 100万
COMMISSION_RATE = 0.0003  # 手续费万三
SLIPPAGE = 0.001  # 滑点 0.1%
SHORT_WINDOW = 5  # 短期均线周期
LONG_WINDOW = 20  # 长期均线周期
RSI_PERIOD = 14  # RSI 周期
RSI_UPPER = 70  # RSI 超买阈值
RSI_LOWER = 30  # RSI 超卖阈值


# ─── 数据获取 ─────────────────────────────────────────────────────
def fetch_data_from_tushare(token, start_date, end_date):
    """通过 Tushare 获取分钟级数据"""
    import tushare as ts

    ts.set_token(token)
    pro = ts.pro_api()

    all_data = []
    current = pd.Timestamp(start_date)
    end = pd.Timestamp(end_date)

    # Tushare 分钟数据按天请求
    while current <= end:
        try:
            df = ts.pro_bar(
                ts_code=STOCK_CODE,
                freq=FREQ,
                start_date=current.strftime("%Y-%m-%d %H:%M:%S"),
                end_date=(current + timedelta(days=7)).strftime("%Y-%m-%d %H:%M:%S"),
                asset="E",
            )
            if df is not None and len(df) > 0:
                all_data.append(df)
        except Exception as e:
            print(f"  获取 {current.strftime('%Y-%m-%d')} 数据失败: {e}")
        current += timedelta(days=7)

    if not all_data:
        return None

    data = pd.concat(all_data, ignore_index=True)
    data = data.drop_duplicates(subset=["trade_time"]).sort_values("trade_time")
    data = data.reset_index(drop=True)
    data.rename(
        columns={
            "trade_time": "datetime",
            "open": "open",
            "high": "high",
            "low": "low",
            "close": "close",
            "vol": "volume",
        },
        inplace=True,
    )
    data["datetime"] = pd.to_datetime(data["datetime"])
    return data[["datetime", "open", "high", "low", "close", "volume"]]


def generate_simulated_data(start_date, end_date):
    """生成模拟的分钟级K线数据 (用于无法连接 Tushare 时)"""
    print("  [INFO] 使用模拟数据进行回测演示")
    np.random.seed(42)

    trading_days = pd.bdate_range(start=start_date, end=end_date)
    all_rows = []

    # 中际旭创近期价格约 80-150 区间
    price = 100.0

    for day in trading_days:
        # A股交易时段: 9:30-11:30, 13:00-15:00
        morning = pd.date_range(
            start=day + timedelta(hours=9, minutes=30),
            end=day + timedelta(hours=11, minutes=25),
            freq="5min",
        )
        afternoon = pd.date_range(
            start=day + timedelta(hours=13, minutes=0),
            end=day + timedelta(hours=14, minutes=55),
            freq="5min",
        )
        times = morning.append(afternoon)

        for t in times:
            # 带趋势的随机游走
            ret = np.random.normal(0.0001, 0.003)
            price *= 1 + ret
            price = max(price, 30.0)

            high = price * (1 + abs(np.random.normal(0, 0.001)))
            low = price * (1 - abs(np.random.normal(0, 0.001)))
            open_p = low + (high - low) * np.random.random()
            volume = np.random.randint(500, 5000) * 100

            all_rows.append(
                {
                    "datetime": t,
                    "open": round(open_p, 2),
                    "high": round(high, 2),
                    "low": round(low, 2),
                    "close": round(price, 2),
                    "volume": volume,
                }
            )

    return pd.DataFrame(all_rows)


def load_data():
    """加载数据: 优先使用 Tushare, 失败则使用模拟数据"""
    load_dotenv()
    token = os.getenv("TUSHARE_TOKEN", "")

    end_date = datetime.now().strftime("%Y%m%d")
    start_date = (datetime.now() - timedelta(days=180)).strftime("%Y%m%d")

    print(f"回测区间: {start_date} ~ {end_date}")

    if token and token != "your_tushare_token_here":
        print("正在通过 Tushare 获取数据...")
        try:
            data = fetch_data_from_tushare(token, start_date, end_date)
            if data is not None and len(data) > 0:
                print(f"  成功获取 {len(data)} 条分钟级记录")
                return data
        except Exception as e:
            print(f"  Tushare 获取失败: {e}")

    print("正在生成模拟数据...")
    return generate_simulated_data(start_date, end_date)


# ─── 技术指标计算 ─────────────────────────────────────────────────
def compute_indicators(df):
    """计算技术指标: MA短期/长期, RSI"""
    df = df.copy()
    df["ma_short"] = df["close"].rolling(window=SHORT_WINDOW).mean()
    df["ma_long"] = df["close"].rolling(window=LONG_WINDOW).mean()

    # RSI
    delta = df["close"].diff()
    gain = delta.where(delta > 0, 0.0)
    loss = (-delta).where(delta < 0, 0.0)
    avg_gain = gain.rolling(window=RSI_PERIOD).mean()
    avg_loss = loss.rolling(window=RSI_PERIOD).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    df["rsi"] = 100 - (100 / (1 + rs))

    # 交叉信号
    df["signal"] = 0
    df.loc[df["ma_short"] > df["ma_long"], "signal"] = 1
    df.loc[df["ma_short"] <= df["ma_long"], "signal"] = -1

    df.dropna(inplace=True)
    df.reset_index(drop=True, inplace=True)
    return df


# ─── 回测引擎 ─────────────────────────────────────────────────────
def backtest_strategy(df):
    """
    双均线交叉 + RSI 过滤策略回测
    买入: MA短上穿MA长 且 RSI < RSI_UPPER
    卖出: MA短下穿MA长 且 RSI > RSI_LOWER
    """
    capital = INITIAL_CAPITAL
    position = 0  # 持仓股数
    trades = []
    equity_curve = []

    prev_signal = df.iloc[0]["signal"]

    for i in range(1, len(df)):
        row = df.iloc[i]
        curr_signal = row["signal"]
        price = row["close"]
        rsi = row["rsi"]

        # 金叉买入
        if prev_signal <= 0 and curr_signal > 0 and position == 0 and rsi < RSI_UPPER:
            cost_price = price * (1 + SLIPPAGE)
            shares = int(capital / cost_price / 100) * 100  # A股100股整数倍
            if shares > 0:
                cost = shares * cost_price
                commission = max(cost * COMMISSION_RATE, 5)
                capital -= cost + commission
                position = shares
                trades.append(
                    {
                        "datetime": row["datetime"],
                        "action": "BUY",
                        "price": round(cost_price, 2),
                        "shares": shares,
                        "commission": round(commission, 2),
                        "capital": round(capital, 2),
                    }
                )

        # 死叉卖出
        elif prev_signal >= 0 and curr_signal < 0 and position > 0 and rsi > RSI_LOWER:
            sell_price = price * (1 - SLIPPAGE)
            revenue = position * sell_price
            commission = max(revenue * COMMISSION_RATE, 5)
            capital += revenue - commission
            trades.append(
                {
                    "datetime": row["datetime"],
                    "action": "SELL",
                    "price": round(sell_price, 2),
                    "shares": position,
                    "commission": round(commission, 2),
                    "capital": round(capital, 2),
                }
            )
            position = 0

        # 记录每个时刻的总资产
        total_equity = capital + position * price
        equity_curve.append(
            {"datetime": row["datetime"], "equity": total_equity, "price": price}
        )

        prev_signal = curr_signal

    # 期末如果还有持仓, 按最后价格平仓
    if position > 0:
        last_price = df.iloc[-1]["close"] * (1 - SLIPPAGE)
        revenue = position * last_price
        commission = max(revenue * COMMISSION_RATE, 5)
        capital += revenue - commission
        trades.append(
            {
                "datetime": df.iloc[-1]["datetime"],
                "action": "SELL(END)",
                "price": round(last_price, 2),
                "shares": position,
                "commission": round(commission, 2),
                "capital": round(capital, 2),
            }
        )
        position = 0
        equity_curve[-1]["equity"] = capital

    return capital, trades, pd.DataFrame(equity_curve)


def backtest_buy_and_hold(df):
    """Buy & Hold 基准策略: 期初买入, 期末卖出"""
    capital = INITIAL_CAPITAL
    first_price = df.iloc[0]["close"] * (1 + SLIPPAGE)
    shares = int(capital / first_price / 100) * 100
    cost = shares * first_price
    commission = max(cost * COMMISSION_RATE, 5)
    capital -= cost + commission

    equity_curve = []
    for i in range(len(df)):
        row = df.iloc[i]
        total = capital + shares * row["close"]
        equity_curve.append({"datetime": row["datetime"], "equity": total})

    last_price = df.iloc[-1]["close"] * (1 - SLIPPAGE)
    revenue = shares * last_price
    commission = max(revenue * COMMISSION_RATE, 5)
    final_capital = capital + revenue - commission

    return final_capital, pd.DataFrame(equity_curve)


# ─── 绩效分析 ─────────────────────────────────────────────────────
def compute_metrics(equity_df, label):
    """计算策略绩效指标"""
    equity = equity_df["equity"].values
    returns = np.diff(equity) / equity[:-1]

    total_return = (equity[-1] - equity[0]) / equity[0]
    trading_days = len(set(equity_df["datetime"].dt.date)) if "datetime" in equity_df else 180
    annualized_return = (1 + total_return) ** (252 / max(trading_days, 1)) - 1
    volatility = np.std(returns) * np.sqrt(252 * 48)  # 48个5分钟/天
    sharpe = annualized_return / volatility if volatility > 0 else 0

    # 最大回撤
    cummax = np.maximum.accumulate(equity)
    drawdown = (cummax - equity) / cummax
    max_drawdown = np.max(drawdown)

    return {
        "策略": label,
        "期末资金": f"¥{equity[-1]:,.2f}",
        "总收益率": f"{total_return * 100:.2f}%",
        "年化收益率": f"{annualized_return * 100:.2f}%",
        "年化波动率": f"{volatility * 100:.2f}%",
        "Sharpe比率": f"{sharpe:.3f}",
        "最大回撤": f"{max_drawdown * 100:.2f}%",
    }


# ─── 可视化 ─────────────────────────────────────────────────────
def plot_results(df, strategy_equity, bnh_equity, trades, output_path):
    """绘制回测结果图表"""
    plt.rcParams["font.sans-serif"] = ["SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    fig, axes = plt.subplots(4, 1, figsize=(16, 20), sharex=False)
    fig.suptitle(
        f"{STOCK_NAME}({STOCK_CODE}) Minute-Level Backtest (Recent 6 Months)",
        fontsize=16,
        fontweight="bold",
    )

    # 1. 价格 + 均线 + 买卖信号
    ax1 = axes[0]
    ax1.plot(df["datetime"], df["close"], label="Close", alpha=0.8, linewidth=0.5)
    ax1.plot(
        df["datetime"], df["ma_short"], label=f"MA{SHORT_WINDOW}", alpha=0.7, linewidth=0.8
    )
    ax1.plot(
        df["datetime"], df["ma_long"], label=f"MA{LONG_WINDOW}", alpha=0.7, linewidth=0.8
    )

    buy_trades = [t for t in trades if t["action"] == "BUY"]
    sell_trades = [t for t in trades if "SELL" in t["action"]]
    if buy_trades:
        ax1.scatter(
            [t["datetime"] for t in buy_trades],
            [t["price"] for t in buy_trades],
            marker="^",
            color="red",
            s=80,
            label="Buy",
            zorder=5,
        )
    if sell_trades:
        ax1.scatter(
            [t["datetime"] for t in sell_trades],
            [t["price"] for t in sell_trades],
            marker="v",
            color="green",
            s=80,
            label="Sell",
            zorder=5,
        )
    ax1.set_title("Price & Moving Averages & Trade Signals")
    ax1.legend(loc="upper left")
    ax1.grid(True, alpha=0.3)

    # 2. RSI
    ax2 = axes[1]
    ax2.plot(df["datetime"], df["rsi"], label="RSI", color="purple", linewidth=0.5)
    ax2.axhline(y=RSI_UPPER, color="r", linestyle="--", alpha=0.5, label=f"Overbought({RSI_UPPER})")
    ax2.axhline(y=RSI_LOWER, color="g", linestyle="--", alpha=0.5, label=f"Oversold({RSI_LOWER})")
    ax2.fill_between(df["datetime"], RSI_UPPER, 100, alpha=0.1, color="red")
    ax2.fill_between(df["datetime"], 0, RSI_LOWER, alpha=0.1, color="green")
    ax2.set_title("RSI Indicator")
    ax2.set_ylim(0, 100)
    ax2.legend(loc="upper left")
    ax2.grid(True, alpha=0.3)

    # 3. 资金曲线对比
    ax3 = axes[2]
    ax3.plot(
        strategy_equity["datetime"],
        strategy_equity["equity"],
        label="MA Crossover + RSI Strategy",
        linewidth=1,
    )
    ax3.plot(
        bnh_equity["datetime"],
        bnh_equity["equity"],
        label="Buy & Hold",
        linewidth=1,
        linestyle="--",
    )
    ax3.axhline(y=INITIAL_CAPITAL, color="gray", linestyle=":", alpha=0.5, label="Initial Capital")
    ax3.set_title("Equity Curve Comparison")
    ax3.legend(loc="upper left")
    ax3.grid(True, alpha=0.3)
    ax3.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f"¥{x:,.0f}"))

    # 4. 回撤曲线
    ax4 = axes[3]
    for equity_df, label, color in [
        (strategy_equity, "Strategy", "blue"),
        (bnh_equity, "Buy & Hold", "orange"),
    ]:
        eq = equity_df["equity"].values
        cummax = np.maximum.accumulate(eq)
        dd = (cummax - eq) / cummax * 100
        ax4.fill_between(equity_df["datetime"], dd, alpha=0.3, label=label, color=color)
    ax4.set_title("Drawdown (%)")
    ax4.legend(loc="upper left")
    ax4.grid(True, alpha=0.3)
    ax4.invert_yaxis()

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"\n[Chart saved] {output_path}")


# ─── 主程序 ─────────────────────────────────────────────────────
def main():
    print("=" * 70)
    print(f"  {STOCK_NAME}({STOCK_CODE}) 分钟级数据回测")
    print(f"  策略: 双均线交叉(MA{SHORT_WINDOW}/MA{LONG_WINDOW}) + RSI({RSI_PERIOD})过滤")
    print(f"  初始资金: ¥{INITIAL_CAPITAL:,.0f}")
    print("=" * 70)

    # 1. 加载数据
    print("\n[1/4] 加载数据...")
    data = load_data()
    print(f"  数据量: {len(data)} 条 | "
          f"时间范围: {data['datetime'].min()} ~ {data['datetime'].max()}")

    # 2. 计算指标
    print("\n[2/4] 计算技术指标...")
    df = compute_indicators(data)
    print(f"  有效数据: {len(df)} 条 (去除均线预热期)")

    # 3. 回测
    print("\n[3/4] 运行回测...")
    strategy_capital, trades, strategy_equity = backtest_strategy(df)
    bnh_capital, bnh_equity = backtest_buy_and_hold(df)

    # 确保两个 equity 曲线长度对齐
    min_len = min(len(strategy_equity), len(bnh_equity))
    strategy_equity = strategy_equity.iloc[:min_len].reset_index(drop=True)
    bnh_equity = bnh_equity.iloc[:min_len].reset_index(drop=True)

    # 4. 绩效对比
    print("\n[4/4] 绩效分析...")
    strategy_metrics = compute_metrics(strategy_equity, "双均线+RSI策略")
    bnh_metrics = compute_metrics(bnh_equity, "Buy & Hold")

    # 输出结果
    print("\n" + "=" * 70)
    print("  回测结果对比")
    print("=" * 70)
    metrics_df = pd.DataFrame([strategy_metrics, bnh_metrics])
    print(metrics_df.to_string(index=False))

    # 交易明细
    print(f"\n  策略交易次数: {len(trades)} 笔")
    if trades:
        trades_df = pd.DataFrame(trades)
        print("\n  交易明细 (前20笔):")
        print(trades_df.head(20).to_string(index=False))

    # 胜率统计
    buy_prices = [t["price"] for t in trades if t["action"] == "BUY"]
    sell_prices = [t["price"] for t in trades if "SELL" in t["action"]]
    pairs = min(len(buy_prices), len(sell_prices))
    if pairs > 0:
        wins = sum(1 for i in range(pairs) if sell_prices[i] > buy_prices[i])
        print(f"\n  交易对数: {pairs} | 盈利: {wins} | 亏损: {pairs - wins} | 胜率: {wins/pairs*100:.1f}%")

    # 绘图
    output_path = os.path.join(os.path.dirname(__file__), "backtest_result.png")
    print("\n生成图表...")
    plot_results(df, strategy_equity, bnh_equity, trades, output_path)

    print("\n" + "=" * 70)
    print("  回测完成!")
    print("=" * 70)


if __name__ == "__main__":
    main()
