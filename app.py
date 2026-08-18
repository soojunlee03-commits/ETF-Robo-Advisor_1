import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
import yfinance as yf
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler


# 강사가 나중에 점수 기준을 쉽게 바꿀 수 있도록 점수표를 한곳에 모아둡니다.
FINANCIAL_SCORE_RULES = {
    "investment_period": {
        "1년 미만": 10,
        "1~3년": 35,
        "3~5년": 55,
        "5~10년": 75,
        "10년 이상": 95,
    },
    "investment_experience": {
        "없음": 10,
        "1년 미만": 30,
        "1~3년": 50,
        "3~5년": 70,
        "5년 이상": 90,
    },
    "income_stability": {
        "매우 불안정": 10,
        "불안정": 30,
        "보통": 50,
        "안정적": 75,
        "매우 안정적": 95,
    },
    "investment_goal": {
        "비상자금 마련": 10,
        "주택 구입": 35,
        "자녀 교육": 45,
        "은퇴 준비": 60,
        "장기 자산 증식": 85,
    },
}

BEHAVIORAL_SCORE_RULES = {
    "market_drop_action": {
        "즉시 매도한다": 10,
        "일부 매도한다": 35,
        "그대로 보유한다": 75,
        "추가 매수한다": 90,
    },
    "app_check_frequency": {
        "거의 확인하지 않음": 90,
        "1회": 80,
        "2~3회": 60,
        "4~5회": 40,
        "수시로 확인": 20,
    },
}

INVESTOR_TYPE_RULES = [
    {
        "min": 0,
        "max": 30,
        "type": "안정형",
        "description": (
            "원금 손실에 매우 민감한 편으로, 큰 변동성을 감수하기 어렵습니다. "
            "수익률보다 자산을 안정적으로 지키는 방향의 설명이 더 적합합니다."
        ),
    },
    {
        "min": 31,
        "max": 50,
        "type": "안정추구형",
        "description": (
            "어느 정도 수익은 원하지만 손실 가능성이 커지면 부담을 느낄 수 있습니다. "
            "주식형 자산보다 채권이나 현금성 자산의 역할을 함께 이해하는 것이 중요합니다."
        ),
    },
    {
        "min": 51,
        "max": 70,
        "type": "균형형",
        "description": (
            "수익과 위험의 균형을 함께 고려할 수 있는 투자자입니다. "
            "주식과 채권처럼 성격이 다른 자산을 섞어 변동성을 조절하는 접근이 어울립니다."
        ),
    },
    {
        "min": 71,
        "max": 85,
        "type": "적극형",
        "description": (
            "장기 수익을 위해 일정 수준의 시장 변동을 감수할 수 있는 편입니다. "
            "다만 단기 하락기에 계획 없이 매매하지 않도록 기준을 정해두는 것이 좋습니다."
        ),
    },
    {
        "min": 86,
        "max": 100,
        "type": "공격형",
        "description": (
            "높은 수익을 기대하며 큰 가격 변동도 비교적 감수할 수 있는 투자자입니다. "
            "위험자산 비중이 커질 수 있으므로 최대 손실 가능성을 숫자로 확인하는 습관이 필요합니다."
        ),
    },
]

RISK_RETURN_GUIDE = {
    "안정형": {"min": 0.0, "max": 3.0},
    "안정추구형": {"min": 2.0, "max": 5.0},
    "균형형": {"min": 4.0, "max": 7.0},
    "적극형": {"min": 6.0, "max": 10.0},
    "공격형": {"min": 8.0, "max": 15.0},
}

ETF_UNIVERSE = [
    "SPY",
    "QQQ",
    "SCHD",
    "VIG",
    "SOXX",
    "IWM",
    "BND",
    "IEF",
    "TLT",
    "HYG",
    "GLD",
    "DBC",
    "VNQ",
    "XLP",
    "XLV",
    "BIL",
    "XLK",
    "VTV",
    "AGG",
    "SHY",
]

# Sharpe Ratio 계산에 사용할 기본 연간 무위험수익률입니다.
# 나중에 FRED 데이터로 바꿀 수 있도록 기본값을 한곳에서 관리합니다.
RISK_FREE_RATE = 0.03
KMEANS_RANDOM_STATE = 42


def clamp_score(score):
    """계산된 점수가 0~100 범위를 벗어나지 않도록 정리합니다."""
    return max(0, min(100, round(score)))


def calculate_age_score(age):
    """나이는 참고 변수로만 사용하기 위해 낮은 비중으로 점수화합니다."""
    if age < 30:
        return 85
    if age < 45:
        return 75
    if age < 60:
        return 55
    return 35


def calculate_financial_score(age, investment_period, max_loss, investment_experience, income_stability, investment_goal):
    """Financial Profile 응답을 0~100점으로 변환합니다."""
    max_loss_score = max_loss * 2
    weighted_score = (
        calculate_age_score(age) * 0.10
        + FINANCIAL_SCORE_RULES["investment_period"][investment_period] * 0.25
        + max_loss_score * 0.25
        + FINANCIAL_SCORE_RULES["investment_experience"][investment_experience] * 0.15
        + FINANCIAL_SCORE_RULES["income_stability"][income_stability] * 0.15
        + FINANCIAL_SCORE_RULES["investment_goal"][investment_goal] * 0.10
    )
    return clamp_score(weighted_score)


def reverse_slider_score(value):
    """1은 높은 점수, 5는 낮은 점수가 되도록 행동위험 문항을 뒤집어 계산합니다."""
    return 100 - ((value - 1) * 20)


def calculate_behavioral_score(market_drop_action, fomo_level, loss_stress, app_check_frequency):
    """Behavioral Profile 응답을 0~100점으로 변환합니다."""
    weighted_score = (
        BEHAVIORAL_SCORE_RULES["market_drop_action"][market_drop_action] * 0.35
        + reverse_slider_score(fomo_level) * 0.25
        + reverse_slider_score(loss_stress) * 0.25
        + BEHAVIORAL_SCORE_RULES["app_check_frequency"][app_check_frequency] * 0.15
    )
    return clamp_score(weighted_score)


def calculate_final_risk_score(financial_score, behavioral_score):
    """Financial Score 60%, Behavioral Score 40%로 최종 점수를 계산합니다."""
    return clamp_score(financial_score * 0.60 + behavioral_score * 0.40)


def classify_investor_type(final_risk_score):
    """최종 Risk Score에 맞는 투자자 유형과 설명을 찾습니다."""
    for rule in INVESTOR_TYPE_RULES:
        if rule["min"] <= final_risk_score <= rule["max"]:
            return rule["type"], rule["description"]
    return "분류 필요", "점수 기준을 확인해주세요."


def format_won(amount):
    """금액을 천 단위 구분기호가 있는 원화 문자열로 바꿉니다."""
    return f"{round(amount):,}원"


def calculate_future_value(current_amount, monthly_saving, years, annual_return):
    """월복리와 매월 말 적립을 가정해 예상 미래가치를 계산합니다."""
    months = int(years * 12)
    monthly_return = annual_return / 100 / 12

    if months <= 0:
        return current_amount

    current_future_value = current_amount * ((1 + monthly_return) ** months)

    if monthly_return == 0:
        saving_future_value = monthly_saving * months
    else:
        saving_future_value = monthly_saving * (((1 + monthly_return) ** months - 1) / monthly_return)

    return current_future_value + saving_future_value


def calculate_required_annual_return(current_amount, monthly_saving, years, target_amount):
    """목표금액 달성에 필요한 연수익률을 이분 탐색으로 계산합니다."""
    if years <= 0:
        return None, "투자 기간이 0년이면 필요한 연수익률을 계산할 수 없습니다."

    if target_amount <= current_amount:
        return 0.0, "현재 투자 가능 금액만으로 이미 목표금액을 달성했습니다."

    if current_amount <= 0 and monthly_saving <= 0:
        return None, "현재 투자금과 월 적립금이 모두 0원이면 목표금액을 달성할 수 없습니다."

    low_rate = -99.0
    high_rate = 100.0
    high_value = calculate_future_value(current_amount, monthly_saving, years, high_rate)

    if high_value < target_amount:
        return None, "연 100% 수익률을 가정해도 목표금액에 도달하지 못해 계산 범위를 벗어납니다."

    for _ in range(80):
        mid_rate = (low_rate + high_rate) / 2
        mid_value = calculate_future_value(current_amount, monthly_saving, years, mid_rate)

        if mid_value < target_amount:
            low_rate = mid_rate
        else:
            high_rate = mid_rate

    return high_rate, None


def explain_target_return_vs_risk(target_return, investor_type, final_risk_score):
    """투자성향 대비 목표수익률이 높은지 낮은지 설명합니다."""
    guide = RISK_RETURN_GUIDE.get(investor_type)
    if guide is None:
        return "투자자 유형 기준을 찾을 수 없어 목표수익률 적합성을 설명하기 어렵습니다."

    if target_return > guide["max"]:
        return (
            f"현재 Risk Score는 {final_risk_score}점, 투자자 유형은 {investor_type}입니다. "
            "입력한 목표 연수익률은 이 투자성향에 비해 다소 공격적일 수 있습니다. "
            "목표금액, 투자기간, 월 적립금 중 하나를 함께 조정해보는 것이 좋습니다."
        )

    if target_return < guide["min"]:
        return (
            f"현재 Risk Score는 {final_risk_score}점, 투자자 유형은 {investor_type}입니다. "
            "입력한 목표 연수익률은 이 투자성향에 비해 보수적인 편입니다. "
            "교육용 시뮬레이션에서는 안정성을 중시하는 목표로 해석할 수 있습니다."
        )

    return (
        f"현재 Risk Score는 {final_risk_score}점, 투자자 유형은 {investor_type}입니다. "
        "입력한 목표 연수익률은 현재 투자성향과 비교했을 때 비교적 무리가 크지 않은 범위로 보입니다."
    )


@st.cache_data(ttl=3600)
def download_single_etf_data(ticker):
    """ETF 하나의 최근 5년 조정가격 데이터를 다운로드합니다."""
    try:
        data = yf.download(
            ticker,
            period="5y",
            interval="1d",
            auto_adjust=True,
            progress=False,
            threads=False,
        )

        if data.empty:
            return None, f"{ticker} 가격 데이터가 비어 있습니다. 티커 오류나 데이터 제공 지연일 수 있습니다."

        if isinstance(data.columns, pd.MultiIndex):
            data.columns = data.columns.get_level_values(0)

        if "Close" not in data.columns:
            return None, f"{ticker} 데이터에서 조정가격 기준 Close 컬럼을 찾을 수 없습니다."

        price_data = data[["Close"]].dropna().copy()
        price_data.rename(columns={"Close": ticker}, inplace=True)
        price_data.columns.name = None

        if price_data.empty:
            return None, f"{ticker} 조정가격 데이터가 모두 비어 있습니다."

        return price_data, None
    except Exception as error:
        return None, f"{ticker} 다운로드 중 오류가 발생했습니다: {error}"


def summarize_etf_data(ticker, price_data, error_message):
    """다운로드한 ETF 데이터를 화면에 보여줄 요약 행으로 바꿉니다."""
    if price_data is None:
        return {
            "ETF": ticker,
            "상태": "실패",
            "시작일": "-",
            "종료일": "-",
            "관측치 수": 0,
            "최근 가격": "-",
            "설명": error_message,
        }

    observation_count = len(price_data)
    latest_price = price_data[ticker].iloc[-1]
    status = "정상" if observation_count >= 1000 else "데이터 부족"

    if status == "정상":
        message = "최근 5년 일별 조정가격 데이터가 정상 수집되었습니다."
    else:
        message = (
            "최근 5년 기준으로 관측치가 예상보다 적습니다. "
            "상장일이 짧거나 일부 거래일 데이터가 누락되었을 수 있습니다."
        )

    return {
        "ETF": ticker,
        "상태": status,
        "시작일": price_data.index.min().strftime("%Y-%m-%d"),
        "종료일": price_data.index.max().strftime("%Y-%m-%d"),
        "관측치 수": f"{observation_count:,}",
        "최근 가격": f"${latest_price:,.2f}",
        "설명": message,
    }


def load_etf_data(etf_universe):
    """여러 ETF 데이터를 하나씩 받아오고 성공/실패 결과를 함께 정리합니다."""
    summary_rows = []
    price_data_by_ticker = {}

    for ticker in etf_universe:
        price_data, error_message = download_single_etf_data(ticker)
        summary_rows.append(summarize_etf_data(ticker, price_data, error_message))

        if price_data is not None:
            price_data_by_ticker[ticker] = price_data

    return summary_rows, price_data_by_ticker


def format_percent(value):
    """수익률과 변동성을 소수점 2자리 퍼센트 문자열로 바꿉니다."""
    if value is None or not pd.notna(value):
        return "-"
    return f"{value * 100:.2f}%"


def calculate_period_return(price_series, trading_days):
    """최근 N거래일 수익률을 계산합니다."""
    if len(price_series) <= trading_days:
        return None

    start_price = price_series.iloc[-trading_days - 1]
    end_price = price_series.iloc[-1]

    if start_price <= 0 or end_price <= 0:
        return None

    return (end_price / start_price) - 1


def calculate_annualized_period_return(price_series, trading_days):
    """최근 N거래일 수익률을 연환산 수익률로 바꿉니다."""
    period_return = calculate_period_return(price_series, trading_days)

    if period_return is None:
        return None

    years = trading_days / 252
    return (1 + period_return) ** (1 / years) - 1


def calculate_etf_metrics(ticker, price_data, risk_free_rate):
    """ETF 하나의 위험·수익 지표를 계산합니다."""
    minimum_observations = 1000

    if price_data is None or ticker not in price_data.columns:
        return None, f"{ticker} 가격 데이터가 없어 지표를 계산할 수 없습니다."

    prices = price_data[ticker].dropna()

    if len(prices) < minimum_observations:
        return None, (
            f"{ticker}는 관측치가 {len(prices):,}개입니다. "
            "최근 5년 분석에 필요한 데이터가 부족해 지표 계산에서 제외했습니다."
        )

    if prices.iloc[0] <= 0 or prices.iloc[-1] <= 0:
        return None, f"{ticker} 가격에 0 이하 값이 있어 수익률 계산에서 제외했습니다."

    daily_returns = prices.pct_change().dropna()

    if daily_returns.empty:
        return None, f"{ticker} 일별 수익률을 계산할 수 없어 지표 계산에서 제외했습니다."

    years = len(prices) / 252
    cagr = (prices.iloc[-1] / prices.iloc[0]) ** (1 / years) - 1
    volatility = daily_returns.std() * (252 ** 0.5)

    cumulative_value = (1 + daily_returns).cumprod()
    running_peak = cumulative_value.cummax()
    drawdown = cumulative_value / running_peak - 1
    mdd = drawdown.min()

    if volatility is None or not pd.notna(volatility) or volatility == 0:
        sharpe_ratio = None
    else:
        sharpe_ratio = (cagr - risk_free_rate) / volatility

    one_year_return = calculate_period_return(prices, 252)
    three_year_annualized_return = calculate_annualized_period_return(prices, 252 * 3)

    metric_values = [cagr, volatility, mdd, one_year_return, three_year_annualized_return]
    if any(value is None or not pd.notna(value) for value in metric_values):
        return None, f"{ticker} 지표 중 일부가 계산 불가능해 결과 표에서 제외했습니다."

    return {
        "ETF": ticker,
        "CAGR": format_percent(cagr),
        "Volatility": format_percent(volatility),
        "MDD": format_percent(mdd),
        "Sharpe Ratio": "-" if sharpe_ratio is None or not pd.notna(sharpe_ratio) else f"{sharpe_ratio:.2f}",
        "1Y Return": format_percent(one_year_return),
        "3Y Annualized Return": format_percent(three_year_annualized_return),
    }, None


def calculate_all_etf_metrics(price_data_by_ticker, risk_free_rate):
    """수집에 성공한 ETF들의 위험·수익 지표를 한 번에 계산합니다."""
    metric_rows = []
    excluded_rows = []

    for ticker, price_data in price_data_by_ticker.items():
        metric_row, exclusion_reason = calculate_etf_metrics(ticker, price_data, risk_free_rate)

        if metric_row is None:
            excluded_rows.append({"ETF": ticker, "제외 이유": exclusion_reason})
        else:
            metric_rows.append(metric_row)

    return metric_rows, excluded_rows


def calculate_numeric_etf_metrics(ticker, price_data, risk_free_rate):
    """K-Means Feature Dataset에 사용할 숫자형 위험·수익 지표를 계산합니다."""
    metric_row, exclusion_reason = calculate_etf_metrics(ticker, price_data, risk_free_rate)

    if metric_row is None:
        return None, exclusion_reason

    prices = price_data[ticker].dropna()
    daily_returns = prices.pct_change().dropna()
    years = len(prices) / 252
    cagr = (prices.iloc[-1] / prices.iloc[0]) ** (1 / years) - 1
    volatility = daily_returns.std() * (252 ** 0.5)
    cumulative_value = (1 + daily_returns).cumprod()
    mdd = (cumulative_value / cumulative_value.cummax() - 1).min()
    sharpe_ratio = None if volatility == 0 else (cagr - risk_free_rate) / volatility
    one_year_return = calculate_period_return(prices, 252)
    three_year_annualized_return = calculate_annualized_period_return(prices, 252 * 3)

    return {
        "ETF": ticker,
        "CAGR": cagr,
        "Annualized Volatility": volatility,
        "Sharpe Ratio": sharpe_ratio,
        "MDD": mdd,
        "1Y Return": one_year_return,
        "3Y Annualized Return": three_year_annualized_return,
    }, None


def calculate_daily_returns_for_correlation(price_data_by_ticker):
    """공통 거래일 기준 ETF 일별 수익률 데이터를 만듭니다."""
    if len(price_data_by_ticker) < 2:
        return None, "상관관계 계산에는 최소 2개 이상의 ETF 가격 데이터가 필요합니다."

    combined_prices = pd.concat(price_data_by_ticker.values(), axis=1).dropna()

    if combined_prices.empty:
        return None, "ETF들이 공통으로 보유한 거래일 데이터가 없어 상관관계를 계산할 수 없습니다."

    daily_returns = combined_prices.pct_change().dropna()

    if len(daily_returns) < 30:
        return None, "공통 거래일 기준 일별 수익률 관측치가 너무 적어 상관관계를 계산하기 어렵습니다."

    return daily_returns, None


def calculate_correlation_analysis(price_data_by_ticker):
    """일별 수익률 기반 상관계수 행렬과 평균 상관계수를 계산합니다."""
    daily_returns, error_message = calculate_daily_returns_for_correlation(price_data_by_ticker)

    if error_message:
        return None, None, error_message

    correlation_matrix = daily_returns.corr()
    correlation_matrix.index.name = "ETF"
    correlation_matrix.columns.name = "Daily Return"
    average_correlation_rows = []

    for ticker in correlation_matrix.columns:
        other_correlations = correlation_matrix.loc[ticker].drop(labels=ticker)
        average_correlation_rows.append(
            {
                "ETF": ticker,
                "Average Correlation": other_correlations.mean(),
            }
        )

    average_correlation_table = pd.DataFrame(average_correlation_rows)
    return correlation_matrix, average_correlation_table, None


def add_average_correlation_to_metrics(metric_rows, average_correlation_table):
    """위험·수익 지표 표에 ETF별 평균 상관계수를 합칩니다."""
    if not metric_rows or average_correlation_table is None:
        return metric_rows

    average_correlation_by_ticker = dict(
        zip(average_correlation_table["ETF"], average_correlation_table["Average Correlation"])
    )
    updated_metric_rows = []

    for row in metric_rows:
        average_correlation = average_correlation_by_ticker.get(row["ETF"])
        updated_row = {
            "ETF": row["ETF"],
            "Average Correlation": "-" if average_correlation is None else f"{average_correlation:.2f}",
            "CAGR": row["CAGR"],
            "Volatility": row["Volatility"],
            "MDD": row["MDD"],
            "Sharpe Ratio": row["Sharpe Ratio"],
            "1Y Return": row["1Y Return"],
            "3Y Annualized Return": row["3Y Annualized Return"],
        }
        updated_metric_rows.append(updated_row)

    return updated_metric_rows


def format_correlation_table(correlation_matrix):
    """상관계수 표를 소수점 2자리로 보기 좋게 정리합니다."""
    formatted_table = correlation_matrix.map(lambda value: f"{value:.2f}")
    formatted_table.index.name = "ETF"
    formatted_table.columns.name = "Daily Return"
    return formatted_table


def format_average_correlation_table(average_correlation_table):
    """평균 상관계수 표를 소수점 2자리로 보기 좋게 정리합니다."""
    formatted_table = average_correlation_table.copy()
    formatted_table["Average Correlation"] = formatted_table["Average Correlation"].map(lambda value: f"{value:.2f}")
    return formatted_table


def build_clustering_feature_dataset(price_data_by_ticker, correlation_matrix, average_correlation_table, risk_free_rate):
    """K-Means에 사용할 ETF별 Feature Dataset을 만듭니다."""
    feature_rows = []
    excluded_rows = []
    average_correlation_by_ticker = {}

    if average_correlation_table is not None:
        average_correlation_by_ticker = dict(
            zip(average_correlation_table["ETF"], average_correlation_table["Average Correlation"])
        )

    for ticker, price_data in price_data_by_ticker.items():
        numeric_metrics, exclusion_reason = calculate_numeric_etf_metrics(ticker, price_data, risk_free_rate)

        if numeric_metrics is None:
            excluded_rows.append({"ETF": ticker, "제외 이유": exclusion_reason})
            continue

        try:
            numeric_metrics["SPY Correlation"] = correlation_matrix.loc[ticker, "SPY"]
            numeric_metrics["GLD Correlation"] = correlation_matrix.loc[ticker, "GLD"]
            numeric_metrics["BND Correlation"] = correlation_matrix.loc[ticker, "BND"]
            numeric_metrics["Average Correlation"] = average_correlation_by_ticker.get(ticker)
        except Exception:
            excluded_rows.append({"ETF": ticker, "제외 이유": "필요한 기준 ETF와의 상관계수를 찾을 수 없어 제외했습니다."})
            continue

        feature_rows.append(numeric_metrics)

    feature_dataset = pd.DataFrame(feature_rows)

    if feature_dataset.empty:
        return feature_dataset, excluded_rows

    feature_columns = [column for column in feature_dataset.columns if column != "ETF"]
    feature_dataset[feature_columns] = feature_dataset[feature_columns].replace([np.inf, -np.inf], np.nan)
    valid_rows = feature_dataset[feature_columns].notna().all(axis=1)

    for ticker in feature_dataset.loc[~valid_rows, "ETF"]:
        excluded_rows.append({"ETF": ticker, "제외 이유": "Feature Dataset에 결측값 또는 무한값이 있어 제외했습니다."})

    feature_dataset = feature_dataset.loc[valid_rows].reset_index(drop=True)
    return feature_dataset, excluded_rows


def format_feature_dataset(feature_dataset):
    """Feature Dataset을 화면 표시용으로 정리합니다."""
    formatted_dataset = feature_dataset.copy()
    percent_columns = ["CAGR", "Annualized Volatility", "MDD", "1Y Return", "3Y Annualized Return"]
    decimal_columns = ["Sharpe Ratio", "SPY Correlation", "GLD Correlation", "BND Correlation", "Average Correlation"]

    for column in percent_columns:
        formatted_dataset[column] = formatted_dataset[column].map(format_percent)

    for column in decimal_columns:
        formatted_dataset[column] = formatted_dataset[column].map(lambda value: f"{value:.2f}")

    return formatted_dataset


def run_kmeans_clustering(feature_dataset, cluster_count):
    """StandardScaler 표준화 후 K-Means와 PCA를 실행합니다."""
    feature_columns = [column for column in feature_dataset.columns if column != "ETF"]
    clustering_input = feature_dataset[feature_columns]

    scaler = StandardScaler()
    scaled_features = scaler.fit_transform(clustering_input)

    kmeans = KMeans(n_clusters=cluster_count, random_state=KMEANS_RANDOM_STATE, n_init=10)
    clusters = kmeans.fit_predict(scaled_features)

    pca = PCA(n_components=2, random_state=KMEANS_RANDOM_STATE)
    pca_coordinates = pca.fit_transform(scaled_features)

    clustered_dataset = feature_dataset.copy()
    clustered_dataset["Cluster"] = clusters
    clustered_dataset["Cluster"] = clustered_dataset["Cluster"].astype(str)
    clustered_dataset["PCA 1"] = pca_coordinates[:, 0]
    clustered_dataset["PCA 2"] = pca_coordinates[:, 1]

    return clustered_dataset


def summarize_clusters(clustered_dataset):
    """Cluster별 주요 Feature 평균을 요약합니다."""
    summary = (
        clustered_dataset.groupby("Cluster")
        .agg(
            ETF_Count=("ETF", "count"),
            Average_CAGR=("CAGR", "mean"),
            Average_Volatility=("Annualized Volatility", "mean"),
            Average_Sharpe=("Sharpe Ratio", "mean"),
            Average_MDD=("MDD", "mean"),
            Average_Correlation=("Average Correlation", "mean"),
        )
        .reset_index()
    )
    return summary


def format_cluster_summary(cluster_summary):
    """Cluster 요약표를 화면 표시용으로 정리합니다."""
    formatted_summary = cluster_summary.copy()
    formatted_summary["Average_CAGR"] = formatted_summary["Average_CAGR"].map(format_percent)
    formatted_summary["Average_Volatility"] = formatted_summary["Average_Volatility"].map(format_percent)
    formatted_summary["Average_Sharpe"] = formatted_summary["Average_Sharpe"].map(lambda value: f"{value:.2f}")
    formatted_summary["Average_MDD"] = formatted_summary["Average_MDD"].map(format_percent)
    formatted_summary["Average_Correlation"] = formatted_summary["Average_Correlation"].map(lambda value: f"{value:.2f}")
    return formatted_summary


def get_cluster_thresholds(cluster_summary):
    """Cluster 해석에 사용할 상대적 기준값을 계산합니다."""
    return {
        "cagr_high": cluster_summary["Average_CAGR"].quantile(0.75),
        "cagr_low": cluster_summary["Average_CAGR"].quantile(0.25),
        "vol_high": cluster_summary["Average_Volatility"].quantile(0.75),
        "vol_low": cluster_summary["Average_Volatility"].quantile(0.25),
        "sharpe_high": cluster_summary["Average_Sharpe"].quantile(0.75),
        "sharpe_low": cluster_summary["Average_Sharpe"].quantile(0.25),
        "mdd_mild": cluster_summary["Average_MDD"].quantile(0.75),
        "mdd_severe": cluster_summary["Average_MDD"].quantile(0.25),
        "corr_low": cluster_summary["Average_Correlation"].quantile(0.25),
    }


def interpret_cluster(row, thresholds):
    """Cluster 평균 통계만 이용해 해석 이름과 설명을 만듭니다."""
    high_cagr = row["Average_CAGR"] >= thresholds["cagr_high"]
    low_cagr = row["Average_CAGR"] <= thresholds["cagr_low"]
    high_vol = row["Average_Volatility"] >= thresholds["vol_high"]
    low_vol = row["Average_Volatility"] <= thresholds["vol_low"]
    high_sharpe = row["Average_Sharpe"] >= thresholds["sharpe_high"]
    low_sharpe = row["Average_Sharpe"] <= thresholds["sharpe_low"]
    mild_mdd = row["Average_MDD"] >= thresholds["mdd_mild"]
    severe_mdd = row["Average_MDD"] <= thresholds["mdd_severe"]
    low_corr = row["Average_Correlation"] <= thresholds["corr_low"]

    if low_vol and mild_mdd and low_cagr:
        return (
            "현금성·초저위험형",
            "이 군집은 평균 변동성과 MDD가 가장 낮은 편이어서 가격 흔들림이 작게 나타났습니다. "
            "다만 평균 수익률도 낮은 편이므로 성장성보다는 방어적 특성이 강한 군집으로 해석했습니다.",
        )

    if low_corr and not high_vol:
        return (
            "분산·위기방어형",
            "이 군집은 다른 ETF들과의 평균 상관관계가 낮은 편입니다. "
            "다른 자산과 덜 비슷하게 움직였기 때문에 포트폴리오 분산에 도움을 줄 수 있는 군집으로 해석했습니다.",
        )

    if high_cagr and high_vol and severe_mdd:
        return (
            "초고성장·고위험형",
            "이 군집은 평균 수익률이 높지만 변동성과 MDD도 큰 편입니다. "
            "높은 성장성과 큰 손실 가능성이 함께 나타난 군집으로 해석했습니다.",
        )

    if high_vol and low_sharpe:
        return (
            "고위험·저효율형",
            "이 군집은 평균 변동성이 높은 편인데 Sharpe Ratio는 낮은 편입니다. "
            "위험을 많이 감수한 것에 비해 위험 대비 효율은 약하게 나타난 군집으로 해석했습니다.",
        )

    if high_cagr and high_sharpe:
        return (
            "시장성장형",
            "이 군집은 평균 수익률과 Sharpe Ratio가 모두 높은 편입니다. "
            "과거 데이터에서는 성장성과 위험 대비 성과가 함께 나타난 군집으로 해석했습니다.",
        )

    if low_vol and mild_mdd:
        return (
            "저변동·안정형",
            "이 군집은 평균 변동성과 MDD가 낮은 편입니다. "
            "큰 성장을 노리기보다는 상대적으로 안정적인 움직임을 보인 군집으로 해석했습니다.",
        )

    return (
        "균형·보완형",
        "이 군집은 수익률, 변동성, MDD, 상관관계가 어느 한쪽으로 크게 치우치지 않았습니다. "
        "포트폴리오 안에서 다른 군집을 보완하는 역할을 할 수 있는 군집으로 해석했습니다.",
    )


def build_cluster_interpretation_table(clustered_dataset, cluster_summary):
    """Cluster별 이름, 포함 ETF, 핵심 통계, 설명을 한 표로 정리합니다."""
    thresholds = get_cluster_thresholds(cluster_summary)
    interpretation_rows = []

    for _, row in cluster_summary.iterrows():
        cluster_name, explanation = interpret_cluster(row, thresholds)
        included_etfs = clustered_dataset.loc[clustered_dataset["Cluster"] == row["Cluster"], "ETF"].sort_values()

        interpretation_rows.append(
            {
                "Cluster": row["Cluster"],
                "Cluster Name": cluster_name,
                "Included ETFs": ", ".join(included_etfs),
                "Average CAGR": format_percent(row["Average_CAGR"]),
                "Average Volatility": format_percent(row["Average_Volatility"]),
                "Average Sharpe Ratio": f"{row['Average_Sharpe']:.2f}",
                "Average MDD": format_percent(row["Average_MDD"]),
                "Average Correlation": f"{row['Average_Correlation']:.2f}",
                "Explanation": explanation,
            }
        )

    return pd.DataFrame(interpretation_rows)


def categorize_cluster_name(cluster_name):
    """해석된 Cluster 이름을 포트폴리오 배분용 범주로 바꿉니다."""
    if "현금성" in cluster_name:
        return "cash"
    if "저변동" in cluster_name:
        return "stable"
    if "분산" in cluster_name:
        return "defensive"
    if "초고성장" in cluster_name:
        return "high_growth"
    if "시장성장" in cluster_name:
        return "growth"
    if "고위험·저효율" in cluster_name:
        return "inefficient"
    return "balanced"


def get_investor_cluster_preference(investor_type):
    """투자자 유형별 Cluster 범주 목표 비중을 정의합니다."""
    preferences = {
        "안정형": {
            "cash": 0.40,
            "stable": 0.35,
            "defensive": 0.20,
            "balanced": 0.05,
            "growth": 0.00,
            "high_growth": 0.00,
            "inefficient": 0.00,
        },
        "안정추구형": {
            "cash": 0.25,
            "stable": 0.30,
            "defensive": 0.20,
            "balanced": 0.10,
            "growth": 0.15,
            "high_growth": 0.00,
            "inefficient": 0.00,
        },
        "균형형": {
            "cash": 0.10,
            "stable": 0.20,
            "defensive": 0.25,
            "balanced": 0.15,
            "growth": 0.20,
            "high_growth": 0.10,
            "inefficient": 0.00,
        },
        "적극형": {
            "cash": 0.05,
            "stable": 0.10,
            "defensive": 0.15,
            "balanced": 0.10,
            "growth": 0.30,
            "high_growth": 0.30,
            "inefficient": 0.00,
        },
        "공격형": {
            "cash": 0.03,
            "stable": 0.05,
            "defensive": 0.12,
            "balanced": 0.10,
            "growth": 0.35,
            "high_growth": 0.35,
            "inefficient": 0.00,
        },
    }
    return preferences.get(investor_type, preferences["균형형"])


def calculate_cluster_target_weights(cluster_interpretation_table, investor_type):
    """투자자 유형과 Cluster 해석 이름을 연결해 Cluster 목표 비중을 계산합니다."""
    preference = get_investor_cluster_preference(investor_type)
    cluster_rows = cluster_interpretation_table[["Cluster", "Cluster Name"]].copy()
    cluster_rows["Category"] = cluster_rows["Cluster Name"].map(categorize_cluster_name)
    cluster_rows["Target"] = cluster_rows["Category"].map(preference).fillna(0.0)

    efficient_rows = cluster_rows[cluster_rows["Category"] != "inefficient"].copy()
    if efficient_rows.empty:
        cluster_rows["Cluster Weight"] = 1 / len(cluster_rows)
        return cluster_rows[["Cluster", "Cluster Name", "Category", "Cluster Weight"]]

    available_categories = efficient_rows["Category"].unique()
    available_preference = {category: preference.get(category, 0.0) for category in available_categories}
    available_preference_total = sum(available_preference.values())

    if available_preference_total == 0:
        efficient_rows["Cluster Weight"] = 1 / len(efficient_rows)
    else:
        efficient_rows["Cluster Weight"] = 0.0
        for category in available_categories:
            mask = efficient_rows["Category"] == category
            category_weight = available_preference[category] / available_preference_total
            efficient_rows.loc[mask, "Cluster Weight"] = category_weight / mask.sum()

    efficient_rows["Cluster Weight"] = efficient_rows["Cluster Weight"] / efficient_rows["Cluster Weight"].sum()
    return efficient_rows[["Cluster", "Cluster Name", "Category", "Cluster Weight"]]


def cap_and_normalize_weights(raw_weights, max_weight):
    """단일 ETF 최대 비중 제한을 지키면서 총합을 100%로 맞춥니다."""
    weights = raw_weights.copy()
    weights = {ticker: max(0.0, weight) for ticker, weight in weights.items()}

    if sum(weights.values()) == 0:
        equal_weight = 1 / len(weights)
        weights = {ticker: equal_weight for ticker in weights}

    for _ in range(20):
        total_weight = sum(weights.values())
        weights = {ticker: weight / total_weight for ticker, weight in weights.items()}
        over_cap = {ticker: weight for ticker, weight in weights.items() if weight > max_weight}

        if not over_cap:
            break

        excess = sum(weight - max_weight for weight in over_cap.values())
        for ticker in over_cap:
            weights[ticker] = max_weight

        under_cap = {ticker: weight for ticker, weight in weights.items() if weight < max_weight}
        if not under_cap:
            break

        under_total = sum(under_cap.values())
        for ticker in under_cap:
            weights[ticker] += excess * (weights[ticker] / under_total)

    total_weight = sum(weights.values())
    return {ticker: weight / total_weight for ticker, weight in weights.items()}


def build_recommended_portfolio(clustered_dataset, cluster_interpretation_table, investor_type, max_etf_weight=0.30):
    """투자자 유형과 Cluster 특성을 이용해 ETF 추천 비중을 만듭니다."""
    cluster_targets = calculate_cluster_target_weights(cluster_interpretation_table, investor_type)
    cluster_name_by_number = dict(zip(cluster_targets["Cluster"], cluster_targets["Cluster Name"]))
    raw_weights = {}
    reasons = {}

    for _, cluster_row in cluster_targets.iterrows():
        cluster = cluster_row["Cluster"]
        cluster_name = cluster_row["Cluster Name"]
        cluster_weight = cluster_row["Cluster Weight"]
        cluster_etfs = clustered_dataset[clustered_dataset["Cluster"] == cluster].copy()
        cluster_etfs = cluster_etfs.sort_values("Sharpe Ratio", ascending=False)
        selected_etfs = cluster_etfs.head(min(3, len(cluster_etfs)))

        sharpe_scores = selected_etfs["Sharpe Ratio"].clip(lower=0) + 0.10
        if sharpe_scores.sum() == 0:
            inner_weights = pd.Series(1 / len(selected_etfs), index=selected_etfs.index)
        else:
            inner_weights = sharpe_scores / sharpe_scores.sum()

        for index, etf_row in selected_etfs.iterrows():
            ticker = etf_row["ETF"]
            raw_weights[ticker] = raw_weights.get(ticker, 0) + cluster_weight * inner_weights.loc[index]
            reasons[ticker] = (
                f"{cluster_name} Cluster 안에서 Sharpe Ratio가 상대적으로 높아 선택했습니다."
            )

    minimum_etf_count = 4
    if len(raw_weights) < minimum_etf_count:
        selected = set(raw_weights)
        candidates = clustered_dataset[~clustered_dataset["ETF"].isin(selected)].sort_values("Sharpe Ratio", ascending=False)
        for _, candidate in candidates.head(minimum_etf_count - len(raw_weights)).iterrows():
            raw_weights[candidate["ETF"]] = 0.05
            reasons[candidate["ETF"]] = "ETF 최대 비중 30%와 최소 분산 조건을 함께 맞추기 위해 Sharpe Ratio가 높은 후보를 추가했습니다."

    normalized_weights = cap_and_normalize_weights(raw_weights, max_etf_weight)
    portfolio_rows = []

    for ticker, weight in normalized_weights.items():
        etf_row = clustered_dataset[clustered_dataset["ETF"] == ticker].iloc[0]
        portfolio_rows.append(
            {
                "ETF": ticker,
                "Weight": weight,
                "Cluster": etf_row["Cluster"],
                "Cluster Name": cluster_name_by_number.get(etf_row["Cluster"], "해석 필요"),
                "CAGR": etf_row["CAGR"],
                "Volatility": etf_row["Annualized Volatility"],
                "Sharpe Ratio": etf_row["Sharpe Ratio"],
                "Reason": reasons[ticker],
            }
        )

    return pd.DataFrame(portfolio_rows).sort_values("Weight", ascending=False).reset_index(drop=True)


def calculate_portfolio_historical_stats(portfolio_table, price_data_by_ticker, risk_free_rate):
    """추천 포트폴리오의 과거 데이터 기반 수익률, 변동성, Sharpe를 계산합니다."""
    tickers = portfolio_table["ETF"].tolist()
    weights = portfolio_table.set_index("ETF")["Weight"]
    price_data = pd.concat([price_data_by_ticker[ticker] for ticker in tickers], axis=1).dropna()
    daily_returns = price_data.pct_change().dropna()

    if daily_returns.empty:
        return None, None, None

    aligned_weights = weights[daily_returns.columns]
    portfolio_daily_returns = daily_returns.dot(aligned_weights)
    portfolio_cumulative = (1 + portfolio_daily_returns).cumprod()
    years = len(portfolio_daily_returns) / 252
    portfolio_return = portfolio_cumulative.iloc[-1] ** (1 / years) - 1
    portfolio_volatility = portfolio_daily_returns.std() * (252 ** 0.5)

    if portfolio_volatility == 0 or not pd.notna(portfolio_volatility):
        portfolio_sharpe = None
    else:
        portfolio_sharpe = (portfolio_return - risk_free_rate) / portfolio_volatility

    return portfolio_return, portfolio_volatility, portfolio_sharpe


def format_portfolio_table(portfolio_table):
    """추천 포트폴리오 표를 화면 표시용으로 정리합니다."""
    formatted_table = portfolio_table.copy()
    formatted_table["Weight"] = formatted_table["Weight"].map(lambda value: f"{value * 100:.2f}%")
    formatted_table["CAGR"] = formatted_table["CAGR"].map(format_percent)
    formatted_table["Volatility"] = formatted_table["Volatility"].map(format_percent)
    formatted_table["Sharpe Ratio"] = formatted_table["Sharpe Ratio"].map(lambda value: f"{value:.2f}")
    return formatted_table


def calculate_maximum_drawdown_from_values(cumulative_values):
    """누적가치 시계열에서 Maximum Drawdown을 계산합니다."""
    drawdown = cumulative_values / cumulative_values.cummax() - 1
    return drawdown.min()


def calculate_backtest_stats(cumulative_values, daily_returns, risk_free_rate):
    """누적가치와 일별 수익률로 백테스트 성과지표를 계산합니다."""
    if cumulative_values.empty or daily_returns.empty:
        return None

    years = len(daily_returns) / 252
    cumulative_return = cumulative_values.iloc[-1] / cumulative_values.iloc[0] - 1
    cagr = (cumulative_values.iloc[-1] / cumulative_values.iloc[0]) ** (1 / years) - 1
    volatility = daily_returns.std() * (252 ** 0.5)
    sharpe_ratio = None if volatility == 0 or not pd.notna(volatility) else (cagr - risk_free_rate) / volatility
    mdd = calculate_maximum_drawdown_from_values(cumulative_values)

    return {
        "Cumulative Return": cumulative_return,
        "CAGR": cagr,
        "Annualized Volatility": volatility,
        "Sharpe Ratio": sharpe_ratio,
        "Maximum Drawdown": mdd,
    }


def run_historical_backtest(portfolio_table, price_data_by_ticker, benchmark_ticker, risk_free_rate):
    """추천 포트폴리오와 Benchmark의 최근 5년 Buy & Hold 백테스트를 수행합니다."""
    tickers = portfolio_table["ETF"].tolist()

    if benchmark_ticker not in price_data_by_ticker:
        return None, None, None, f"{benchmark_ticker} Benchmark 데이터가 없어 백테스트를 실행할 수 없습니다."

    portfolio_prices = pd.concat([price_data_by_ticker[ticker] for ticker in tickers], axis=1)
    benchmark_column = f"{benchmark_ticker}_Benchmark"
    benchmark_prices = price_data_by_ticker[benchmark_ticker][benchmark_ticker]
    combined_prices = portfolio_prices.join(benchmark_prices.rename(benchmark_column), how="inner").dropna()

    if combined_prices.empty:
        return None, None, None, "추천 ETF와 Benchmark가 공통으로 보유한 거래일 데이터가 없습니다."

    portfolio_prices = combined_prices[tickers]
    benchmark_prices = combined_prices[benchmark_column]
    weights = portfolio_table.set_index("ETF")["Weight"]
    weights = weights / weights.sum()

    portfolio_daily_returns = portfolio_prices.pct_change().dropna().dot(weights[portfolio_prices.columns])
    benchmark_daily_returns = benchmark_prices.pct_change().dropna()
    common_return_index = portfolio_daily_returns.index.intersection(benchmark_daily_returns.index)
    portfolio_daily_returns = portfolio_daily_returns.loc[common_return_index]
    benchmark_daily_returns = benchmark_daily_returns.loc[common_return_index]

    if portfolio_daily_returns.empty or benchmark_daily_returns.empty:
        return None, None, None, "공통 거래일 기준 일별 수익률 데이터가 부족합니다."

    portfolio_values = 100 * (1 + portfolio_daily_returns).cumprod()
    benchmark_values = 100 * (1 + benchmark_daily_returns).cumprod()
    first_date = combined_prices.index.min()
    portfolio_values = pd.concat([pd.Series([100], index=[first_date]), portfolio_values])
    benchmark_values = pd.concat([pd.Series([100], index=[first_date]), benchmark_values])
    portfolio_values = portfolio_values[~portfolio_values.index.duplicated(keep="first")].sort_index()
    benchmark_values = benchmark_values[~benchmark_values.index.duplicated(keep="first")].sort_index()

    backtest_values = pd.DataFrame(
        {
            "Recommended Portfolio": portfolio_values,
            benchmark_ticker: benchmark_values,
        }
    ).dropna()

    stats_rows = []
    portfolio_stats = calculate_backtest_stats(backtest_values["Recommended Portfolio"], portfolio_daily_returns, risk_free_rate)
    benchmark_stats = calculate_backtest_stats(backtest_values[benchmark_ticker], benchmark_daily_returns, risk_free_rate)

    if portfolio_stats is None or benchmark_stats is None:
        return None, None, None, "백테스트 성과지표를 계산할 수 없습니다."

    for name, stats in [("추천 포트폴리오", portfolio_stats), (benchmark_ticker, benchmark_stats)]:
        stats_rows.append(
            {
                "구분": name,
                "누적수익률": stats["Cumulative Return"],
                "CAGR": stats["CAGR"],
                "Annualized Volatility": stats["Annualized Volatility"],
                "Sharpe Ratio": stats["Sharpe Ratio"],
                "Maximum Drawdown": stats["Maximum Drawdown"],
            }
        )

    stats_table = pd.DataFrame(stats_rows)
    return backtest_values, stats_table, weights, None


def format_backtest_stats_table(stats_table):
    """백테스트 비교표를 화면 표시용으로 정리합니다."""
    formatted_table = stats_table.copy()
    percent_columns = ["누적수익률", "CAGR", "Annualized Volatility", "Maximum Drawdown"]

    for column in percent_columns:
        formatted_table[column] = formatted_table[column].map(format_percent)

    formatted_table["Sharpe Ratio"] = formatted_table["Sharpe Ratio"].map(
        lambda value: "-" if value is None or not pd.notna(value) else f"{value:.2f}"
    )
    return formatted_table


def analyze_drawdown(cumulative_values, label):
    """누적가치 시계열에서 Drawdown과 MDD 관련 날짜를 계산합니다."""
    clean_values = cumulative_values.dropna()

    if clean_values.empty:
        return None, None

    running_peak = clean_values.cummax()
    drawdown = clean_values / running_peak - 1
    drawdown = drawdown.fillna(0)
    mdd_date = drawdown.idxmin()
    mdd = drawdown.loc[mdd_date]
    peak_date = clean_values.loc[:mdd_date].idxmax()
    trough_date = mdd_date
    previous_peak_value = clean_values.loc[peak_date]
    recovery_values = clean_values.loc[trough_date:]
    recovery_values = recovery_values[recovery_values >= previous_peak_value]

    if recovery_values.empty:
        recovery_date = "분석 종료일까지 미회복"
    else:
        recovery_date = recovery_values.index[0].strftime("%Y-%m-%d")

    summary = {
        "구분": label,
        "Maximum Drawdown": mdd,
        "최대낙폭 발생 시점": mdd_date.strftime("%Y-%m-%d"),
        "시작 고점 날짜": peak_date.strftime("%Y-%m-%d"),
        "저점 날짜": trough_date.strftime("%Y-%m-%d"),
        "회복 날짜": recovery_date,
    }

    return drawdown, summary


def build_drawdown_analysis(backtest_values):
    """추천 포트폴리오와 SPY의 Drawdown 시계열과 요약표를 만듭니다."""
    drawdown_series = {}
    summary_rows = []

    for column in backtest_values.columns:
        drawdown, summary = analyze_drawdown(backtest_values[column], column)

        if drawdown is not None:
            drawdown_series[column] = drawdown
            summary_rows.append(summary)

    if not drawdown_series:
        return None, None

    drawdown_table = pd.DataFrame(drawdown_series).fillna(0)
    summary_table = pd.DataFrame(summary_rows)
    return drawdown_table, summary_table


def format_drawdown_summary_table(summary_table):
    """Drawdown 요약표를 화면 표시용으로 정리합니다."""
    formatted_table = summary_table.copy()
    formatted_table["Maximum Drawdown"] = formatted_table["Maximum Drawdown"].map(format_percent)
    return formatted_table


def run_monte_carlo_simulation(
    current_amount,
    monthly_saving,
    years,
    target_amount,
    annual_return,
    annual_volatility,
    simulation_count=5000,
    random_seed=42,
):
    """과거 기반 수익·위험 가정을 사용해 월 단위 Monte Carlo Simulation을 실행합니다."""
    months = int(years * 12)

    if months <= 0:
        return None, None, "투자기간이 0개월이면 Monte Carlo Simulation을 실행할 수 없습니다."

    if current_amount < 0 or monthly_saving < 0 or target_amount < 0:
        return None, None, "투자금, 월 적립금, 목표금액은 0 이상이어야 합니다."

    if annual_return is None or annual_volatility is None:
        return None, None, "추천 포트폴리오의 과거 기반 수익률 또는 변동성 가정이 없습니다."

    if not pd.notna(annual_return) or not pd.notna(annual_volatility):
        return None, None, "추천 포트폴리오의 과거 기반 수익률 또는 변동성에 결측값이 있습니다."

    safe_volatility = max(0.0, annual_volatility)
    rng = np.random.default_rng(random_seed)
    monthly_drift = (annual_return - 0.5 * safe_volatility**2) / 12
    monthly_volatility = safe_volatility / np.sqrt(12)
    random_shocks = rng.normal(0, 1, size=(simulation_count, months))
    monthly_growth_rates = np.exp(monthly_drift + monthly_volatility * random_shocks)

    paths = np.zeros((simulation_count, months + 1))
    paths[:, 0] = max(0, current_amount)

    for month in range(1, months + 1):
        paths[:, month] = paths[:, month - 1] * monthly_growth_rates[:, month - 1] + monthly_saving
        paths[:, month] = np.maximum(paths[:, month], 0)

    if not np.isfinite(paths).all():
        return None, None, "Simulation 결과에 무한값 또는 계산 불가능한 값이 발생했습니다."

    final_values = paths[:, -1]
    goal_achievement_rate = (final_values >= target_amount).mean()
    percentiles = {
        "하위 5%": np.percentile(final_values, 5),
        "하위 25%": np.percentile(final_values, 25),
        "중앙값(Median)": np.percentile(final_values, 50),
        "상위 75%": np.percentile(final_values, 75),
        "상위 95%": np.percentile(final_values, 95),
    }

    summary_table = pd.DataFrame(
        [
            {"항목": "Simulation 횟수", "값": f"{simulation_count:,}회"},
            {"항목": "Simulated Goal Achievement Rate", "값": f"{goal_achievement_rate * 100:.2f}%"},
            {"항목": "Simulated Median Final Value", "값": format_won(percentiles["중앙값(Median)"])},
            {"항목": "하위 5%", "값": format_won(percentiles["하위 5%"])},
            {"항목": "하위 25%", "값": format_won(percentiles["하위 25%"])},
            {"항목": "상위 75%", "값": format_won(percentiles["상위 75%"])},
            {"항목": "상위 95%", "값": format_won(percentiles["상위 95%"])},
            {"항목": "목표금액", "값": format_won(target_amount)},
        ]
    )

    path_percentiles = {
        "하위 5%": np.percentile(paths, 5, axis=0),
        "하위 25%": np.percentile(paths, 25, axis=0),
        "중앙값(Median)": np.percentile(paths, 50, axis=0),
        "상위 75%": np.percentile(paths, 75, axis=0),
        "상위 95%": np.percentile(paths, 95, axis=0),
    }
    percentile_table = pd.DataFrame(path_percentiles)
    percentile_table["Month"] = range(months + 1)

    return summary_table, percentile_table, None


# 앱의 기본 제목을 화면 상단에 표시합니다.
st.title("AI ETF Robo-Advisor")

# 사용자가 앱의 성격을 오해하지 않도록 교육용 안내문을 먼저 보여줍니다.
st.warning(
    "본 앱은 교육용 시뮬레이션입니다. 실제 투자 권유, 자문, 매매 추천이 아닙니다. "
    "과거 성과는 미래 수익을 보장하지 않습니다."
)

# 아직 실제 설문이나 계산 기능은 만들지 않고, 시작 버튼만 배치합니다.
st.button("Robo-Advisor 시작하기")

st.write("공통 계산 가정")
selected_risk_free_rate_percent = st.slider(
    "무위험수익률 가정",
    min_value=0.0,
    max_value=5.0,
    value=RISK_FREE_RATE * 100,
    step=0.1,
    format="%.1f%%",
)
selected_risk_free_rate = selected_risk_free_rate_percent / 100
st.caption(
    "본 앱의 무위험수익률은 교육용 가정입니다. 기본값은 연 3.0%이며 사용자가 변경할 수 있습니다. "
    "실제 시장의 무위험수익률은 시점에 따라 달라집니다."
)
st.caption(
    "샤프비율(Sharpe Ratio)은 무위험수익률 가정에 따라 달라질 수 있으므로 절대적인 성과평가 지표가 아닙니다. "
    "특히 BIL 같은 초단기국채·현금성 ETF는 변동성이 매우 작아 작은 가정 변화에도 샤프비율이 크게 달라질 수 있습니다."
)

# 앱의 큰 기능 영역을 6개의 탭으로 나눕니다.
# 지금은 기능을 만들지 않고, 각 탭의 자리만 먼저 준비합니다.
tabs = st.tabs(
    [
        "① 투자성향",
        "② 재무계획서",
        "③ ETF 데이터·군집화",
        "④ 추천 포트폴리오",
        "⑤ 백테스트·달성확률",
        "⑥ 강의 해설",
    ]
)

# 첫 번째 탭에는 투자자의 기본 재무상황을 입력받는 화면을 만듭니다.
# 아직 점수 계산이나 투자자 유형 분류는 하지 않습니다.
with tabs[0]:
    st.subheader("투자성향")
    st.write("Financial Profile 입력")

    age = st.slider("나이", min_value=18, max_value=80, value=35)
    st.caption("나이는 투자기간과 은퇴까지 남은 시간을 고려해 위험감내능력을 판단하는 데 필요합니다.")

    investment_period = st.selectbox(
        "투자기간",
        ["1년 미만", "1~3년", "3~5년", "5~10년", "10년 이상"],
    )
    st.caption("투자기간이 길수록 시장 변동을 견딜 시간이 많아 위험감내능력 판단에 중요합니다.")

    max_loss = st.slider("감내 가능한 최대 손실", min_value=0, max_value=50, value=15, format="%d%%")
    st.caption("감내 가능한 손실 범위는 투자자가 실제로 버틸 수 있는 하락 폭을 파악하는 데 필요합니다.")

    investment_experience = st.selectbox(
        "투자 경험",
        ["없음", "1년 미만", "1~3년", "3~5년", "5년 이상"],
    )
    st.caption("투자 경험은 시장 변동과 손실 상황을 이해하고 대응할 수 있는 정도를 판단하는 데 필요합니다.")

    income_stability = st.selectbox(
        "소득 안정성",
        ["매우 불안정", "불안정", "보통", "안정적", "매우 안정적"],
    )
    st.caption("소득이 안정적일수록 예상치 못한 손실이나 변동성을 견딜 여력이 커질 수 있습니다.")

    investment_goal = st.selectbox(
        "투자 목적",
        ["비상자금 마련", "주택 구입", "자녀 교육", "은퇴 준비", "장기 자산 증식"],
    )
    st.caption("투자 목적은 돈이 필요한 시점과 손실을 감수할 수 있는 범위를 판단하는 데 필요합니다.")

    st.write("Behavioral Profile 입력")

    market_drop_action = st.radio(
        "시장이 20% 하락했을 때 어떻게 행동할 것인지",
        ["즉시 매도한다", "일부 매도한다", "그대로 보유한다", "추가 매수한다"],
    )
    st.caption("시장 급락 시 행동은 공포매도 가능성과 실제 위험감내 행동을 이해하는 데 필요합니다.")

    fomo_level = st.slider("주변 사람이 큰 수익을 낼 때 느끼는 FOMO 정도", min_value=1, max_value=5, value=3)
    st.caption("FOMO는 군중심리와 유행 자산을 뒤늦게 따라 사는 추격매수 성향을 살펴보는 질문입니다.")

    loss_stress = st.slider("시장 하락 시 느끼는 스트레스 수준", min_value=1, max_value=5, value=3)
    st.caption("손실 스트레스는 같은 손실도 이익보다 크게 느끼는 Loss Aversion 성향을 측정합니다.")

    app_check_frequency = st.selectbox(
        "하루 투자앱 확인 빈도",
        ["거의 확인하지 않음", "1회", "2~3회", "4~5회", "수시로 확인"],
    )
    st.caption("투자앱 확인 빈도는 단기 변동성에 과민반응하거나 충동매매할 가능성을 보는 질문입니다.")

    financial_score = calculate_financial_score(
        age,
        investment_period,
        max_loss,
        investment_experience,
        income_stability,
        investment_goal,
    )
    behavioral_score = calculate_behavioral_score(
        market_drop_action,
        fomo_level,
        loss_stress,
        app_check_frequency,
    )
    final_risk_score = calculate_final_risk_score(financial_score, behavioral_score)
    investor_type, investor_description = classify_investor_type(final_risk_score)

    st.divider()
    st.write("Risk Score 결과")
    st.info("아래 점수는 절대적인 진단이 아니라 교육용 규칙 기반 점수입니다.")

    score_columns = st.columns(3)
    score_columns[0].metric("Financial Score", financial_score)
    score_columns[1].metric("Behavioral Score", behavioral_score)
    score_columns[2].metric("Final Risk Score", final_risk_score)

    st.write(f"투자자 유형: **{investor_type}**")
    st.write(investor_description)

# 두 번째 탭에는 목표금액 달성을 위한 교육용 재무계획 시뮬레이션을 만듭니다.
with tabs[1]:
    st.subheader("재무계획서")
    st.info("이 결과는 교육용 재무계획 시뮬레이션입니다.")

    plan_goal = st.selectbox(
        "투자 목적",
        ["비상자금 마련", "주택 구입", "자녀 교육", "은퇴 준비", "장기 자산 증식"],
        key="plan_goal",
    )
    current_amount = st.number_input("현재 투자 가능 금액", min_value=0, value=10000000, step=1000000)
    monthly_saving = st.number_input("월 적립 가능 금액", min_value=0, value=500000, step=100000)
    plan_years = st.slider("투자 기간", min_value=1, max_value=40, value=10)
    target_amount = st.number_input("목표 금액", min_value=0, value=100000000, step=1000000)
    target_return = st.slider("목표 연수익률", min_value=0.0, max_value=20.0, value=6.0, step=0.1, format="%.1f%%")
    liquidity_timing = st.selectbox(
        "유동성 필요 시점",
        ["1년 이내", "1~3년", "3~5년", "5년 이후", "특별한 계획 없음"],
    )
    emergency_fund = st.radio("비상자금 보유 여부", ["예", "아니오"])

    expected_future_value = calculate_future_value(
        current_amount,
        monthly_saving,
        plan_years,
        target_return,
    )
    gap_amount = expected_future_value - target_amount
    required_return, required_return_message = calculate_required_annual_return(
        current_amount,
        monthly_saving,
        plan_years,
        target_amount,
    )
    target_return_explanation = explain_target_return_vs_risk(
        target_return,
        investor_type,
        final_risk_score,
    )

    st.divider()
    st.write("입력 내용 요약")
    financial_plan_table = [
        {"항목": "투자 목적", "입력값": plan_goal},
        {"항목": "현재 투자 가능 금액", "입력값": format_won(current_amount)},
        {"항목": "월 적립 가능 금액", "입력값": format_won(monthly_saving)},
        {"항목": "투자 기간", "입력값": f"{plan_years}년"},
        {"항목": "목표 금액", "입력값": format_won(target_amount)},
        {"항목": "목표 연수익률", "입력값": f"{target_return:.1f}%"},
        {"항목": "유동성 필요 시점", "입력값": liquidity_timing},
        {"항목": "비상자금 보유 여부", "입력값": emergency_fund},
    ]
    st.table(financial_plan_table)

    st.write("재무계획 계산 결과")
    result_columns = st.columns(3)
    result_columns[0].metric("예상 미래가치", format_won(expected_future_value))
    result_columns[1].metric("목표 금액", format_won(target_amount))

    if gap_amount >= 0:
        result_columns[2].metric("초과 금액", format_won(gap_amount))
        st.success(f"목표금액보다 {format_won(gap_amount)} 더 많을 것으로 예상됩니다.")
    else:
        result_columns[2].metric("부족 금액", format_won(abs(gap_amount)))
        st.warning(f"목표금액까지 {format_won(abs(gap_amount))} 부족할 것으로 예상됩니다.")

    if required_return is None:
        st.warning(f"목표금액 달성에 필요한 연수익률: 계산 불가 - {required_return_message}")
    else:
        st.write(f"목표금액 달성에 필요한 연수익률: **{required_return:.2f}%**")
        if required_return_message:
            st.caption(required_return_message)

    st.write("투자성향 대비 목표수익률 해석")
    st.write(target_return_explanation)

# 세 번째 탭에는 ETF 가격 데이터 수집 결과만 먼저 보여줍니다.
with tabs[2]:
    st.subheader("ETF 데이터·군집화")
    st.info("이번 단계에서는 20개 ETF의 최근 5년 일별 조정가격 데이터와 위험·수익·상관관계 지표를 확인합니다.")

    st.write("사용 ETF 목록")
    etf_info_table = [{"ETF": ticker} for ticker in ETF_UNIVERSE]
    st.table(etf_info_table)

    with st.spinner("yfinance에서 ETF 가격 데이터를 가져오는 중입니다."):
        etf_summary_rows, etf_price_data = load_etf_data(ETF_UNIVERSE)

    etf_summary_table = pd.DataFrame(etf_summary_rows)
    st.write("ETF 데이터 수집 결과")
    st.dataframe(etf_summary_table, use_container_width=True, hide_index=True)

    successful_etfs = [row["ETF"] for row in etf_summary_rows if row["상태"] in ["정상", "데이터 부족"]]
    failed_etfs = [row["ETF"] for row in etf_summary_rows if row["상태"] == "실패"]

    st.write(f"정상 수집 ETF: **{', '.join(successful_etfs) if successful_etfs else '없음'}**")
    st.write(f"수집 실패 ETF: **{', '.join(failed_etfs) if failed_etfs else '없음'}**")

    insufficient_rows = [row for row in etf_summary_rows if row["상태"] == "데이터 부족"]
    if insufficient_rows:
        st.warning("일부 ETF는 최근 5년 기준 관측치가 예상보다 적습니다. 상장 기간이 짧거나 데이터 제공 과정에서 일부 거래일이 빠졌을 수 있습니다.")

    if failed_etfs:
        st.warning("일부 ETF 데이터 수집에 실패했습니다. 실패한 ETF는 다음 단계 계산에서 제외하거나 다시 시도할 수 있습니다.")

    if etf_price_data:
        combined_price_data = pd.concat(etf_price_data.values(), axis=1)
        st.write("최근 조정가격 미리보기")
        st.dataframe(combined_price_data.tail(), use_container_width=True)

        correlation_matrix, average_correlation_table, correlation_error = calculate_correlation_analysis(etf_price_data)

        st.divider()
        st.write("ETF 위험·수익 지표")
        st.info(f"샤프비율(Sharpe Ratio) 계산에는 현재 선택한 연 {selected_risk_free_rate * 100:.1f}% 무위험수익률 가정을 사용합니다.")

        metric_rows, excluded_metric_rows = calculate_all_etf_metrics(etf_price_data, selected_risk_free_rate)
        metric_rows = add_average_correlation_to_metrics(metric_rows, average_correlation_table)

        if metric_rows:
            metric_table = pd.DataFrame(metric_rows)
            st.dataframe(metric_table, use_container_width=True, hide_index=True)
        else:
            st.warning("계산 가능한 ETF 위험·수익 지표가 없습니다.")

        if excluded_metric_rows:
            st.warning("데이터가 부족하거나 계산이 불가능한 ETF는 지표 계산에서 제외했습니다.")
            st.dataframe(pd.DataFrame(excluded_metric_rows), use_container_width=True, hide_index=True)

        st.divider()
        st.write("Correlation 분석")
        st.info("상관관계는 가격 수준이 아니라 공통 거래일의 일별 수익률을 기준으로 계산합니다.")
        st.warning("Low Correlation ≠ Low Risk. 낮은 상관계수는 다른 ETF와 덜 비슷하게 움직였다는 뜻이지, 그 ETF 자체가 안전하다는 뜻은 아닙니다.")

        if correlation_error:
            st.warning(correlation_error)
        else:
            st.write("Correlation Matrix")
            st.dataframe(format_correlation_table(correlation_matrix), use_container_width=True)

            heatmap = px.imshow(
                correlation_matrix,
                text_auto=".2f",
                color_continuous_scale="RdBu_r",
                zmin=-1,
                zmax=1,
                aspect="auto",
                title="ETF Daily Return Correlation Heatmap",
                labels={"x": "Daily Return", "y": "ETF", "color": "Correlation"},
            )
            heatmap.update_layout(height=500)
            heatmap.update_xaxes(title_text="Daily Return")
            heatmap.update_yaxes(title_text="ETF")
            st.plotly_chart(heatmap, use_container_width=True)

            st.write("ETF별 평균 상관계수")
            st.dataframe(format_average_correlation_table(average_correlation_table), use_container_width=True, hide_index=True)

            lowest_average_row = average_correlation_table.sort_values("Average Correlation").iloc[0]
            st.write(
                f"평균 상관계수가 가장 낮은 ETF는 **{lowest_average_row['ETF']}**입니다. "
                "평균 상관계수가 낮다는 것은 다른 ETF들과 덜 비슷하게 움직였다는 뜻이며, "
                "포트폴리오 안에서 분산효과가 상대적으로 높을 수 있습니다. 다만 낮은 상관관계가 낮은 위험을 의미하지는 않습니다."
            )

            st.divider()
            st.write("K-Means Clustering")
            st.info(
                "ETF를 미리 주식·채권·원자재 등으로 분류하지 않고, "
                "과거 데이터에서 나타난 위험·수익·상관관계 Feature를 기준으로 군집화합니다."
            )
            st.caption("Cluster 번호 자체에는 투자적 의미가 없습니다. 번호는 비슷한 ETF끼리 묶기 위한 식별자일 뿐입니다.")
            st.caption("K값의 선택에 따라 군집 결과가 달라질 수 있습니다. 일부 Cluster에 ETF가 하나만 포함되는 것도 오류가 아니라 데이터 기반 결과일 수 있습니다.")

            feature_dataset, excluded_feature_rows = build_clustering_feature_dataset(
                etf_price_data,
                correlation_matrix,
                average_correlation_table,
                selected_risk_free_rate,
            )

            st.write("Feature Dataset")

            if feature_dataset.empty:
                st.warning("K-Means에 사용할 수 있는 Feature Dataset이 없습니다.")
            else:
                st.dataframe(format_feature_dataset(feature_dataset), use_container_width=True, hide_index=True)

                if excluded_feature_rows:
                    st.warning("결측값 또는 무한값 등으로 일부 ETF가 K-Means Feature Dataset에서 제외되었습니다.")
                    st.dataframe(pd.DataFrame(excluded_feature_rows), use_container_width=True, hide_index=True)

                selected_cluster_count = st.slider("군집 수", min_value=3, max_value=7, value=5)
                available_cluster_count = min(selected_cluster_count, len(feature_dataset))

                if available_cluster_count < selected_cluster_count:
                    st.warning(
                        f"사용 가능한 ETF 수가 {len(feature_dataset)}개라 군집 수를 "
                        f"{available_cluster_count}개로 조정했습니다."
                    )

                if available_cluster_count < 2:
                    st.warning("K-Means를 실행하려면 최소 2개 이상의 ETF가 필요합니다.")
                else:
                    clustered_dataset = run_kmeans_clustering(feature_dataset, available_cluster_count)
                    cluster_summary = summarize_clusters(clustered_dataset)
                    cluster_interpretation_table = build_cluster_interpretation_table(clustered_dataset, cluster_summary)
                    cluster_name_by_number = dict(
                        zip(cluster_interpretation_table["Cluster"], cluster_interpretation_table["Cluster Name"])
                    )

                    st.write("ETF별 Cluster 결과")
                    cluster_result_table = clustered_dataset[["ETF", "Cluster"]].sort_values(["Cluster", "ETF"])
                    cluster_result_table["Cluster Name"] = cluster_result_table["Cluster"].map(cluster_name_by_number)
                    st.dataframe(cluster_result_table, use_container_width=True, hide_index=True)

                    st.write("Cluster별 평균 요약")
                    st.dataframe(format_cluster_summary(cluster_summary), use_container_width=True, hide_index=True)

                    st.write("Cluster 자동 해석")
                    st.warning(
                        "이 해석은 과거 데이터 기반의 교육용 설명이며 미래 성과를 예측하지 않습니다. "
                        "Recommendation ≠ Prediction, 즉 추천이나 분류는 미래 수익 보장이 아닙니다."
                    )
                    st.table(cluster_interpretation_table)

                    scatter = px.scatter(
                        clustered_dataset,
                        x="PCA 1",
                        y="PCA 2",
                        color="Cluster",
                        text="ETF",
                        hover_data=["ETF", "Cluster"],
                        title="ETF K-Means Clustering PCA View",
                    )
                    scatter.update_traces(textposition="top center")
                    scatter.update_layout(height=550)
                    st.plotly_chart(scatter, use_container_width=True)

    st.caption("추천 포트폴리오는 ④ 추천 포트폴리오 탭에서 확인합니다.")

# 네 번째 탭에는 투자성향과 Cluster 특성을 연결한 교육용 추천 포트폴리오를 보여줍니다.
with tabs[3]:
    st.subheader("추천 포트폴리오")
    st.warning("본 추천은 과거 데이터를 기반으로 한 교육용 자산배분 시뮬레이션입니다. 미래 수익률이나 목표달성을 보장하지 않습니다.")
    st.info("Robo-Advisor is not a fortune teller. Recommendation is not prediction.")

    required_recommendation_data = all(
        name in globals()
        for name in [
            "clustered_dataset",
            "cluster_interpretation_table",
            "etf_price_data",
            "target_return",
            "investor_type",
            "final_risk_score",
        ]
    )

    if not required_recommendation_data:
        st.warning("추천 포트폴리오를 만들기 위한 투자성향, 재무계획서, ETF Cluster 데이터가 아직 준비되지 않았습니다.")
    else:
        recommended_portfolio = build_recommended_portfolio(
            clustered_dataset,
            cluster_interpretation_table,
            investor_type,
            max_etf_weight=0.30,
        )
        portfolio_return, portfolio_volatility, portfolio_sharpe = calculate_portfolio_historical_stats(
            recommended_portfolio,
            etf_price_data,
            selected_risk_free_rate,
        )

        if recommended_portfolio.empty or portfolio_return is None:
            st.warning("추천 포트폴리오 계산 결과가 비어 있어 표시할 수 없습니다.")
        else:
            st.write("투자자 정보 요약")
            profile_columns = st.columns(3)
            profile_columns[0].metric("투자자 유형", investor_type)
            profile_columns[1].metric("Risk Score", final_risk_score)
            profile_columns[2].metric("목표수익률", f"{target_return:.1f}%")

            st.write("추천 포트폴리오 요약")
            estimate_columns = st.columns(4)
            estimate_columns[0].metric("Historical-data-based Portfolio Return Estimate", format_percent(portfolio_return))
            estimate_columns[1].metric("Historical Volatility", format_percent(portfolio_volatility))
            estimate_columns[2].metric(
                "Historical Sharpe Ratio",
                "-" if portfolio_sharpe is None or not pd.notna(portfolio_sharpe) else f"{portfolio_sharpe:.2f}",
            )
            estimate_columns[3].metric("비중 합계", f"{recommended_portfolio['Weight'].sum() * 100:.2f}%")

            guide = RISK_RETURN_GUIDE.get(investor_type, {"max": 7.0})
            if target_return / 100 > portfolio_return and target_return > guide["max"]:
                st.warning(
                    "현재 투자성향과 과거 데이터 기준으로는 목표수익률 달성을 위해 더 높은 위험이 필요할 수 있습니다. "
                    "투자기간, 월 적립금, 목표금액 또는 위험수준을 재검토하세요."
                )
            else:
                st.write("목표수익률을 맞추기 위해 위험을 억지로 높이지 않고, 현재 투자성향에 맞는 Cluster 특성을 우선 반영했습니다.")

            st.write("추천 ETF와 비중")
            st.dataframe(format_portfolio_table(recommended_portfolio), use_container_width=True, hide_index=True)

            bar_chart_data = recommended_portfolio.copy()
            bar_chart_data["Weight (%)"] = bar_chart_data["Weight"] * 100
            bar_chart = px.bar(
                bar_chart_data,
                x="ETF",
                y="Weight (%)",
                color="Cluster Name",
                text=bar_chart_data["Weight (%)"].map(lambda value: f"{value:.1f}%"),
                title="Recommended ETF Portfolio Weights",
            )
            bar_chart.update_layout(yaxis_title="Weight (%)", xaxis_title="ETF", height=500)
            st.plotly_chart(bar_chart, use_container_width=True)

            st.write("추천 이유")
            for _, row in recommended_portfolio.iterrows():
                st.write(f"- **{row['ETF']}**: {row['Reason']}")

            st.caption("아직 백테스트와 Monte Carlo 시뮬레이션은 구현하지 않습니다.")

# 다섯 번째 탭에는 추천 포트폴리오의 단순 Historical Backtest를 보여줍니다.
with tabs[4]:
    st.subheader("백테스트·달성확률")
    st.warning(
        "이 백테스트는 현재 추천비중을 과거 5년 전체에 적용한 단순 Historical Backtest입니다. "
        "현재 시점의 정보로 만든 포트폴리오를 과거에 적용하므로 순수한 Out-of-Sample 성과가 아니며 look-ahead bias가 있을 수 있습니다."
    )
    st.info("거래비용, 세금, 환율효과는 기본적으로 반영하지 않았습니다. 과거성과는 미래성과를 보장하지 않습니다.")

    required_backtest_data = all(
        name in globals()
        for name in [
            "recommended_portfolio",
            "etf_price_data",
        ]
    )

    if not required_backtest_data:
        st.warning("백테스트를 실행하려면 먼저 추천 포트폴리오와 ETF 가격 데이터가 준비되어야 합니다.")
    else:
        weight_sum = recommended_portfolio["Weight"].sum()

        if recommended_portfolio.empty or abs(weight_sum - 1.0) > 0.0001:
            st.warning("추천 포트폴리오 비중 합계가 100%가 아니어서 백테스트를 실행하지 않았습니다.")
        else:
            backtest_values, backtest_stats_table, backtest_weights, backtest_error = run_historical_backtest(
                recommended_portfolio,
                etf_price_data,
                "SPY",
                selected_risk_free_rate,
            )

            if backtest_error:
                st.warning(backtest_error)
            else:
                st.write("백테스트 조건")
                st.write("- 현재 추천된 ETF와 추천 비중을 사용합니다.")
                st.write("- 최근 5년 일별 조정가격 데이터를 사용합니다.")
                st.write("- 모든 ETF와 SPY가 공통으로 존재하는 날짜를 기준으로 계산합니다.")
                st.write("- 최초 투자금은 100으로 정규화하고, Buy & Hold 방식으로 계산합니다.")
                st.write("- 목표수익률에 맞추기 위해 백테스트 결과를 조정하지 않습니다.")

                st.write("추천 포트폴리오 vs SPY")
                st.table(format_backtest_stats_table(backtest_stats_table))

                backtest_plot_data = backtest_values.reset_index().rename(columns={"index": "Date"})
                backtest_plot_data = backtest_plot_data.melt(
                    id_vars="Date",
                    var_name="Portfolio",
                    value_name="Cumulative Value",
                )
                backtest_chart = px.line(
                    backtest_plot_data,
                    x="Date",
                    y="Cumulative Value",
                    color="Portfolio",
                    title="Historical Backtest: Recommended Portfolio vs SPY",
                )
                backtest_chart.update_layout(yaxis_title="Cumulative Value (Start = 100)", xaxis_title="Date", height=550)
                st.plotly_chart(backtest_chart, use_container_width=True)

                st.divider()
                st.write("Drawdown 분석")
                st.write(
                    "Drawdown은 투자금이 이전 최고점에서 얼마나 떨어졌는지를 보여주는 지표입니다. "
                    "수익률이 높더라도 큰 Drawdown을 견디지 못하면 실제 투자자는 중간에 매도할 수 있습니다."
                )
                st.info("Return tells us how much we earned. Drawdown tells us what we had to endure.")
                st.caption("최대낙폭(MDD)은 미래의 최악 손실을 예측하는 값이 아니라, 분석기간 중 실제 발생했던 가장 큰 고점 대비 손실입니다.")

                drawdown_table, drawdown_summary_table = build_drawdown_analysis(backtest_values)

                if drawdown_table is None:
                    st.warning("Drawdown을 계산할 수 있는 누적가치 데이터가 없습니다.")
                else:
                    st.write("Maximum Drawdown 요약")
                    st.table(format_drawdown_summary_table(drawdown_summary_table))

                    drawdown_plot_data = drawdown_table.reset_index().rename(columns={"index": "Date"})
                    drawdown_plot_data = drawdown_plot_data.melt(
                        id_vars="Date",
                        var_name="Portfolio",
                        value_name="Drawdown",
                    )
                    drawdown_chart = px.line(
                        drawdown_plot_data,
                        x="Date",
                        y="Drawdown",
                        color="Portfolio",
                        title="Drawdown: Recommended Portfolio vs SPY",
                    )
                    drawdown_chart.update_layout(yaxis_title="Drawdown", xaxis_title="Date", height=550)
                    drawdown_chart.update_yaxes(tickformat=".0%")
                    st.plotly_chart(drawdown_chart, use_container_width=True)

                st.divider()
                st.write("Monte Carlo Simulation")
                st.warning(
                    "이 결과는 미래를 예측하는 것이 아닙니다. 과거 데이터에서 관찰된 수익률과 변동성이 앞으로도 동일하다고 "
                    "가정했을 때 가능한 결과를 반복적으로 시뮬레이션한 교육용 분석입니다."
                )
                st.info("Robo-Advisor is not a fortune teller.")
                st.info("Past performance is not a forecast.")
                st.write(
                    "시장환경, 금리, 변동성, 자산 간 상관관계는 미래에 달라질 수 있습니다. "
                    "실제 결과는 시뮬레이션으로 표시된 범위를 벗어날 수도 있습니다."
                )

                monte_carlo_summary, monte_carlo_percentiles, monte_carlo_error = run_monte_carlo_simulation(
                    current_amount=current_amount,
                    monthly_saving=monthly_saving,
                    years=plan_years,
                    target_amount=target_amount,
                    annual_return=portfolio_return,
                    annual_volatility=portfolio_volatility,
                    simulation_count=5000,
                    random_seed=42,
                )

                if monte_carlo_error:
                    st.warning(monte_carlo_error)
                else:
                    st.write("Simulation 입력값")
                    simulation_inputs = pd.DataFrame(
                        [
                            {"항목": "현재 투자금", "값": format_won(current_amount)},
                            {"항목": "월 적립금", "값": format_won(monthly_saving)},
                            {"항목": "투자기간", "값": f"{plan_years}년"},
                            {"항목": "목표금액", "값": format_won(target_amount)},
                            {"항목": "과거 기반 연환산 수익률 가정", "값": format_percent(portfolio_return)},
                            {"항목": "과거 기반 연환산 변동성 가정", "값": format_percent(portfolio_volatility)},
                        ]
                    )
                    st.table(simulation_inputs)

                    st.write("Monte Carlo 결과 요약")
                    st.table(monte_carlo_summary)

                    monte_carlo_plot_data = monte_carlo_percentiles.melt(
                        id_vars="Month",
                        var_name="Percentile",
                        value_name="Simulated Portfolio Value",
                    )
                    monte_carlo_chart = px.line(
                        monte_carlo_plot_data,
                        x="Month",
                        y="Simulated Portfolio Value",
                        color="Percentile",
                        title="Monte Carlo Simulation Percentile Paths",
                    )
                    monte_carlo_chart.add_hline(
                        y=target_amount,
                        line_dash="dash",
                        line_color="red",
                        annotation_text="목표금액",
                    )
                    monte_carlo_chart.update_layout(
                        xaxis_title="Month",
                        yaxis_title="Simulated Portfolio Value",
                        height=550,
                    )
                    st.plotly_chart(monte_carlo_chart, use_container_width=True)

# 여섯 번째 탭에는 앱 전체의 투자 의사결정 흐름을 교육용으로 설명합니다.
with tabs[5]:
    st.subheader("강의 해설")

    st.header("Robo-Advisor is not a fortune teller.")
    st.header("Recommendation ≠ Prediction")
    st.info(
        "이 페이지는 지금까지 구현한 Robo-Advisor가 어떤 순서로 투자자와 ETF를 분석하는지 "
        "초보자도 이해할 수 있도록 정리한 교육용 해설입니다."
    )
    st.warning("Asset Label ≠ Actual Risk")
    st.warning("Low Correlation ≠ Low Risk")
    st.info("Return tells us how much we earned. Drawdown tells us what we had to endure.")
    st.info("The future is not a single return. It is a distribution of possible outcomes.")

    st.divider()

    with st.expander("1. Know Yourself — 투자자를 먼저 이해한다", expanded=True):
        st.write(
            "Robo-Advisor의 출발점은 ETF가 아니라 투자자입니다. "
            "Financial Profile과 Behavioral Profile을 이용해 투자자의 Risk Capacity와 Risk Tolerance를 함께 봅니다."
        )
        st.write(
            "단순히 “나는 공격적인 투자자다”라고 묻는 대신 투자기간, 최대 감내손실, 소득 안정성 같은 재무 여건을 확인합니다. "
            "동시에 시장 급락 시 행동, FOMO, 손실 스트레스처럼 실제 투자 행동을 흔들 수 있는 행동재무학적 요소도 함께 고려합니다."
        )

    with st.expander("2. Know Your Assets — 자산을 실제 데이터로 이해한다"):
        st.write(
            "ETF를 단순히 주식, 채권, REITs, 원자재라는 이름만으로 판단하지 않습니다. "
            "최근 5년 실제 데이터에서 나타난 Historical Return, Volatility, Sharpe Ratio, Maximum Drawdown, Correlation을 분석합니다."
        )
        st.warning("Asset Label ≠ Actual Risk")
        st.write(
            "예를 들어 채권 ETF도 금리상승기에는 손실이 발생할 수 있습니다. "
            "REITs도 이름은 부동산이지만 특정 시기에는 주식시장과 높은 상관관계를 보일 수 있습니다."
        )
        st.write("또한 낮은 상관계수는 분산효과 가능성을 뜻할 수 있지만, 그 자산 자체의 변동성이나 손실위험이 낮다는 뜻은 아닙니다.")

    with st.expander("3. Discover Actual Asset Behavior — 데이터가 자산을 다시 분류한다"):
        st.write(
            "K-Means Clustering은 ETF를 기존 자산군 이름이 아니라 실제 위험·수익 특성이 비슷한 ETF끼리 묶습니다."
        )
        st.write(
            "중요한 점은 K-Means가 ETF가 주식인지, 채권인지, 금인지 알지 못한다는 것입니다. "
            "알고리즘은 CAGR, 변동성, MDD, Sharpe Ratio, 상관관계 같은 데이터만 보고 군집을 만듭니다."
        )

    with st.expander("4. Match Investor & Portfolio — 투자자와 자산을 연결한다"):
        st.write(
            "Risk Score와 재무목표를 Cluster의 위험·수익 특성과 연결해 개인별 ETF 비중을 제안합니다."
        )
        st.write(
            "목표수익률을 억지로 맞추기 위해 위험을 높이지 않습니다. "
            "목표수익률과 투자성향이 맞지 않으면 투자기간, 적립금, 목표금액 또는 위험수준을 다시 검토해야 합니다."
        )

    with st.expander("5. Test the Portfolio — 과거에 어떻게 움직였는지 확인한다"):
        st.write(
            "Historical Backtest와 Maximum Drawdown을 이용해 추천 포트폴리오가 과거에 어떤 수익과 위험을 보였는지 확인합니다."
        )
        st.info("Return tells us how much we earned. Drawdown tells us what we had to endure.")
        st.write(
            "Backtest는 미래 성과를 보장하지 않습니다. "
            "현재 시점의 정보로 만든 포트폴리오를 과거에 적용하므로 look-ahead bias가 있을 수 있습니다."
        )

    with st.expander("6. Think in Scenarios — 미래를 하나의 숫자로 보지 않는다"):
        st.write(
            "Monte Carlo Simulation은 미래를 예측하는 도구가 아닙니다. "
            "과거 데이터의 수익률과 변동성이 지속된다는 가정 아래 가능한 여러 결과를 반복적으로 시뮬레이션하는 교육용 분석입니다."
        )
        st.info("The future is not a single return. It is a distribution of possible outcomes.")

    with st.expander("7. Human Judgment — 최종 판단은 사람이 한다"):
        st.write(
            "AI와 알고리즘은 투자 의사결정을 지원하지만 미래를 알 수 없습니다. "
            "시장환경, 금리, 변동성, 자산 간 상관관계는 시간이 지나며 달라질 수 있습니다."
        )
        st.write("따라서 최종 투자 판단은 항상 사람이 해야 합니다.")

    st.divider()
    st.write("전체 의사결정 흐름")
    st.code(
        """Know Yourself
↓
Know Your Assets
↓
Discover Actual Asset Behavior
↓
Match Investor & Portfolio
↓
Backtest & Drawdown
↓
Scenario Analysis
↓
Human Judgment""",
        language="text",
    )

    st.divider()
    st.header("A good Robo-Advisor does not predict the future.")
    st.header("It helps investors make better decisions under uncertainty.")
    st.warning(
        "본 앱은 과거 데이터를 기반으로 투자성향과 자산의 위험·수익 특성을 분석하는 교육용 시뮬레이션입니다. "
        "미래 수익률, 투자성과 또는 목표금액 달성을 보장하지 않습니다."
    )
