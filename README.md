# AI ETF Robo-Advisor — Educational Simulation

AI ETF Robo-Advisor는 투자자의 Financial Profile과 Behavioral Profile을 분석하고, ETF의 과거 위험·수익 데이터를 이용해 데이터 기반 포트폴리오를 제안하는 교육용 Robo-Advisor 앱입니다.

이 앱은 실제 투자 권유, 자문, 매매 추천이 아닙니다. 과거 성과는 미래 수익을 보장하지 않습니다.

## 주요 기능

- Financial & Behavioral Risk Profiling
- Financial Goal Analysis
- Historical ETF Data Analysis
- CAGR / Volatility / Sharpe / MDD / Correlation
- K-Means Data-Driven Asset Clustering
- Personalized Portfolio Allocation
- Historical Backtest
- Drawdown Analysis
- Monte Carlo Scenario Simulation

## 핵심 철학

- Robo-Advisor is not a fortune teller.
- Recommendation != Prediction
- Asset Label != Actual Risk
- The future is not a single return. It is a distribution of possible outcomes.

## 로컬 실행 방법

처음 실행하는 경우, 프로젝트 폴더에서 아래 명령어를 순서대로 실행합니다.

```bash
pip install -r requirements.txt
```

```bash
streamlit run app.py
```

명령어 실행 후 브라우저가 자동으로 열리거나, 터미널에 표시되는 주소로 접속하면 됩니다. 보통 주소는 다음과 같습니다.

```text
http://localhost:8501
```

## 데이터 안내

ETF 가격 데이터는 `yfinance`를 통해 앱 실행 시 인터넷에서 다운로드합니다. 따라서 앱을 실행하는 환경에서 인터넷 연결이 필요합니다.

## 교육용 주의사항

본 앱은 과거 데이터를 기반으로 투자성향과 자산의 위험·수익 특성을 분석하는 교육용 시뮬레이션입니다. 미래 수익률, 투자성과 또는 목표금액 달성을 보장하지 않습니다.
