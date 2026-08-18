# Deployment Guide

이 문서는 AI ETF Robo-Advisor 앱을 GitHub와 Streamlit Community Cloud를 이용해 웹에 배포하는 방법을 초보자 관점에서 설명합니다.

## 1. GitHub 계정 준비

1. https://github.com 에 접속합니다.
2. GitHub 계정이 없다면 회원가입을 합니다.
3. 로그인한 상태인지 확인합니다.

## 2. 새 Repository 생성

1. GitHub 오른쪽 위의 `+` 버튼을 클릭합니다.
2. `New repository`를 선택합니다.
3. Repository 이름을 입력합니다. 예: `ai-etf-robo-advisor`
4. 공개 배포를 원하면 `Public`, 개인 보관용이면 `Private`를 선택합니다.
5. `Create repository`를 클릭합니다.

## 3. 프로젝트 파일 업로드

Repository에 최소한 다음 파일을 업로드합니다.

- `app.py`
- `requirements.txt`
- `README.md`
- `DEPLOYMENT.md`
- `.gitignore`

GitHub 웹 화면의 `Add file` 버튼을 이용해 업로드할 수도 있고, Git 명령어를 사용할 수도 있습니다.

## 4. 개인정보 업로드 금지

API Key, 비밀번호, 개인 토큰, `.env` 파일 같은 민감한 정보는 GitHub에 올리면 안 됩니다.

이 앱은 현재 별도의 API Key 없이 `yfinance`로 공개 ETF 데이터를 가져오도록 구성되어 있습니다. 향후 외부 API를 추가한다면 API Key는 Streamlit Secrets 또는 환경변수로 관리해야 합니다.

## 5. Streamlit Community Cloud 접속

1. https://streamlit.io/cloud 에 접속합니다.
2. GitHub 계정으로 로그인합니다.
3. 처음 사용하는 경우 GitHub 연결 권한을 승인합니다.

## 6. GitHub Repository 연결

1. Streamlit Community Cloud에서 `New app` 또는 `Create app`을 클릭합니다.
2. 방금 만든 GitHub Repository를 선택합니다.
3. Branch는 보통 `main`을 선택합니다.

## 7. Main file 지정

Main file path에는 다음을 입력합니다.

```text
app.py
```

Streamlit은 이 파일을 기준으로 앱을 실행합니다.

## 8. Deploy

1. 설정을 확인합니다.
2. `Deploy` 버튼을 클릭합니다.
3. Streamlit Cloud가 `requirements.txt`에 있는 패키지를 설치하고 앱을 실행할 때까지 기다립니다.

## 9. 생성된 URL로 앱 접속

배포가 완료되면 Streamlit Cloud가 웹 주소를 만들어 줍니다. 해당 URL을 클릭하면 브라우저에서 앱을 사용할 수 있습니다.

## 10. 스마트폰 브라우저에서 접속

1. 배포된 Streamlit 앱 URL을 복사합니다.
2. 스마트폰의 Chrome, Safari 같은 브라우저에 붙여넣습니다.
3. 같은 URL을 수강생에게 공유하면 각자 스마트폰에서도 접속할 수 있습니다.

## 배포 전 체크리스트

- `app.py`가 프로젝트 최상위 폴더에 있는지 확인
- `requirements.txt`가 있는지 확인
- 민감한 개인정보나 API Key가 없는지 확인
- 로컬에서 `streamlit run app.py`가 정상 실행되는지 확인
- 인터넷 연결이 가능한 환경인지 확인

## 교육용 주의사항

본 앱은 교육용 시뮬레이션입니다. 실제 투자 권유, 자문, 매매 추천이 아닙니다. 과거 성과는 미래 수익을 보장하지 않습니다.
