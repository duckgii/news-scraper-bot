<div align="center">

# news-scraper-bot

**매일 아침 경제 기사 10개를 골라 요약하고, 투자 브리핑과 함께 노션에 올리는 자동화 봇**

![Python](https://img.shields.io/badge/Python_3.11-3776AB?style=flat-square&logo=python&logoColor=white)
![OpenAI](https://img.shields.io/badge/gpt--4o--mini-412991?style=flat-square&logo=openai&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=flat-square&logo=scikitlearn&logoColor=white)
![Notion API](https://img.shields.io/badge/Notion_API-000000?style=flat-square&logo=notion&logoColor=white)
![GitHub Actions](https://img.shields.io/badge/GitHub_Actions-2088FF?style=flat-square&logo=githubactions&logoColor=white)

</div>

> 결과는 [노션 페이지](https://knowing-bagel-55f.notion.site/254e8e10756f8067bd04d6cde4751818?source=copy_link)에서 볼 수 있습니다.

## 왜 만들었나

경제 뉴스를 매일 챙겨 보고 싶었지만, 포털에서 같은 사건을 다룬 기사를 여러 번 읽느라 시간이 들었습니다. 그날 많이 보도된 이슈만 골라 한 번씩 요약해 두면 아침에 노션 페이지 하나만 보면 됩니다.

## 동작 순서

GitHub Actions가 매일 08:00(KST)에 `run.py`를 실행합니다.

| 단계 | 하는 일 | 파일 |
|:--|:--|:--|
| 1. 수집 | 금리, 환율, 코스피, 유가, 부동산 등 키워드 30여 개로 네이버 뉴스 검색 API를 호출 | `naver_econ_news.py` |
| 2. 거르기 | 오늘(KST) 기사만 남기고 연예, 스포츠, 광고성 기사는 정규식으로 제외, URL 추적 파라미터 정리 | |
| 3. 중복 제거 | 제목 유사도(rapidfuzz, 93점 이상)가 높은 기사를 하나로 합침 | |
| 4. 이슈 묶기 | 제목을 문자 n-gram TF-IDF로 벡터화하고 DBSCAN(코사인 거리)으로 같은 사건끼리 묶음 | |
| 5. 선정 | 기사가 많이 몰린 묶음부터 고르되 제목이 겹치지 않게 10개 선택, 모자라면 단독 기사로 채움 | |
| 6. 요약 | 본문을 추출해 2,500자 단위로 나눠 부분 요약한 뒤, 짧은 제목과 5문장 요약으로 합침 (map-reduce) | |
| 7. 투자 브리핑 | 요약 10개만 근거로 핵심 테마, 이슈별 전파 경로와 시나리오, 자산군별 관찰 포인트를 JSON으로 정리 (개별 종목 언급 금지) | |
| 8. 게시 | 날짜별 노션 페이지를 만들고 기사 요약과 이슈별 토글 블록을 추가 | `push_notion_daily.py` |

## 결과물

매일 아침 노션의 "뉴스 스크랩" 페이지 아래에 `경제 뉴스 요약 - 날짜` 페이지가 하나씩 생깁니다.

페이지 위쪽에는 투자 브리핑(핵심 테마, 이슈 설명서, 자산군 플레이북, 관찰 포인트)이 있고, 이슈는 토글을 열면 무슨 일이 있었는지, 왜 중요한지, 전파 경로, 시나리오가 나옵니다.

| 브리핑 첫 화면 | 이슈 토글을 연 화면 |
|:--:|:--:|
| ![브리핑](https://raw.githubusercontent.com/shinyeonggi/duckgii-readme-runner/main/assets/news-scraper-bot/13-notion-page.png) | ![이슈 토글](https://raw.githubusercontent.com/shinyeonggi/duckgii-readme-runner/main/assets/news-scraper-bot/14-notion-issue.png) |

아래로 내리면 고른 기사 10개의 요약과 원문 링크가 이어집니다.

![기사 요약](https://raw.githubusercontent.com/shinyeonggi/duckgii-readme-runner/main/assets/news-scraper-bot/15-notion-articles.png)

## 실행 가이드

두 가지 방법이 있습니다. 먼저 내 컴퓨터에서 한 번 돌려 보고, 잘 되면 GitHub Actions에 올려 매일 자동으로 돌게 하는 순서를 권합니다.

### 준비물

| 필요한 것 | 받는 곳 | 들어갈 변수 |
|:--|:--|:--|
| Python 3.11 | [python.org](https://www.python.org/downloads/) | |
| 네이버 검색 API 키 | [네이버 개발자센터](https://developers.naver.com/apps/#/register)에서 애플리케이션 등록, 사용 API로 "검색" 선택 | `NAVER_CLIENT_ID`, `NAVER_CLIENT_SECRET` |
| OpenAI API 키 | [platform.openai.com](https://platform.openai.com/api-keys) | `OPENAI_API_KEY` |
| 노션 통합 토큰 | [notion.so/my-integrations](https://www.notion.so/my-integrations)에서 새 통합 만들기 | `NOTION_TOKEN` |
| 글을 쌓을 노션 페이지 ID | 노션에서 빈 페이지를 만들고, 오른쪽 위 `...` > 연결에서 위 통합을 추가. 페이지 주소 끝의 32자리가 ID | `NOTION_PARENT_PAGE_ID` |

> 노션 페이지에 통합을 연결하지 않으면 토큰이 맞아도 글을 만들 수 없습니다.

### 방법 1. 내 컴퓨터에서 실행

**1단계. 코드 받기**

```bash
git clone https://github.com/duckgii/news-scraper-bot.git
cd news-scraper-bot
```

![1단계: 코드 받기](https://raw.githubusercontent.com/shinyeonggi/duckgii-readme-runner/main/assets/news-scraper-bot/01-clone.png)

`naver_econ_news.py`, `push_notion_daily.py`, `run.py`, `requirements.txt`가 보이면 됩니다.

**2단계. 가상환경 만들기**

```bash
python3 -m venv .venv
source .venv/bin/activate      # Windows는 .venv\Scripts\activate
```

![2단계: 가상환경](https://raw.githubusercontent.com/shinyeonggi/duckgii-readme-runner/main/assets/news-scraper-bot/02-venv.png)

**3단계. 패키지 설치**

```bash
pip install -r requirements.txt
```

![3단계: 패키지 설치](https://raw.githubusercontent.com/shinyeonggi/duckgii-readme-runner/main/assets/news-scraper-bot/03-pip.png)

마지막 줄에 `Successfully installed ...`가 나오면 끝난 것입니다.

**4단계. 키 없이 실행하면 어떻게 되는지 보기**

```bash
python run.py
```

![4단계: 키 없이 실행](https://raw.githubusercontent.com/shinyeonggi/duckgii-readme-runner/main/assets/news-scraper-bot/04-nokey.png)

키를 넣기 전에는 위처럼 `환경변수 NAVER_CLIENT_ID/SECRET 필요(.env)` 오류로 바로 멈춥니다. 코드가 실행 전에 키부터 확인하기 때문이고, 설치는 제대로 된 상태입니다.

**5단계. `.env` 파일 만들기**

프로젝트 폴더에 `.env` 파일을 만들고 준비물에서 받은 값을 넣습니다.

```bash
NAVER_CLIENT_ID=발급받은_ID
NAVER_CLIENT_SECRET=발급받은_SECRET
OPENAI_API_KEY=sk-...
NOTION_TOKEN=ntn_...
NOTION_PARENT_PAGE_ID=노션_페이지_ID
```

![5단계: .env 파일](https://raw.githubusercontent.com/shinyeonggi/duckgii-readme-runner/main/assets/news-scraper-bot/05-envfile.png)

`.env`는 `.gitignore`에 들어 있어서 커밋되지 않습니다.

**6단계. 실행**

```bash
python run.py
```

기사 수집, 요약, 노션 게시가 차례로 돌고 마지막에 `✅ 완료`가 출력됩니다. 노션 페이지를 새로고침하면 오늘 날짜 페이지가 생겨 있습니다.

### 방법 2. GitHub Actions로 매일 자동 실행

**1단계. 저장소 Fork**

오른쪽 위 `Fork` 버튼으로 내 계정에 복사합니다.

![Fork 버튼](https://raw.githubusercontent.com/shinyeonggi/duckgii-readme-runner/main/assets/news-scraper-bot/06-fork.png)

**2단계. Environment 만들기**

워크플로는 `전체 환경변수`라는 이름의 Environment에서 키를 읽습니다(`daily-news.yml`의 `environment:` 줄). 내 저장소의 Settings > Environments에서 `New environment`를 눌러 같은 이름으로 만듭니다. 다른 이름을 쓰고 싶으면 `daily-news.yml`의 `environment:` 값도 같이 바꿉니다.

![daily-news.yml의 environment 줄](https://raw.githubusercontent.com/shinyeonggi/duckgii-readme-runner/main/assets/news-scraper-bot/16-workflow-file.png)

![Environments 화면](https://raw.githubusercontent.com/shinyeonggi/duckgii-readme-runner/main/assets/news-scraper-bot/07-environments.png)

**3단계. Secret 5개 등록**

만든 Environment에 들어가 `Add environment secret`으로 다섯 개를 등록합니다. 이름은 아래 화면과 똑같이 씁니다.

| Secret 추가 창 | 다 등록한 모습 |
|:--:|:--:|
| ![Secret 추가](https://raw.githubusercontent.com/shinyeonggi/duckgii-readme-runner/main/assets/news-scraper-bot/09-add-secret.png) | ![Secret 목록](https://raw.githubusercontent.com/shinyeonggi/duckgii-readme-runner/main/assets/news-scraper-bot/08-env-secrets.png) |

값은 저장한 뒤 다시 볼 수 없고 이름만 보입니다.

**4단계. 워크플로 켜기와 수동 실행**

Actions 탭으로 갑니다. Fork한 저장소는 처음에 워크플로가 꺼져 있어서 `I understand my workflows, go ahead and enable them`을 눌러야 합니다. 왼쪽에서 `Daily Econ News (KST 08:00)`를 고르면 오른쪽에 `Run workflow` 버튼이 생기고, 눌러서 바로 한 번 돌려 볼 수 있습니다.

![Actions 탭](https://raw.githubusercontent.com/shinyeonggi/duckgii-readme-runner/main/assets/news-scraper-bot/10-actions.png)

**5단계. 매일 08:00 실행 확인**

`cron: "0 23 * * *"`(UTC 23시, 한국 시간 08시)로 매일 돕니다. 실행 기록은 Actions 탭에 쌓입니다.

### 자주 나는 문제

| 증상 | 원인과 해결 |
|:--|:--|
| `AssertionError: 환경변수 NAVER_CLIENT_ID/SECRET 필요(.env)` | `.env`가 없거나 위치가 다릅니다. `run.py`와 같은 폴더에 만들었는지 확인합니다. Actions에서는 Secret 이름 오타나 Environment 이름을 확인합니다. |
| 워크플로 옆에 `Disabled`가 붙어 있음 | 저장소에 60일 동안 활동이 없으면 GitHub이 예약 실행을 멈춥니다. 워크플로를 고르고 `Enable workflow`를 누르면 다시 돕니다. 이 저장소도 지금은 이 상태입니다. |

![60일 비활성으로 꺼진 워크플로](https://raw.githubusercontent.com/shinyeonggi/duckgii-readme-runner/main/assets/news-scraper-bot/11-workflow.png)

> 투자 브리핑은 일반 정보 제공용이며 투자 권유가 아닙니다.
