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

## 실행

```bash
pip install -r requirements.txt
# 아래 환경 변수를 .env에 설정한 뒤 실행
python run.py
```

필요한 환경 변수

| 이름 | 용도 |
|:--|:--|
| `NAVER_CLIENT_ID`, `NAVER_CLIENT_SECRET` | 네이버 뉴스 검색 API |
| `OPENAI_API_KEY` | 기사 요약, 투자 브리핑 |
| `NOTION_TOKEN`, `NOTION_PARENT_PAGE_ID` | 노션 페이지 생성 위치 |

GitHub Actions에서는 같은 값을 저장소 Secrets에 넣으면 `.github/workflows/daily-news.yml`이 매일 실행합니다. `workflow_dispatch`로 바로 돌려 볼 수도 있습니다.

> 투자 브리핑은 일반 정보 제공용이며 투자 권유가 아닙니다.
