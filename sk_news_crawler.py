"""
SK하이닉스 뉴스 크롤러 v5
- 본인이 직접 분석한 결과 반영:
  fds-news-item-list-tab은 10개 묶음. 진짜 기사 단위는 headline span 자체.
- headline 60개를 직접 순회하면서 각자의 가장 가까운 부모(a 태그)에서 정보 추출
"""

from bs4 import BeautifulSoup
from selenium import webdriver
from selenium.webdriver.chrome.options import Options
import time
import pandas as pd
from datetime import datetime, timedelta


def build_url(keyword, start_date, end_date):
    ds_nso = start_date.replace(".", "")
    de_nso = end_date.replace(".", "")
    return (
        f"https://search.naver.com/search.naver?"
        f"where=news&query={keyword}"
        f"&sm=tab_opt&sort=1&photo=0&field=0&pd=3"
        f"&ds={start_date}&de={end_date}"
        f"&nso=so:r,p:from{ds_nso}to{de_nso},a:all"
    )


def scroll_to_load(wd, max_scrolls=20):
    """headline 개수가 더 이상 늘지 않으면 중단"""
    prev = 0
    same = 0
    for i in range(max_scrolls):
        wd.execute_script("window.scrollTo(0, document.body.scrollHeight);")
        time.sleep(2)
        soup = BeautifulSoup(wd.page_source, "html.parser")
        cur = len(soup.select("span.sds-comps-text-type-headline1"))
        if cur == prev:
            same += 1
            if same >= 2:
                break
        else:
            same = 0
        prev = cur


def crawl_period(wd, keyword, start_date, end_date, news_data):
    url = build_url(keyword, start_date, end_date)
    try:
        wd.get(url)
        time.sleep(2.5)
        scroll_to_load(wd, max_scrolls=20)

        soup = BeautifulSoup(wd.page_source, "html.parser")

        # 핵심: headline span 60개를 직접 순회
        headlines = soup.select("span.sds-comps-text-type-headline1")

        seen_titles = set()
        count = 0

        for h in headlines:
            title = h.get_text(separator="", strip=True)
            if not title or title in seen_titles:
                continue
            seen_titles.add(title)

            # headline → 부모 a 태그 (제목 링크)
            title_a = h.find_parent("a")
            link = title_a.get("href", "") if title_a else ""

            # title_a의 형제 또는 가까운 친척에서 본문/언론사/날짜 찾기
            # 핵심: title_a의 부모 div(=Z32f...) 까지만 올라가서 그 안에서 검색
            # 이 div가 한 기사의 정보를 다 담은 단위
            search_root = title_a.parent if title_a else h

            # 본문 요약
            body_span = search_root.select_one("span.sds-comps-text-type-body1")
            description = body_span.get_text(separator="", strip=True) if body_span else ""

            # 언론사 — search_root에 없으면 한 단계 더 위로
            press = ""
            press_span = search_root.select_one("span.sds-comps-profile-info-title-text")
            if not press_span and search_root.parent:
                press_span = search_root.parent.select_one("span.sds-comps-profile-info-title-text")
            if press_span:
                press = press_span.get_text(strip=True)

            # 상대 날짜 — search_root와 그 부모에서 찾기
            relative_date = ""
            search_areas = [search_root]
            if search_root.parent:
                search_areas.append(search_root.parent)

            for area in search_areas:
                for sp in area.select("span.sds-comps-text"):
                    txt = sp.get_text(strip=True)
                    if "전" in txt and ("시간" in txt or "분" in txt or "일" in txt or "주" in txt):
                        relative_date = txt
                        break
                    if txt.count(".") == 2 and len(txt) <= 12 and txt and txt[0].isdigit():
                        relative_date = txt
                        break
                if relative_date:
                    break

            news_data.append([
                keyword, start_date, end_date,
                relative_date, press, title, description, link
            ])
            count += 1

        print(f"  → {count}개 수집 (누적 {len(news_data)}개)")

    except Exception as ex:
        print(f"  오류: {ex}")


def generate_date_ranges(start_str, end_str, step_days=7):
    start = datetime.strptime(start_str, "%Y.%m.%d")
    end = datetime.strptime(end_str, "%Y.%m.%d")
    ranges = []
    current = start
    while current <= end:
        next_day = current + timedelta(days=step_days - 1)
        if next_day > end:
            next_day = end
        ranges.append((current.strftime("%Y.%m.%d"), next_day.strftime("%Y.%m.%d")))
        current = next_day + timedelta(days=1)
    return ranges


def main():
    KEYWORD = "SK하이닉스"
    START_DATE = "2024.04.14"
    END_DATE = "2026.04.13"
    STEP_DAYS = 7

    options = Options()
    options.add_argument("--disable-blink-features=AutomationControlled")
    options.add_argument("user-agent=Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                         "AppleWebKit/537.36 (KHTML, like Gecko) "
                         "Chrome/120.0.0.0 Safari/537.36")
    wd = webdriver.Chrome(options=options)

    news_data = []
    date_ranges = generate_date_ranges(START_DATE, END_DATE, STEP_DAYS)
    print(f"총 {len(date_ranges)}개 기간 크롤링 예정")

    try:
        for idx, (ds, de) in enumerate(date_ranges):
            print(f"\n[{idx + 1}/{len(date_ranges)}] {ds} ~ {de}")
            crawl_period(wd, KEYWORD, ds, de, news_data)

            if (idx + 1) % 20 == 0:
                temp_df = pd.DataFrame(
                    news_data,
                    columns=('keyword', 'period_start', 'period_end', 'relative_date',
                             'press', 'title', 'description', 'link')
                )
                temp_df.to_csv(f'sk_news_temp_{idx + 1}.csv',
                               index=False, encoding='utf-8-sig')
                print(f"  >> 중간 저장: sk_news_temp_{idx + 1}.csv")

    except KeyboardInterrupt:
        print("\n사용자 중단")
    finally:
        wd.quit()

    df = pd.DataFrame(
        news_data,
        columns=('keyword', 'period_start', 'period_end', 'relative_date',
                 'press', 'title', 'description', 'link')
    )
    df = df.drop_duplicates(subset=['title'])
    df.to_csv('sk_hynix_news.csv', index=False, encoding='utf-8-sig')
    df.to_csv('sk_hynix_news_excel.csv', index=False, encoding='cp949')

    print(f"\n===== 완료 =====")
    print(f"총 수집 기사: {len(df)}개")


if __name__ == "__main__":
    main()
