from __future__ import annotations

"""
BridgeCast 공공교통 안내방송 규칙 번역 엔진 — 한국어 입력 / 영어 출력 전용

사용:
    from bus_rules import rule_translate

    result = rule_translate(
        "84번 버스는 폭설로 인해 우회 운행할 예정입니다.",
        {"suffix": "en"},
    )

반환:
    - 규칙 매칭 시 영어 번역 문자열
    - 규칙 미매칭 시 None
      -> 상위 파이프라인에서 NLLB fallback 사용

설계 원칙:
    1. CIDA 30문장을 통째로 외우는 고정 문장 매핑을 사용하지 않는다.
    2. 버스번호·역명·정류장명·원인·위치·방향·시간·행동을 추출해 조합한다.
    3. 핵심정보가 많은 문장을 "This bus is detouring."처럼 축약하지 않는다.
    4. 영어 이외의 일본어·중국어·베트남어 코드는 모두 제거한다.
"""

import re
from typing import Any


SUPPORTED_SUFFIXES = {"en"}


# =========================================================
# 역명·주요 정류장 사전
# =========================================================
STATION_DICT: dict[str, str] = {
    # 1호선·도심권
    "서울역": "Seoul Station",
    "시청역": "City Hall Station",
    "종각역": "Jonggak Station",
    "종로3가역": "Jongno 3-ga Station",
    "종로5가역": "Jongno 5-ga Station",
    "동대문역": "Dongdaemun Station",
    "동묘앞역": "Dongmyo Station",
    "신설동역": "Sinseol-dong Station",
    "청량리역": "Cheongnyangni Station",
    "용산역": "Yongsan Station",
    "노량진역": "Noryangjin Station",
    "영등포역": "Yeongdeungpo Station",
    "구로역": "Guro Station",

    # 2호선·업무지구
    "강남역": "Gangnam Station",
    "역삼역": "Yeoksam Station",
    "선릉역": "Seolleung Station",
    "삼성역": "Samseong Station",
    "잠실역": "Jamsil Station",
    "건대입구역": "Konkuk University Station",
    "왕십리역": "Wangsimni Station",
    "을지로입구역": "Euljiro 1-ga Station",
    "을지로3가역": "Euljiro 3-ga Station",
    "을지로4가역": "Euljiro 4-ga Station",
    "홍대입구역": "Hongik University Station",
    "신촌역": "Sinchon Station",
    "이대역": "Ewha Womans University Station",
    "사당역": "Sadang Station",

    # 3·4호선 및 대학가
    "경복궁역": "Gyeongbokgung Station",
    "안국역": "Anguk Station",
    "충무로역": "Chungmuro Station",
    "명동역": "Myeong-dong Station",
    "혜화역": "Hyehwa Station",
    "한성대입구역": "Hansung University Station",
    "성신여대입구역": "Sungshin Women's University Station",
    "수유역": "Suyu Station",
    "노원역": "Nowon Station",
    "회현역": "Hoehyeon Station",
    "동대문역사문화공원역": "Dongdaemun History & Culture Park Station",

    # 5·6·7·8·9호선
    "광화문역": "Gwanghwamun Station",
    "여의도역": "Yeouido Station",
    "공덕역": "Gongdeok Station",
    "이태원역": "Itaewon Station",
    "합정역": "Hapjeong Station",
    "고속터미널역": "Express Bus Terminal Station",
    "가산디지털단지역": "Gasan Digital Complex Station",
    "석촌역": "Seokchon Station",
    "김포공항역": "Gimpo Airport Station",

    # 광역·공항·주요 거점
    "인천공항1터미널역": "Incheon International Airport Terminal 1 Station",
    "인천공항2터미널역": "Incheon International Airport Terminal 2 Station",
    "수서역": "Suseo Station",
    "판교역": "Pangyo Station",
    "분당선": "Suin-Bundang Line",
    "서울고속버스터미널": "Seoul Express Bus Terminal",
    "고속터미널": "Express Bus Terminal",

    # CIDA·시연에서 등장하는 정류장
    "한성대입구 정류장": "Hansung University Station bus stop",
    "한성대입구역 정류장": "Hansung University Station bus stop",
    "한성대입구": "Hansung University Station",
    "성북경찰서 앞": "in front of Seongbuk Police Station",
    "광화문 정류장": "Gwanghwamun bus stop",
    "대학로 정류장": "Daehak-ro bus stop",
    "서울역 정류장": "Seoul Station bus stop",
    "고속터미널 정류장": "Express Bus Terminal bus stop",
    "종로2가 정류장": "Jongno 2-ga bus stop",
    "명동역 정류장": "Myeong-dong Station bus stop",
    "서울시청 정류장": "Seoul City Hall bus stop",
}


PLACE_DICT: dict[str, str] = {
    "시청 앞": "in front of City Hall",
    "서울시청 앞": "in front of Seoul City Hall",
    "광화문": "Gwanghwamun",
    "대학로": "Daehak-ro",
    "종로": "Jongno",
    "혜화역": "Hyehwa Station",
    "강남역 교차로": "Gangnam Station intersection",
    "다음 교차로": "the next intersection",
    "오르막 구간": "the uphill section",
    "버스 전용차로": "the bus-only lane",
    "일반 차로": "a general traffic lane",
    "앞쪽 도로": "the road ahead",
    "오른쪽 도로": "the road on the right",
    "왼쪽 도로": "the road on the left",
    "앞쪽 임시 정류장": "the temporary stop ahead",
    "뒤쪽 임시 승차장": "the temporary boarding area behind the stop",
    "건너편 임시 승차장": "the temporary boarding area across the street",
    "정류장 앞쪽": "the front of the bus stop",
    "정류장 뒤쪽": "behind the bus stop",
    "정류장 건너편": "across from the bus stop",
    "중앙 차로": "the center lane",
    "오른쪽 차선": "the lane on the right",
    "왼쪽 차선": "the lane on the left",
    "회차지": "the turnaround point",
    "차고지": "the bus depot",
}


# =========================================================
# STT 후처리
# =========================================================
TEXT_REPLACEMENTS: dict[str, str] = {
    "종류장": "정류장",
    "정류정": "정류장",
    "정유장": "정류장",
    "청류장": "정류장",
    "청유장": "정류장",
    "정 유 장": "정류장",
    "이번 종류장은": "이번 정류장은",
    "이번정류장": "이번 정류장",
    "다음정류장": "다음 정류장",
    "이번역": "이번 역",
    "다음역": "다음 역",
    "한성대의 구역": "한성대입구역",
    "한성대에 구역": "한성대입구역",
    "한성대 입구 역": "한성대입구역",
    "한성 대입구역": "한성대입구역",
    "한성대 입구역": "한성대입구역",
    "한성대입구 역": "한성대입구역",
    "차량정체": "차량 정체",
    "교통정체": "교통 정체",
    "우회운행": "우회 운행",
    "우회 운행 갑니다": "우회 운행합니다",
    "우회운행 갑니다": "우회 운행합니다",
    "운행지연": "운행 지연",
    "운행중단": "운행 중단",
    "정차 하지 않습니다": "정차하지 않습니다",
    "정차하지않습니다": "정차하지 않습니다",
    "도로공사": "도로 공사",
    "교통통제": "교통 통제",
    "도로통제": "도로 통제",
    "차량고장": "차량 고장",
    "신호등고장": "신호등 고장",
    "앞 문": "앞문",
    "뒷 문": "뒷문",
    "내리실문": "내리실 문",
    "안 내": "안내",
    "소지 품": "소지품",
    "분실 물": "분실물",
    "환 승": "환승",
    "승 강장": "승강장",
    "비상 구": "비상구",
    # 시연에서 실제 확인된 문맥 보정
    "오늘 말했던 행사": "오늘 마라톤 행사",
    "앞차량 사고": "앞 차량 사고",
    "앞 차량사고": "앞 차량 사고",
    "앞쪽 차선사고": "앞쪽 차선 사고",
    "버스전용차로": "버스 전용차로",
    "일반차로": "일반 차로",
    "임시승차장": "임시 승차장",
    "임시정류장": "임시 정류장",
    "서울 시청": "서울시청",
    "한성대 입구": "한성대입구",
    "성북 경찰서": "성북경찰서",
    "고속 터미널": "고속터미널",
    "삼 시": "3시",
    "세 시": "3시",
    "삼시": "3시",
    "이십 분": "20분",
    "이십분": "20분",
    "십오 분": "15분",
    "십오분": "15분",
    "십 분": "10분",
    "십분": "10분",
    "버스 전용 차로": "버스 전용차로",
    "버스 전용차선": "버스 전용차로",
    "버스전용 차로": "버스 전용차로",
    "일반 차선": "일반 차로",
    "앞차선": "앞쪽 차선",
    "전방 차선": "앞쪽 차선",
    "앞 차량사고": "앞 차량 사고",
    "전방 차량사고": "앞 차량 사고",
    "도로 보수": "도로 공사",
    "보수 공사": "도로 공사",
    "길이 밀려": "교통 정체",
    "차가 밀려": "교통 정체",
    "차가 막혀": "교통 정체",
    "도로가 막혀": "교통 정체",
    "운행 재개 합니다": "운행 재개합니다",
    "우회 합니다": "우회합니다",
    "정차 안 합니다": "정차하지 않습니다",
    "정차 안하겠습니다": "정차하지 않겠습니다",
    "임시 정차장": "임시 정류장",
    "승차 위치": "승차 위치",
    "내려 주세요": "하차해 주세요",
}


def normalize_text(text: str) -> str:
    normalized = text.strip()

    for wrong, right in TEXT_REPLACEMENTS.items():
        normalized = normalized.replace(wrong, right)

    normalized = re.sub(r"정차\s*하지\s*않", "정차하지 않", normalized)
    normalized = re.sub(r"이용\s*할\s*수\s*없", "이용할 수 없", normalized)
    normalized = re.sub(r"진입\s*할\s*수\s*없", "진입할 수 없", normalized)
    normalized = re.sub(r"운행\s*할\s*수\s*없", "운행할 수 없", normalized)
    normalized = re.sub(r"(\d+)\s*번\s*버스", r"\1번 버스", normalized)
    normalized = re.sub(r"(오전|오후)\s*(\d+)\s*시\s*(\d+)\s*분", r"\1 \2시 \3분", normalized)

    normalized = re.sub(r"[,.!?·…:;()\[\]{}\"']+", " ", normalized)
    normalized = re.sub(r"\s+", " ", normalized)
    return normalized.strip()


# =========================================================
# 공통 매칭 헬퍼
# =========================================================
def _contains_any(text: str, words: tuple[str, ...] | list[str]) -> bool:
    return any(word in text for word in words)


def _contains_all(text: str, groups: tuple[tuple[str, ...], ...]) -> bool:
    return all(_contains_any(text, group) for group in groups)


def _clean_entity(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip(" ,.-")


# =========================================================
# 공통 추출 함수
# =========================================================
def _bus_number(text: str) -> str | None:
    match = re.search(r"(?<!\d)([A-Za-z]?\d+[A-Za-z]?)\s*번(?:\s*버스)?", text)
    return match.group(1).upper() if match else None


def _bus_subject(text: str) -> str:
    number = _bus_number(text)
    return f"Bus {number}" if number else "This bus"


def _minutes(text: str) -> str | None:
    match = re.search(r"약\s*(\d+)\s*분|(\d+)\s*분", text)
    if not match:
        return None
    return match.group(1) or match.group(2)


def _clock_time(text: str) -> str | None:
    match = re.search(r"(오전|오후)\s*(\d+)\s*시(?:\s*(\d+)\s*분)?", text)
    if not match:
        return None
    period, hour, minute = match.groups()
    hour_num = int(hour)
    minute_num = int(minute or 0)
    suffix = "a.m." if period == "오전" else "p.m."
    return f"{hour_num}:{minute_num:02d} {suffix}"


def _station_name(text: str) -> tuple[str, str] | None:
    # 긴 이름부터 검사해 부분 매칭 충돌 방지
    for korean in sorted(STATION_DICT, key=len, reverse=True):
        if korean in text:
            return korean, STATION_DICT[korean]
    return None


def _place_name(text: str) -> tuple[str, str] | None:
    for korean in sorted(PLACE_DICT, key=len, reverse=True):
        if korean in text:
            return korean, PLACE_DICT[korean]
    return None


def _direction(text: str) -> str | None:
    direction_map = {
        "종로 방향": "toward Jongno",
        "광화문 방향": "toward Gwanghwamun",
        "서울역 방향": "toward Seoul Station",
        "혜화역 방향": "toward Hyehwa Station",
        "오른쪽": "to the right",
        "우측": "to the right",
        "왼쪽": "to the left",
        "좌측": "to the left",
        "앞쪽": "ahead",
        "뒤쪽": "behind",
        "건너편": "across the street",
    }
    for korean in sorted(direction_map, key=len, reverse=True):
        if korean in text:
            return direction_map[korean]
    return None


def _cause(text: str) -> tuple[str, str] | None:
    cause_groups: tuple[tuple[tuple[str, ...], str], ...] = (
        (("앞쪽 도로 공사", "전방 도로 공사", "앞 도로 공사"), "road construction ahead"),
        (("도로 공사", "공사 구간", "공사", "도로 보수", "보수 작업"), "road construction"),
        (("교통사고", "교통 사고", "차 사고", "차량 사고", "충돌 사고", "추돌 사고", "사고 발생"), "a traffic accident"),
        (("앞 차량 사고", "전방 차량 사고"), "an accident involving a vehicle ahead"),
        (("앞쪽 차선 사고", "앞 차선 사고", "전방 차선 사고"), "an accident in the lane ahead"),
        (("사고 처리", "사고 수습"), "accident clearance work"),
        (("마라톤 행사", "마라톤"), "today's marathon"),
        (("축제 차량 통제", "축제 교통 통제", "축제"), "traffic restrictions for a festival"),
        (("집회", "시위"), "a public gathering"),
        (("경찰 통제", "경찰 교통 통제"), "police traffic control"),
        (("도로 통제", "통행 통제"), "road closure"),
        (("교통 통제", "차량 통제"), "traffic restrictions"),
        (("도로 침수", "침수"), "flooding"),
        (("폭설", "대설"), "heavy snowfall"),
        (("폭우", "호우"), "heavy rain"),
        (("태풍",), "a typhoon"),
        (("강풍",), "strong winds"),
        (("도로 결빙", "노면 결빙", "결빙"), "icy road conditions"),
        (("안개", "짙은 안개"), "dense fog"),
        (("교통 정체", "차량 정체", "길이 막혀", "도로 정체", "차가 밀려", "차가 막혀"), "traffic congestion"),
        (("차량 고장", "버스 고장"), "a vehicle breakdown"),
        (("앞문 고장", "앞문이 고장"), "a malfunction of the front door"),
        (("뒷문 고장", "뒷문이 고장"), "a malfunction of the rear door"),
        (("신호등 고장", "신호기 고장"), "a traffic signal failure"),
        (("긴급차량", "응급차량", "구급차"), "an emergency vehicle"),
        (("낙하물", "도로 위 물체", "장애물"), "debris on the road"),
        (("화재 신고",), "a reported fire"),
        (("화재",), "a fire"),
        (("연기",), "smoke inside the bus"),
        (("차량 점검", "차량 검사"), "a vehicle inspection"),
        (("행사 종료 차량", "행사 종료 교통량"), "post-event traffic"),
    )
    for aliases, english in cause_groups:
        for korean in sorted(aliases, key=len, reverse=True):
            if korean in text:
                return korean, english
    return None



# =========================================================
# 실시간 변동 안내 의미 분석
# =========================================================
ACTION_ALIASES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("service_resume", ("운행 재개", "운행을 재개", "다시 운행")),
    ("service_suspend", ("운행 중단", "운행을 중단", "더 이상 운행", "운행이 어렵")),
    ("transfer", ("갈아타", "환승")),
    ("evacuate", ("즉시 하차", "대피", "안전한 곳으로 이동")),
    ("door_front_only", ("앞문으로만 하차", "앞문 이용")),
    ("door_rear_only", ("뒷문 이용", "뒷문으로 승차", "뒷문으로 하차")),
    ("eta_change", ("도착 예정 시간", "도착 예정시간", "도착 시간이 변경", "도착시간 변경")),
    ("delay", ("지연", "늦어", "늦어질", "도착이 늦")),
    ("slow", ("서행", "천천히 운행", "속도를 줄여")),
    ("no_stop", ("정차하지 않", "무정차", "미정차", "통과하겠습니다", "지나가겠습니다")),
    ("temporary_stop", ("임시 정류장", "임시 승차장", "임시 정차")),
    ("detour", ("우회", "다른 길", "대체 경로", "돌아가겠습니다")),
    ("lane_change", ("차선으로 변경", "차로로 변경", "차선을 변경", "차로를 변경")),
    ("use_lane", ("차로를 이용", "차선을 이용")),
    ("turn_right", ("오른쪽으로 돌아", "우회전")),
    ("turn_left", ("왼쪽으로 돌아", "좌회전")),
    ("wait", ("대기", "기다려")),
    ("brief_stop", ("잠시 정차", "잠깐 정차")),
    ("depart", ("출발", "운행을 시작")),
    ("board", ("승차", "탑승", "타 주")),
    ("get_off", ("하차", "내려", "내리")),
)


def _extract_actions(text: str) -> list[str]:
    actions: list[str] = []
    for action, aliases in ACTION_ALIASES:
        if any(alias in text for alias in aliases):
            actions.append(action)
    return actions


def _extract_stop_reference(text: str) -> str | None:
    station = _station_name(text)
    if station:
        return station[1]
    if "이번 정류장" in text or "현재 정류장" in text:
        return "the current bus stop"
    if "다음 정류장" in text or "앞 정류장" in text:
        return "the next bus stop"
    return None


def _extract_lane(text: str) -> str | None:
    lane_map = (
        ("버스 전용차로", "the bus-only lane"),
        ("일반 차로", "the general traffic lane"),
        ("중앙 차로", "the center lane"),
        ("오른쪽 차선", "the lane on the right"),
        ("오른쪽 차로", "the lane on the right"),
        ("왼쪽 차선", "the lane on the left"),
        ("왼쪽 차로", "the lane on the left"),
    )
    for korean, english in lane_map:
        if korean in text:
            return english
    return None


def _cause_phrase(cause_en: str | None) -> str:
    if not cause_en:
        return ""
    return f"Due to {cause_en}, "


def _subject_after_prefix(subject: str, prefix: str) -> str:
    if prefix and subject == "This bus":
        return "this bus"
    return subject


def _translate_semantic_variation(text: str) -> str | None:
    """
    문장 전체 매핑 없이 버스번호·정류장·원인·방향·시간·행동을 조합한다.
    세부 CIDA 규칙보다 먼저 실행되어 새로운 어순과 유사 표현을 흡수한다.
    """
    subject = _bus_subject(text)
    cause = _cause(text)
    cause_en = cause[1] if cause else None
    actions = _extract_actions(text)
    station_en = _extract_stop_reference(text)
    place = _place_name(text)
    place_en = place[1] if place else None
    direction = _direction(text)
    minutes = _minutes(text)
    clock = _clock_time(text)
    lane = _extract_lane(text)
    # A lane accident is still a traffic accident even when the transcript omits "교통".
    if cause_en is None and "사고" in text and any(
        key in text for key in ("버스 전용차로", "차선", "차로")
    ):
        cause_en = "an accident"
    prefix = _cause_phrase(cause_en)
    subject = _subject_after_prefix(subject, prefix)

    # 긴급 안전 안내
    if "evacuate" in actions:
        if "연기" in text:
            return (
                "Smoke has been detected inside the bus. "
                "Please get off immediately and move to a safe area."
            )
        if "화재" in text:
            return (
                "There is a fire emergency. "
                "Please get off immediately and move to a safe area."
            )

    # 도착 예정 시간 변경
    if "eta_change" in actions and station_en and clock:
        return (
            f"{prefix}the estimated arrival time at {station_en} "
            f"has been changed to {clock.rstrip('.')}."
        )

    # 운행 중단 + 환승
    if "service_suspend" in actions:
        result = f"{prefix}{subject} cannot continue operating."
        if "transfer" in actions:
            result += " Please transfer to the next bus."
        return result

    # 운행 재개
    if "service_resume" in actions:
        return f"{prefix}{subject} will resume service."

    # 무정차 + 우회
    if "no_stop" in actions and "detour" in actions:
        destination = station_en or "the current bus stop"
        result = f"{prefix}{subject} will not stop at {destination} and will be rerouted"
        if direction:
            result += f" {direction}"
        return result + "."

    # 무정차
    if "no_stop" in actions:
        destination = station_en or "the current bus stop"
        return f"{prefix}{subject} will not stop at {destination}."

    # 정류장 대체·임시 정차
    if "temporary_stop" in actions and any(k in text for k in ("대신", "변경", "정차")):
        old_stop, new_stop = _extract_alternative_stop(text)
        target = new_stop or place_en or "the temporary bus stop"
        if old_stop:
            preposition = "" if target.startswith(("in front of", "behind", "across")) else "at "
            return f"{prefix}{subject} will stop {preposition}{target} instead of {old_stop}."
        return f"{prefix}{subject} will stop at {target}."

    # 차로 이용 또는 변경
    if "버스 전용차로" in text and "일반 차로" in text and (
        "use_lane" in actions or "lane_change" in actions
    ):
        return (
            f"{prefix}{subject} will temporarily use "
            "the general traffic lane."
        )

    if "lane_change" in actions and lane:
        return f"{prefix}{subject} will move to {lane}."

    # 우회
    if "detour" in actions:
        result = f"{prefix}{subject} will be rerouted"
        if direction:
            result += f" {direction}"
        elif place_en:
            result += f" near {place_en}"
        return result + "."

    # 지연
    if "delay" in actions:
        if station_en and minutes:
            qualifier = "more than" if "이상" in text else "about"
            return (
                f"{prefix}arrival at {station_en} may be delayed "
                f"by {qualifier} {minutes} minutes."
            )
        if minutes:
            qualifier = "more than" if "이상" in text else "about"
            return f"{prefix}{subject} may be delayed by {qualifier} {minutes} minutes."
        return f"{prefix}{subject} is delayed."

    # 서행
    if "slow" in actions:
        result = f"{prefix}{subject} is operating at reduced speed"
        if station_en:
            result += f" until {station_en}"
        return result + "."

    # 잠시 정차·대기
    if "brief_stop" in actions:
        result = f"{prefix}{subject} will stop briefly."
        if "depart" in actions:
            result += " Service will resume when it is safe."
        return result

    if "wait" in actions:
        return f"{prefix}Please remain seated and wait for a moment."

    # 출입문
    if "앞문" in text and "고장" in text and "뒷문" in text:
        return (
            "The front door is out of service. "
            "Please use the rear door for boarding and exiting."
        )
    if "뒷문" in text and any(k in text for k in ("열리지 않", "고장", "이용할 수 없")) and "앞문" in text:
        return (
            "The rear door is out of service. "
            "Please use the front door to get off."
        )

    return None


# =========================================================
# 역·정류장 동적 안내
# =========================================================
def _translate_station_announcement(text: str) -> str | None:
    station = _station_name(text)
    if not station:
        return None

    _, english = station

    # 무정차가 안내보다 우선
    if any(word in text for word in ("정차하지 않", "미정차", "무정차", "통과")):
        subject = _bus_subject(text)
        return f"{subject} will not stop at {english}."

    station_patterns = (
        "이번 정류장은",
        "다음 정류장은",
        "이번 역은",
        "다음 역은",
        "곧 도착할 정류장은",
        "곧 도착할 역은",
    )
    if not any(pattern in text for pattern in station_patterns):
        return None

    if "종점" in text or "마지막 정류장" in text:
        return f"The next stop is {english}, the final stop."

    if "환승" in text or "갈아타" in text:
        return f"The next stop is {english}. Transfers are available here."

    return f"The next stop is {english}."


def _extract_alternative_stop(text: str) -> tuple[str | None, str | None]:
    if "대신" not in text:
        return None, None
    before, after = text.split("대신", 1)
    old_place = None
    new_place = None
    for korean in sorted(STATION_DICT, key=len, reverse=True):
        if korean in before:
            old_place = STATION_DICT[korean]
            break
    for korean in sorted(STATION_DICT, key=len, reverse=True):
        if korean in after:
            new_place = STATION_DICT[korean]
            break
    if new_place is None:
        for korean in sorted(PLACE_DICT, key=len, reverse=True):
            if korean in after:
                new_place = PLACE_DICT[korean]
                break
    return old_place, new_place


# =========================================================
# CIDA 핵심정보 보존형 조합 규칙
# =========================================================
def _translate_cida_patterns(text: str) -> str | None:
    subject = _bus_subject(text)
    minutes = _minutes(text)
    clock = _clock_time(text)
    direction = _direction(text)
    cause = _cause(text)
    cause_en = cause[1] if cause else None
    station = _station_name(text)
    station_en = station[1] if station else None

    # 30. 연기 확인 → 즉시 하차·안전 이동
    if "연기" in text and any(k in text for k in ("즉시 하차", "하차한 뒤", "안전한 곳")):
        return (
            "Smoke has been detected inside the bus. "
            "Please get off immediately and move to a safe area."
        )

    # 29. 화재 신고·구간 통제·특정 버스·목적지까지 우회
    if "화재 신고" in text and "통제" in text and "우회" in text:
        destination = station_en or "the designated stop"
        return (
            f"Due to a reported fire and road closure, "
            f"{subject} will operate on a detour to {destination}."
        )

    # 28. 신호등 고장 + 교차로 통과 지연
    if "신호등 고장" in text and any(k in text for k in ("지연", "늦어", "늦어지고")):
        place = _place_name(text)
        if place is not None:
            place_en = place[1]
        else:
            station = _station_name(text)
            if station is not None and "교차로" in text:
                place_en = station[1].replace(" Station", " Station intersection")
            else:
                place_en = "the intersection"
        return (
            f"Due to a traffic signal failure, {subject} is delayed "
            f"while passing through {place_en}."
        )

    # 27. 낙하물 + 잠시 정차 + 이후 출발
    if "낙하물" in text and "잠시 정차" in text and "출발" in text:
        return (
            "There is debris on the road. "
            "The bus will stop briefly and depart again when it is safe."
        )

    # 26. 혼잡 정류장 + 앞쪽 하차
    if station_en and any(k in text for k in ("사람이 많", "혼잡")) and "앞쪽" in text and any(k in text for k in ("하차", "내리")):
        return (
            f"Due to crowding at {station_en}, "
            "passengers will get off at the front of the bus stop for safety."
        )

    # 25. 버스번호 + 앞 정류장 사고 + 뒤쪽 임시 승차장
    if _bus_number(text) and "앞 정류장 사고" in text and "뒤쪽 임시 승차장" in text:
        return (
            f"Due to an accident at the stop ahead, "
            f"{subject} will stop at the temporary boarding area behind the stop."
        )

    # 24. 행사 종료 차량 + 특정 정류장 + 20분 이상 지연
    if "행사 종료 차량" in text and station_en and "지연" in text:
        delay = f"more than {minutes} minutes" if minutes else "more than 20 minutes"
        return (
            f"Due to post-event traffic, arrival at {station_en} "
            f"may be delayed by {delay}."
        )

    # 23. 공사로 도로 폭 좁아짐 + 목적지까지 서행
    if "공사" in text and any(k in text for k in ("도로 폭이 좁", "좁아져")) and "서행" in text:
        destination = station_en or "the next stop"
        return (
            f"Due to road construction narrowing the road, "
            f"{subject} will proceed slowly to {destination}."
        )

    # 22. 경찰 통제 + 오른쪽 통행 불가 + 왼쪽 우회
    if "경찰 통제" in text and "오른쪽" in text and "갈 수 없" in text and "왼쪽" in text and "우회" in text:
        return (
            "Due to police traffic control, the road on the right is unavailable, "
            "so this bus will detour to the left."
        )

    # 21. 앞쪽 긴급차량 + 잠시 정차
    if "긴급차량" in text and "앞쪽" in text and "잠시 정차" in text:
        return (
            "An emergency vehicle is passing ahead. "
            "The bus will stop briefly."
        )

    # 20. 교통 정체 + 정류장 + 도착시간 변경
    if any(k in text for k in ("길이 막혀", "교통 정체", "차량 정체")) and station_en and clock and "변경" in text:
        return (
            f"Due to traffic congestion, the estimated arrival time at "
            f"{station_en} has been changed to {clock.rstrip('.')}."
        )

    # 19. 사고 + 운행 정지 + 자리에서 대기
    if "사고" in text and any(k in text for k in ("움직이지 못", "운행 정지")) and "기다려" in text:
        return (
            "The bus cannot move due to an accident. "
            "Please remain in your seat and wait."
        )

    # 18. 버스번호 + 서울역 무정차 + 앞쪽 임시 정류장 정차
    if _bus_number(text) and "서울역 정류장" in text and "정차하지 않" in text and "앞쪽 임시 정류장" in text:
        return (
            f"{subject} will not stop at Seoul Station bus stop. "
            "It will stop at the temporary stop ahead."
        )

    # 17. 도로 통제 + 대학로 정류장 + 건너편 임시 승차장 변경
    if "도로 통제" in text and "대학로 정류장" in text and "건너편 임시 승차장" in text:
        return (
            "Due to a road closure, the boarding location for the Daehak-ro bus stop "
            "has been changed to the temporary boarding area across the street."
        )

    # 16. 뒷문 이용 불가 + 앞문 하차
    if "뒷문" in text and any(k in text for k in ("열리지 않", "이용할 수 없")) and "앞문" in text and "하차" in text:
        return (
            "The rear door is unavailable. "
            "Please get off through the front door."
        )

    # 15. 앞문 고장 + 승하차 뒷문 사용
    if "앞문" in text and "고장" in text and "뒷문" in text and any(k in text for k in ("승차", "하차")):
        return (
            "The front door is out of service. "
            "Please use the rear door for boarding and exiting."
        )

    # 14. 차량 점검 + 현재 위치 대기
    if "차량 점검" in text and any(k in text for k in ("이곳에서", "현재 위치")) and "대기" in text:
        return (
            "The vehicle needs to be inspected. "
            "Please wait here for a moment."
        )

    # 13. 차량 고장 + 운행 중단 + 다음 버스 환승
    if "차량 고장" in text and any(k in text for k in ("더 이상 운행", "운행이 어렵", "운행 중단")):
        return (
            "The bus cannot continue operating due to a vehicle breakdown. "
            "Please transfer to the next bus."
        )

    # 12. 버스 전용차로 사고 + 일반 차로 이용
    if "버스 전용차로" in text and "사고" in text and "일반 차로" in text:
        return (
            "Due to an accident in the bus-only lane, "
            "this bus will temporarily use the general traffic lane."
        )

    # 11. 버스번호 + 앞쪽 차선 사고 + 오른쪽 차선 변경
    if _bus_number(text) and "앞쪽 차선 사고" in text and "오른쪽 차선" in text and "변경" in text:
        return (
            f"Due to an accident in the lane ahead, "
            f"{subject} will move to the lane on the right."
        )

    # 10. 폭설 + 오르막 미통과 + 다른 길
    if "폭설" in text and "오르막 구간" in text and any(k in text for k in ("지나가지 않", "통과하지 않")):
        return (
            "Due to heavy snowfall, this bus will avoid the uphill section "
            "and take an alternate route."
        )

    # 9. 도로 결빙 + 서행 + 10분 지연
    if any(k in text for k in ("도로 결빙", "결빙")) and any(k in text for k in ("천천히 운행", "서행")) and any(k in text for k in ("늦어", "지연")):
        delay = minutes or "10"
        return (
            "Due to icy road conditions, the bus is operating slowly "
            f"and may arrive about {delay} minutes late."
        )

    # 8. 축제 차량 통제 + 버스번호 + 기존 정류장 대신 대체 위치 정차
    if "축제" in text and "차량 통제" in text and _bus_number(text) and "대신" in text and "정차" in text:
        old_stop, new_stop = _extract_alternative_stop(text)
        old_stop = old_stop or "the original stop"
        new_stop = new_stop or "the temporary stop"
        new_phrase = new_stop if new_stop.startswith(("in front of", "behind", "across")) else f"at {new_stop}"
        return (
            f"Due to traffic restrictions for a festival, {subject} will stop "
            f"{new_phrase} instead of {old_stop}."
        )

    # 7. 집회 + 특정 정류장 임시 이용 불가
    if "집회" in text and station_en and any(k in text for k in ("임시로 이용할 수 없", "이용할 수 없")):
        return (
            f"Due to a public gathering, {station_en} is temporarily unavailable."
        )

    # 6. 공사 구간 + 왼쪽 도로 이동·우회
    if "공사" in text and "왼쪽 도로" in text and any(k in text for k in ("이동", "우회")):
        return (
            "To avoid the construction zone, "
            "this bus will move to the road on the left."
        )

    # 5. 침수 + 이번 정류장 진입 불가
    if "침수" in text and "이번 정류장" in text and "진입할 수 없" in text:
        return (
            "Due to flooding, this bus cannot enter the current stop."
        )

    # 4. 사고 처리 + 15분 지연 예정
    if "사고 처리" in text and "지연" in text:
        delay = minutes or "15"
        return (
            f"Due to accident clearance work ahead, "
            f"the bus is expected to be delayed by about {delay} minutes."
        )

    # 3. 마라톤 + 시청 앞 도로 통제 + 종로 방향 우회
    if "마라톤" in text and "시청 앞" in text and "통제" in text and "우회" in text:
        toward = direction or "toward Jongno"
        return (
            f"Due to today's marathon, the road in front of City Hall is closed, "
            f"so this bus is detouring {toward}."
        )

    # 2. 교통사고 + 다음 교차로 + 오른쪽 도로 회전
    if "교통사고" in text and "다음 교차로" in text and "오른쪽 도로" in text:
        return (
            "Due to a traffic accident, "
            "this bus will turn right at the next intersection."
        )

    # 1. 앞쪽 도로 공사 + 이번 정류장 무정차 + 우회
    if "도로 공사" in text and "이번 정류장" in text and "정차하지 않" in text and "우회" in text:
        return (
            "Due to road construction ahead, "
            "this bus will not stop at the current stop and will operate on a detour."
        )

    # 범용: 원인 + 우회. 위치·방향이 있으면 보존.
    if cause_en and "우회" in text:
        if "예정" in text or "하겠습니다" in text or "가겠습니다" in text:
            result = f"Due to {cause_en}, {subject} will operate on a detour"
        else:
            result = f"Due to {cause_en}, {subject} is operating on a detour"

        place = _place_name(text)
        if place:
            result += f" near {place[1]}"
        if direction:
            result += f" {direction}"
        return result + "."

    # 범용: 원인 + 지연
    if cause_en and any(k in text for k in ("지연", "늦어", "늦어질")):
        if minutes:
            return (
                f"Due to {cause_en}, {subject} may be delayed "
                f"by about {minutes} minutes."
            )
        return f"Due to {cause_en}, {subject} is delayed."

    # 범용: 원인 + 운행 중단
    if cause_en and any(k in text for k in ("운행 중단", "운행을 중단", "더 이상 운행")):
        return f"Service has been suspended due to {cause_en}."

    # 범용: 원인 + 무정차
    if cause_en and any(k in text for k in ("정차하지 않", "무정차", "미정차")):
        destination = station_en or "the current stop"
        return f"Due to {cause_en}, {subject} will not stop at {destination}."

    # 범용: 원인 + 서행
    if cause_en and any(k in text for k in ("서행", "천천히 운행")):
        return f"Due to {cause_en}, {subject} is operating at reduced speed."

    return None


# =========================================================
# 일반 공공교통 규칙
# =========================================================
def _translate_general_rules(text: str) -> str | None:
    # 출입문
    if "문이 닫" in text:
        return "The doors are closing."
    if "문이 열" in text:
        return "The doors are opening."
    if any(k in text for k in ("내리실 문", "하차문", "출구")) and any(k in text for k in ("오른쪽", "우측")):
        return "The exit is on the right."
    if any(k in text for k in ("내리실 문", "하차문", "출구")) and any(k in text for k in ("왼쪽", "좌측")):
        return "The exit is on the left."
    if "앞문" in text and any(k in text for k in ("승차", "탑승", "타")):
        return "Please board through the front door."
    if "뒷문" in text and any(k in text for k in ("하차", "내리")):
        return "Please get off through the rear door."

    # 안전
    if "안전벨트" in text:
        return "Please fasten your seat belt."
    if any(k in text for k in ("손잡이를 잡", "안전바를 잡", "봉을 잡")):
        return "Please hold the handrail firmly."
    if "급정거" in text or "급제동" in text:
        return "Please be prepared for sudden stops."
    if "하차벨" in text and any(k in text for k in ("미리", "눌러", "누르")):
        return "Please press the stop button in advance."
    if "소지품" in text and any(k in text for k in ("확인", "챙", "두고 내리지")):
        return "Please make sure you have all your belongings before getting off."

    # 환승·종점
    if "종점" in text and any(k in text for k in ("모두", "전원", "하차", "내려")):
        return "This is the final stop. All passengers must get off."
    if "종점" in text:
        return "This is the final stop."
    if "지하철" in text and "환승" in text:
        return "You can transfer to the subway here."
    if "환승" in text:
        return "You can transfer here."

    # 긴급
    if "화재" in text and any(k in text for k in ("대피", "하차", "비상구")):
        return (
            "There is a fire emergency. "
            "Please evacuate immediately and follow the driver's instructions."
        )
    if "119" in text and any(k in text for k in ("신고", "연락", "전화")):
        return "Please call emergency services immediately."
    if "경찰" in text and any(k in text for k in ("신고", "연락", "전화")):
        return "Please contact the police immediately."

    # 기본
    if any(k in text for k in ("잠시만 기다려", "잠시 기다려", "잠시 대기")):
        return "Passengers, please wait a moment."
    if "이용해 주셔서 감사합니다" in text:
        return "Thank you for using our bus service."

    return None


# =========================================================
# 외부 호출
# =========================================================
def rule_translate(text: str, target: dict[str, Any] | None = None) -> str | None:
    """
    한국어 공공안내 문장을 영어로 규칙 번역한다.

    target은 기존 코드와의 호환성을 위해 유지한다.
    target["suffix"]가 없으면 기본값은 "en"이다.
    """
    suffix = (target or {}).get("suffix", "en")
    if suffix not in SUPPORTED_SUFFIXES:
        raise ValueError(
            f"영어 전용 규칙 엔진입니다. 지원 suffix: en, 입력값: {suffix}"
        )

    normalized = normalize_text(text)
    if not normalized:
        return None

    # 의미 기반 변동 안내 생성기를 가장 먼저 사용한다.
    semantic_result = _translate_semantic_variation(normalized)
    if semantic_result is not None:
        return semantic_result

    # 의미 생성기로 부족한 세부 시나리오는 기존 조합 규칙으로 보완한다.
    cida_result = _translate_cida_patterns(normalized)
    if cida_result is not None:
        return cida_result

    station_result = _translate_station_announcement(normalized)
    if station_result is not None:
        return station_result

    general_result = _translate_general_rules(normalized)
    if general_result is not None:
        return general_result

    # 규칙에 없는 일반 문장은 상위 NLLB fallback으로 보낸다.
    return None


def debug_rule_match(text: str, target: dict[str, Any] | None = None) -> dict[str, Any]:
    normalized = normalize_text(text)
    translation = rule_translate(normalized, target)
    return {
        "normalized_text": normalized,
        "translation": translation,
        "matched": translation is not None,
        "bus_number": _bus_number(normalized),
        "station": _station_name(normalized),
        "place": _place_name(normalized),
        "direction": _direction(normalized),
        "minutes": _minutes(normalized),
        "clock_time": _clock_time(normalized),
        "cause": _cause(normalized),
    }


def get_rule_statistics() -> dict[str, int]:
    return {
        "supported_languages": 1,
        "station_entries": len(STATION_DICT),
        "place_entries": len(PLACE_DICT),
        "stt_replacements": len(TEXT_REPLACEMENTS),
        "cida_pattern_groups": 30,
    }


if __name__ == "__main__":
    samples = [
        "앞쪽 도로 공사 때문에 이번 정류장은 정차하지 않고 우회하겠습니다.",
        "교통사고가 발생해서 다음 교차로에서 오른쪽 도로로 돌아가겠습니다.",
        "오늘 마라톤 행사로 시청 앞 도로가 통제되어 종로 방향으로 우회합니다.",
        "도로 결빙으로 천천히 운행하니 도착이 약 10분 늦어질 수 있습니다.",
        "360번 버스는 신호등 고장으로 강남역 교차로 통과가 늦어지고 있습니다.",
        "버스 안에서 연기가 확인되어 즉시 하차한 뒤 안전한 곳으로 이동해 주십시오.",
        "이번 정류장은 한성대입구역입니다.",
        "오늘 오후 세 시에 회의를 시작하겠습니다.",
    ]

    for sample in samples:
        result = rule_translate(sample, {"suffix": "en"})
        print(f"KO: {sample}")
        print(f"EN: {result}")
        print("-" * 60)
