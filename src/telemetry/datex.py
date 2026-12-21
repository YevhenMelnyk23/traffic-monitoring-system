"""Класифікація ТЗ за ДСТУ 8824:2019 та формування пакета ДСТУ EN 16157 (DATEX II)."""

from collections import Counter
from datetime import datetime, timezone

DSTU_CATEGORIES = {
    1: ("Мотоцикли, мопеди, моторолери", 0.50),
    2: ("Легкові автомобілі", 1.00),
    3: ("Легкі вантажні автомобілі та мікроавтобуси", 1.50),
    4: ("Середні та важкі вантажні автомобілі", 2.25),
    5: ("Автопоїзди та сідельні тягачі з напівпричепами", 3.25),
    6: ("Автобуси та тролейбуси", 2.75),
}

COCO_TO_DSTU = {1: 1, 3: 1, 2: 2, 7: 4, 5: 6}


def map_to_dstu(coco_class_id: int, length_m: float | None = None) -> int:
    """Переводить клас COCO у категорію 1..6 ДСТУ 8824:2019 (з уточненням вантажівок за довжиною)."""
    if int(coco_class_id) == 7 and length_m is not None:
        if length_m <= 6.5:
            return 3
        if length_m >= 12.0:
            return 5
        return 4
    return COCO_TO_DSTU.get(int(coco_class_id), 2)


def equivalent_intensity(events: list[dict], period_s: float) -> float:
    """Приведена інтенсивність Q_пр (приведених легкових авто/год) за ДСТУ 8824:2019."""
    if period_s <= 0:
        raise ValueError("Інтервал агрегації має бути додатним")
    weighted = sum(
        DSTU_CATEGORIES[map_to_dstu(e["class_id"])][1] for e in events
    )
    return float(weighted * 3600.0 / period_s)


def harmonic_mean_speed(events: list[dict]) -> float | None:
    """Просторово-середня швидкість V_s (середнє гармонійне) у км/год."""
    speeds = [
        float(e["speed_kmh"])
        for e in events
        if e.get("speed_kmh") is not None and float(e["speed_kmh"]) > 0
    ]
    if not speeds:
        return None
    return float(len(speeds) / sum(1.0 / v for v in speeds))


def build_measured_data_publication(
    site_id: str,
    events: list[dict],
    period_s: float = 60.0,
    published_at: datetime | None = None,
) -> dict:
    """Формує JSON-пакет стандарту ДСТУ EN 16157 (DATEX II MeasuredDataPublication)."""
    ts = (published_at or datetime.now(timezone.utc)).isoformat()
    by_category = Counter(map_to_dstu(e["class_id"]) for e in events)
    mean_speed = harmonic_mean_speed(events)
    return {
        "schema": "DSTU-EN-16157-DATEX2-v3",
        "publicationType": "MeasuredDataPublication",
        "publicationTime": ts,
        "measurementSiteReference": site_id,
        "periodSeconds": float(period_s),
        "totalVehicleCount": len(events),
        "equivalentFlowPcuPerHour": round(equivalent_intensity(events, period_s), 2),
        "spaceMeanSpeedKmh": round(mean_speed, 2) if mean_speed is not None else None,
        "countsByDstu8824Category": {
            str(cat): int(by_category.get(cat, 0)) for cat in range(1, 7)
        },
    }
