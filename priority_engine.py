from typing import Any, Dict


ROAD_CLASS_WEIGHTS = {
    "National Highway (NH)": 1.00,
    "State Highway (SH)": 0.85,
    "Urban / City Main Road": 0.70,
    "City Collector / Local Road": 0.55,
    "Rural Road (PMGSY)": 0.50,
}

ROAD_MAP = {
    "NH": "National Highway (NH)",
    "SH": "State Highway (SH)",
    "URBAN": "Urban / City Main Road",
    "CITY": "City Collector / Local Road",
    "RURAL": "Rural Road (PMGSY)",
}


def calculate_pothole_severity_index(
    defect_count: int, total_area_ratio: float
) -> float:
    """Calculate the Pothole Severity Index (PSI), normalized to 0-100."""
    count_score = min(defect_count * 15.0, 60.0)
    area_score = min(total_area_ratio * 400.0, 40.0)
    return min(count_score + area_score, 100.0)


def calculate_speed_factor(speed_kmh: float) -> float:
    """Compute the speed risk multiplier."""
    if speed_kmh >= 80:
        return 1.25
    elif speed_kmh >= 50:
        return 1.10
    elif speed_kmh >= 30:
        return 1.00
    return 0.85


def compute_rmpi(
    road_class: str,
    defect_count: int,
    total_area_ratio: float,
    speed_kmh: float = 40.0,
) -> Dict[str, Any]:
    """Compute RMPI (0-100), repair urgency, and SLA recommendations."""
    full_road_name = ROAD_MAP.get(road_class.upper(), road_class)
    road_weight = ROAD_CLASS_WEIGHTS.get(full_road_name, 0.70)
    psi = calculate_pothole_severity_index(defect_count, total_area_ratio)
    speed_factor = calculate_speed_factor(speed_kmh)

    if defect_count == 0:
        rmpi = 0.0
    else:
        base_rmpi = (road_weight * 35.0) + (psi * 0.45) + (speed_factor * 15.0)
        rmpi = round(min(max(base_rmpi, 0.0), 100.0), 2)

    if rmpi >= 75.0:
        priority_level = "CRITICAL"
        sla = "< 24 Hours (Emergency Patch)"
        badge_color = "#FF2B2B"
    elif rmpi >= 55.0:
        priority_level = "HIGH"
        sla = "< 48 Hours (High Priority)"
        badge_color = "#FF8C00"
    elif rmpi >= 35.0:
        priority_level = "MEDIUM"
        sla = "< 7 Days (Scheduled Repair)"
        badge_color = "#FFD700"
    else:
        priority_level = "LOW"
        sla = "< 14 Days (Routine Maintenance)"
        badge_color = "#00E676"

    return {
        "rmpi_score": rmpi,
        "priority_level": priority_level,
        "psi": round(psi, 2),
        "road_weight": road_weight,
        "recommended_sla": sla,
        "badge_color": badge_color,
        "defect_count": defect_count,
    }