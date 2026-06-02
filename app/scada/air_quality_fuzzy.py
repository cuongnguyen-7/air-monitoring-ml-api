# ============================================================
# AIR QUALITY EVALUATION
# - AQI: PM2.5, PM10, CO
# - Comfort: Temperature + Humidity
# - Status: CO + PM1 + PM2.5 + PM10
# ============================================================
# Logic:
#   1. Dùng hàm trapmf để mờ hóa
#   2. Dùng AND = min, OR = max
#   3. Dùng defuzzy trung bình có trọng số
#   4. AQI tổng = max(AQI_PM2.5, AQI_PM10, AQI_CO)
# ============================================================

# UTILS
def clamp(x, lo, hi):
    """
    Giới hạn x nằm trong đoạn [lo, hi].
    """
    return max(lo, min(hi, x))

def trapmf(x, a, b, c, d):
    """ Hàm membership hình thang. Trả về: μ nằm trong [0, 1] """
    # Vai trái
    if a == b and x <= b:
        return 1.0

    # Vai phải
    if c == d and x >= c:
        return 1.0

    if x <= a or x >= d:
        return 0.0

    if a < x < b:
        return (x - a) / (b - a) if b != a else 1.0

    if b <= x <= c:
        return 1.0

    if c < x < d:
        return (d - x) / (d - c) if d != c else 1.0

    return 0.0


def AND(*args):
    """ Toán tử AND """
    return min(args)


def OR(*args):
    """ Toán tử OR """
    return max(args)


def defuzzy_weighted(rules, default=0.0):
    """
    Giải mờ trung bình có trọng số
    output = sum(mu_i * z_i) / sum(mu_i)
    """
    num = sum(mu * z for mu, z in rules)
    den = sum(mu for mu, z in rules)

    if den == 0:
        return default

    return num / den

# AQI CALCULATION

def interp_aqi(c, breakpoints):
    """
    AQI = (Ihigh - Ilow) / (Chigh - Clow) * (C - Clow) + Ilow
    """
    c = max(0.0, c)
    for c_low, c_high, i_low, i_high in breakpoints:
        if c_low <= c <= c_high:
            return round(
                (i_high - i_low) / (c_high - c_low) * (c - c_low) + i_low
            )

    if c < breakpoints[0][0]:
        return 0

    return 500


def aqi_label(aqi):
    if aqi <= 50:
        return "Good"
    elif aqi <= 100:
        return "Moderate"
    elif aqi <= 150:
        return "Poor"
    elif aqi <= 200:
        return "Bad"
    elif aqi <= 300:
        return "Very Bad"
    else:
        return "Dangerous"


def calculate_aqi(pm25, pm10, co):
    """
    AQI = max(AQI_PM2.5, AQI_PM10, AQI_CO)
    """
    pm25_bp = [
        (0.0,   25.0,  0,   50),
        (25.0,  50.0,  51,  100),
        (50.0,  80.0,  101, 150),
        (80.0,  150.0, 151, 200),
        (150.0, 250.0, 201, 300),
    ]
    pm10_bp = [
        (0.0,   50.0,  0,   50),
        (50.0,  150.0, 51,  100),
        (150.0, 250.0, 101, 150),
        (250.0, 350.0, 151, 200),
    ]
    co_bp = [
        (0.0,  5.0,  0,   50),
        (5.0,  10.0, 51,  100),
        (10.0, 17.0, 101, 150),
    ]

    aqi_pm25 = interp_aqi(pm25, pm25_bp)
    aqi_pm10 = interp_aqi(pm10, pm10_bp)
    aqi_co = interp_aqi(co, co_bp)
    aqi = max(aqi_pm25, aqi_pm10, aqi_co)

    return {
        "aqi": aqi,
        "aqi_pm25": aqi_pm25,
        "aqi_pm10": aqi_pm10,
        "aqi_co": aqi_co,
        "aqi_label": aqi_label(aqi),
    }

# LABEL FUNCTIONS
def comfort_label(x):
    if x <= 15:
        return "Very Bad"
    elif x < 35:
        return "Bad"
    elif x < 55:
        return "Moderate"
    elif x < 75:
        return "Good"
    else:
        return "Very Good"

def status_label(x):
    if x < 0.5:
        return "Good"
    elif x < 1.5:
        return "Moderate"
    elif x < 2.5:
        return "Bad"
    else:
        return "Dangerous"


# ============================================================
# FUZZY COMFORT
# Input: Temperature, Humidity
# Output:
#   comfort_score: [-1, 1]
#   comfort      : Very Bad / Bad / Moderate / Good / Very Good
# ============================================================

def fuzzy_comfort(temp, hum):
    # ----------------------------
    # Membership Temperature
    # ----------------------------
    temp_very_cold = trapmf(temp, -50, -50, 15, 18)
    temp_cold      = trapmf(temp, 15, 18, 21, 22)
    temp_mild = trapmf(temp, 20, 22, 27, 30)
    temp_warm = trapmf(temp, 27, 30, 33, 35)
    temp_hot = trapmf(temp, 33, 35, 60, 60)

    # ----------------------------
    # Membership Humidity
    # ----------------------------
    hum_very_dry     = trapmf(hum, 0, 0, 30, 35)
    hum_dry          = trapmf(hum, 30, 35, 45, 50)
    hum_comfortable  = trapmf(hum, 40, 45, 60, 65)
    hum_humid        = trapmf(hum, 60, 65, 75, 80)
    hum_very_humid   = trapmf(hum, 75, 80, 100, 100)

    # ----------------------------
    # Output singleton values
    # ----------------------------
    VERY_BAD  = -1.0
    BAD       = -0.5
    MODERATE  =  0.0
    GOOD      =  0.5
    VERY_GOOD =  1.0

    rules = [
        # Very Cold
        (AND(temp_very_cold, hum_very_dry),    BAD),
        (AND(temp_very_cold, hum_dry),         BAD),
        (AND(temp_very_cold, hum_comfortable), MODERATE),
        (AND(temp_very_cold, hum_humid),       BAD),
        (AND(temp_very_cold, hum_very_humid),  VERY_BAD),

        # Cold
        (AND(temp_cold, hum_very_dry),    BAD),
        (AND(temp_cold, hum_dry),         MODERATE),
        (AND(temp_cold, hum_comfortable), GOOD),
        (AND(temp_cold, hum_humid),       MODERATE),
        (AND(temp_cold, hum_very_humid),  BAD),

        # Mild
        (AND(temp_mild, hum_very_dry),    MODERATE),
        (AND(temp_mild, hum_dry),         GOOD),
        (AND(temp_mild, hum_comfortable), VERY_GOOD),
        (AND(temp_mild, hum_humid),       GOOD),
        (AND(temp_mild, hum_very_humid),  MODERATE),

        # Warm
        (AND(temp_warm, hum_very_dry),    BAD),
        (AND(temp_warm, hum_dry),         MODERATE),
        (AND(temp_warm, hum_comfortable), GOOD),
        (AND(temp_warm, hum_humid),       MODERATE),
        (AND(temp_warm, hum_very_humid),  BAD),

        # Hot
        (AND(temp_hot, hum_very_dry),    VERY_BAD),
        (AND(temp_hot, hum_dry),         BAD),
        (AND(temp_hot, hum_comfortable), MODERATE),
        (AND(temp_hot, hum_humid),       BAD),
        (AND(temp_hot, hum_very_humid),  VERY_BAD),
    ]

    # Nếu không luật nào kích hoạt, thì default = Moderate
    score_raw = defuzzy_weighted(rules, default=0.0)

    # [-1,1] -> [0,100]
    score = ((score_raw + 1.0) / 2.0) * 100.0

    return {
        "comfort_score": round(score, 1),
        "comfort": comfort_label(score),
    }


# ============================================================
# FUZZY STATUS
# Input: co, pm1, pm25, pm10 :
# Output:
#   status_score: [0, 3]
#   status      : Good / Moderate / Bad / Dangerous
# ============================================================

def fuzzy_status(co, pm1, pm25, pm10):
    # CO membership
    co_very_low  = trapmf(co, 0, 0, 2, 3)
    co_low       = trapmf(co, 2, 3, 5, 6)
    co_moderate  = trapmf(co, 5, 6, 10, 11)
    co_high      = trapmf(co, 10, 11, 17, 18)
    co_very_high = trapmf(co, 17, 18, 50, 50)

    # PM1 membership
    pm1_low       = trapmf(pm1, 0, 0, 15, 20)
    pm1_moderate  = trapmf(pm1, 15, 20, 40, 50)
    pm1_high      = trapmf(pm1, 40, 50, 80, 100)
    pm1_very_high = trapmf(pm1, 80, 100, 200, 200)

    # PM2.5 membership
    pm25_very_low  = trapmf(pm25, 0, 0, 15, 20)
    pm25_low       = trapmf(pm25, 15, 20, 35, 40)
    pm25_moderate  = trapmf(pm25, 35, 40, 75, 85)
    pm25_high      = trapmf(pm25, 75, 85, 150, 170)
    pm25_very_high = trapmf(pm25, 150, 170, 500, 500)

    # PM10 membership
    pm10_low       = trapmf(pm10, 0, 0, 50, 60)
    pm10_moderate  = trapmf(pm10, 50, 60, 150, 170)
    pm10_high      = trapmf(pm10, 150, 170, 300, 330)
    pm10_very_high = trapmf(pm10, 300, 330, 600, 600)

    # Output singleton values
    GOOD      = 0.0
    MODERATE  = 1.0
    BAD       = 2.0
    DANGEROUS = 3.0

    co_clean = OR(co_very_low, co_low)
    pm25_clean = OR(pm25_very_low, pm25_low)
    pm1_high_or_more = OR(pm1_high, pm1_very_high)

    # Rule table Status
    #   - Nếu CO, PM2.5, PM10 đều thấp -> Good
    #   - Nếu một trong CO, PM2.5, PM10 Moderate -> Moderate
    #   - Nếu một trong CO, PM2.5, PM10 High -> Bad
    #   - Nếu một trong CO, PM2.5, PM10 Very High -> Dangerous
    # PM1 boost:
    #   - PM1 cao + PM2.5 hoặc PM10 trung bình -> Bad
    #   - PM1 cao + PM2.5 và PM10 thấp -> Moderate
    #   - PM1 rất cao + PM2.5 và PM10 thấp -> Bad

    rules = [
        # Môi trường sạch: cả 3 chất chính đều thấp
        (AND(co_clean, pm25_clean, pm10_low), GOOD),

        # Một chất chính ở mức trung bình -> Moderate
        (OR(co_moderate, pm25_moderate, pm10_moderate), MODERATE),

        # Một chất chính ở mức cao -> Bad
        (OR(co_high, pm25_high, pm10_high), BAD),

        # Một chất chính ở mức rất cao -> Dangerous
        (OR(co_very_high, pm25_very_high, pm10_very_high), DANGEROUS),

        # PM1 phụ trợ: PM1 cao kéo trạng thái lên xấu hơn
        (AND(pm1_high_or_more, pm25_moderate), BAD),
        (AND(pm1_high_or_more, pm10_moderate), BAD),

        # PM1 cao nhưng PM2.5 và PM10 còn thấp -> chỉ nâng lên Moderate
        (AND(pm1_high, pm25_clean, pm10_low), MODERATE),

        # PM1 rất cao dù PM2.5 và PM10 thấp -> nâng mạnh hơn lên Bad
        (AND(pm1_very_high, pm25_clean, pm10_low), BAD),
    ]

    # Nếu không luật nào kích hoạt, thì default = Good
    score = defuzzy_weighted(rules, default=0.0)
    return {
        "status_score": round(score, 3),
        "status": status_label(score),
    }

# MAIN EVALUATION FUNCTION
def evaluate_air_quality(temp, hum, co, pm1, pm25, pm10):

    # AQI chỉ dùng PM2.5, PM10, CO
    aqi_result = calculate_aqi(pm25, pm10, co)

    # Comfort chỉ dùng Temperature và Humidity
    comfort_result = fuzzy_comfort(temp, hum)

    # Status dùng CO, PM1, PM2.5, PM10
    status_result = fuzzy_status(co, pm1, pm25, pm10)

    return {
        **aqi_result,
        **comfort_result,
        **status_result,
    }