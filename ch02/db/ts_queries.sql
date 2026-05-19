-- ── 1. 최근 30일 일별 매출 조회 ─────────────────────────────
SELECT sales_date, sales_amount
  FROM sales_daily
 WHERE sales_date >= CURRENT_DATE - INTERVAL '30 days'
 ORDER BY sales_date;

-- ── 2. 7일·30일 이동평균 (윈도우 함수) ───────────────────────
SELECT
    sales_date,
    sales_amount,
    AVG(sales_amount) OVER (
        ORDER BY sales_date
        ROWS BETWEEN 6 PRECEDING AND CURRENT ROW
    ) AS ma_7,
    AVG(sales_amount) OVER (
        ORDER BY sales_date
        ROWS BETWEEN 29 PRECEDING AND CURRENT ROW
    ) AS ma_30
  FROM sales_daily
 ORDER BY sales_date;

-- ── 3. 월별 합계 및 전월 대비 성장률 ────────────────────────
WITH monthly AS (
    SELECT
        DATE_TRUNC('month', sales_date) AS month,
        SUM(sales_amount) AS total_sales
    FROM sales_daily
    GROUP BY 1
)
SELECT
    month,
    total_sales,
    LAG(total_sales) OVER (ORDER BY month)        AS prev_month,
    ROUND(
        (total_sales - LAG(total_sales) OVER (ORDER BY month))
        / LAG(total_sales) OVER (ORDER BY month) * 100, 2
    ) AS growth_pct
FROM monthly
ORDER BY month;

-- ── 4. 요일별 평균 매출 ─────────────────────────────────────
SELECT
    TO_CHAR(sales_date, 'Dy')           AS weekday,
    EXTRACT(DOW FROM sales_date)        AS dow_num,
    ROUND(AVG(sales_amount), 0)         AS avg_sales,
    COUNT(*)                            AS data_points
  FROM sales_daily
 GROUP BY 1, 2
 ORDER BY 2;

-- ── 5. 예측 vs 실적 오차 분석 (MAPE) ────────────────────────
SELECT
    f.target_date,
    f.model_name,
    s.sales_amount                              AS actual,
    f.forecast_value,
    ABS(s.sales_amount - f.forecast_value)      AS abs_error,
    ROUND(
        ABS(s.sales_amount - f.forecast_value)
        / NULLIF(s.sales_amount, 0) * 100, 2
    )                                           AS mape_pct
  FROM forecast_result f
  JOIN sales_daily s ON s.sales_date = f.target_date
 WHERE f.target_date >= CURRENT_DATE - INTERVAL '30 days'
 ORDER BY f.target_date, f.model_name;

-- ── 6. 모델별 평균 MAPE 요약 ────────────────────────────────
SELECT
    f.model_name,
    COUNT(*)                                    AS predictions,
    ROUND(AVG(
        ABS(s.sales_amount - f.forecast_value)
        / NULLIF(s.sales_amount, 0) * 100
    ), 2)                                       AS avg_mape_pct,
    MAX(f.created_at)                           AS last_run
  FROM forecast_result f
  JOIN sales_daily s ON s.sales_date = f.target_date
 GROUP BY f.model_name
 ORDER BY avg_mape_pct;
