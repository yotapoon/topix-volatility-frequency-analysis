"""J-Quants SQL Server からの TOPIX および MarketCalendar データ取得モジュール.

監査性原則（Audibility First Policy）に基づき，欠損値や非営業日レコードを
SQL 段階で早期除外せず，対象期間の母集団レコードをすべて取得する．
"""

from __future__ import annotations

import os
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv
from sqlalchemy import create_engine, text
from sqlalchemy.engine import Engine, URL

from src.config import JQUANTS_DB_ENV_PATH


def create_jquants_engine(env_path: Path = JQUANTS_DB_ENV_PATH) -> Engine:
    """J-Quants SQL Server への SQLAlchemy エンジンを作成する.

    Args:
        env_path: DB接続情報が記載された .env ファイルのパス．

    Returns:
        SQLAlchemy Engine インスタンス．
    """
    if not env_path.exists():
        raise FileNotFoundError(f"DB設定ファイルが見つかりません: {env_path}")

    load_dotenv(dotenv_path=env_path, override=False)

    server = os.getenv("DB_SERVER")
    database = os.getenv("DB_NAME")
    driver = os.getenv("DB_DRIVER", "ODBC Driver 17 for SQL Server")

    if not server or not database:
        raise ValueError(
            "DB_SERVER または DB_NAME が環境変数から読み込めませんでした．"
        )

    connection_url = URL.create(
        "mssql+pyodbc",
        host=server,
        database=database,
        query={
            "driver": driver,
            "trusted_connection": "yes",
            "TrustServerCertificate": "yes",
        },
    )
    return create_engine(connection_url)


def fetch_topix_with_calendar(engine: Engine) -> pd.DataFrame:
    """Topix テーブルの全期間を MarketCalendar と結合して取得する.

    Topix テーブルにデータが存在する最小日〜最大日の範囲において，
    営業日（HolidayDivision IN (1, 2)）および Topix レコードが存在する全日付を
    LEFT/FULL 結合で網羅取得する（営業日の欠損日も監査対象として保持）．

    Args:
        engine: SQLAlchemy Engine．

    Returns:
        日付昇順の結合済み DataFrame．
    """
    query = """
    WITH TopixRange AS (
        SELECT
            MIN([Date]) AS MinDate,
            MAX([Date]) AS MaxDate
        FROM [Topix]
    )
    SELECT
        COALESCE(mc.[Date], t.[Date]) AS [Date],
        mc.[HolidayDivision],
        mc.[Year],
        mc.[YearMonth],
        mc.[YearWeek],
        mc.[BusinessDaySeq],
        mc.[IsWeekEnd],
        mc.[IsMonthEnd],
        mc.[IsYearEnd],
        CAST(t.[OpenPrice] AS FLOAT) AS [OpenPrice],
        CAST(t.[HighPrice] AS FLOAT) AS [HighPrice],
        CAST(t.[LowPrice] AS FLOAT) AS [LowPrice],
        CAST(t.[ClosePrice] AS FLOAT) AS [ClosePrice]
    FROM [MarketCalendar] AS mc
    FULL OUTER JOIN [Topix] AS t
        ON mc.[Date] = t.[Date]
    CROSS JOIN TopixRange AS r
    WHERE
        t.[Date] IS NOT NULL
        OR (
            mc.[Date] BETWEEN r.MinDate AND r.MaxDate
            AND mc.[HolidayDivision] IN (1, 2)
        )
    ORDER BY COALESCE(mc.[Date], t.[Date]) ASC;
    """
    with engine.connect() as conn:
        df = pd.read_sql(text(query), conn)

    df["Date"] = pd.to_datetime(df["Date"])
    numeric_cols = ["OpenPrice", "HighPrice", "LowPrice", "ClosePrice"]
    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.sort_values("Date").reset_index(drop=True)
    return df
