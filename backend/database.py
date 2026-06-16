"""
数据库连接与 Session 管理
=========================
使用 SQLAlchemy 2.0 风格，SQLite 本地存储。
"""

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker, DeclarativeBase

from backend.config import DATABASE_URL

# 创建引擎（echo=False 不打印 SQL 日志，调试时可改为 True）
engine = create_engine(
    DATABASE_URL,
    echo=False,
    connect_args={"check_same_thread": False},  # SQLite 需要此参数
)

# 创建 Session 工厂
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)


# ORM 基类
class Base(DeclarativeBase):
    pass


def get_db():
    """
    FastAPI 依赖注入：为每个请求创建一个独立 Session，
    请求结束后自动关闭。
    """
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def init_db():
    """
    初始化数据库：创建所有未存在的表。
    在 FastAPI 启动时调用。
    """
    Base.metadata.create_all(bind=engine)
